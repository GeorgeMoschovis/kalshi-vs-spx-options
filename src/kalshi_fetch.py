"""Fetch a daily snapshot of Kalshi's S&P 500 range markets (series KXINX).

Usage: python src/kalshi_fetch.py --start 2026-06-01 --end 2026-11-30 --time 12:00
"""

import argparse
import json
import time
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

BASE_URL = "https://external-api.kalshi.com/trade-api/v2"  # public, no API key needed
SERIES = "KXINX"
ET = ZoneInfo("America/New_York")
LOOKBACK_MINUTES = 15  # a candle older than this does not count as a snapshot
MAX_TRIES = 7
session = requests.Session()  # reuses one connection, much faster than a new one per call

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_FILE = ROOT / "data" / "processed" / "kalshi_kxinx.csv"

COLUMNS = [
    "date", "event_ticker", "market_ticker", "bin_low", "bin_high", "strike_type",
    "snapshot_time_et", "yes_bid", "yes_ask", "mid", "last_price", "volume", "result", "flag",
]


# ---------- API and cache helpers ----------

def api_get(path, params=None):
    """GET a public endpoint, retrying rate limits, server errors and network errors."""
    for attempt in range(MAX_TRIES):
        problem = None
        try:
            response = session.get(BASE_URL + path, params=params, timeout=30)
        except (requests.ConnectionError, requests.Timeout) as error:
            problem = error
        else:
            if response.status_code in (401, 403):
                raise SystemExit(f"HTTP {response.status_code} on {path}: authentication needed.")
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()
                return response.json()
            problem = f"HTTP {response.status_code}"
        if attempt < MAX_TRIES - 1:
            time.sleep(0.5 * 2 ** attempt)  # 0.5s, 1s, 2s, ...
    raise RuntimeError(f"{path} failed after {MAX_TRIES} tries: {problem}")


def get_pages(path, params, key):
    """Follow the cursor and return the raw pages. `key` is the list field, e.g. 'markets'."""
    pages, cursor = [], ""
    while True:
        page = api_get(path, {**params, "cursor": cursor} if cursor else params)
        pages.append(page)
        cursor = page.get("cursor")
        if not cursor or not page[key]:
            return pages


def load_cache(name):
    path = RAW_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_cache(name, data):
    path = RAW_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file first, so an interrupted run cannot leave a broken cache file
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data), encoding="utf-8")
    temp.replace(path)


def parse_utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


@lru_cache
def get_cutoff():
    """Markets settled before this time are only on the historical endpoints.

    The cutoff moves forward, so it is asked once per run, and only if something is not cached.
    """
    data = api_get("/historical/cutoff")
    save_cache("cutoff.json", data)
    return parse_utc(data["market_settled_ts"])


# ---------- Kalshi data ----------

def get_events(end):
    """Return {settlement date: [(settlement datetime ET, event ticker), ...]}."""
    name = f"events_until_{end}.json"  # `end` is in the past, so this list is final
    pages = load_cache(name)
    if pages is None:
        pages = get_pages("/events", {"series_ticker": SERIES, "limit": 200}, "events")
        save_cache(name, pages)
    events = {}
    for page in pages:
        for event in page["events"]:
            if event.get("strike_date"):  # missing on some old events
                settles = parse_utc(event["strike_date"]).astimezone(ET)
                events.setdefault(settles.date(), []).append((settles, event["event_ticker"]))
    return events


def get_markets(event_ticker, settles):
    """Return all bins of one event."""
    name = f"markets/{event_ticker}.json"
    pages = load_cache(name)
    if pages is None:
        paths = ["/markets", "/historical/markets"]
        if settles < get_cutoff():
            paths.reverse()
        # Settlement comes some time after the close, so near the cutoff the first
        # choice can be empty. In that case try the other endpoint.
        for path in paths:
            pages = get_pages(path, {"event_ticker": event_ticker, "limit": 1000}, "markets")
            if any(page["markets"] for page in pages):
                break
        markets = [m for page in pages for m in page["markets"]]
        if markets and all(m["result"] for m in markets):  # only cache final data
            save_cache(name, pages)
    return [m for page in pages for m in page["markets"]]


def get_candles(market, snapshot):
    """Return the 1-minute candles of the LOOKBACK_MINUTES before the snapshot."""
    ticker = market["ticker"]
    name = f"candles/{ticker}_{snapshot:%H%M}_{LOOKBACK_MINUTES}min.json"
    data = load_cache(name)
    if data is None:
        settled = market.get("settlement_ts")
        if settled and parse_utc(settled) < get_cutoff():
            path = f"/historical/markets/{ticker}/candlesticks"
        else:
            path = f"/series/{SERIES}/markets/{ticker}/candlesticks"
        end_ts = int(snapshot.timestamp())
        data = api_get(path, {
            "start_ts": end_ts - LOOKBACK_MINUTES * 60,
            "end_ts": end_ts,
            "period_interval": 1,
        })
        save_cache(name, data)
    return data["candlesticks"]


def to_float(value):
    return None if value is None else float(value)


def price(candle, side, field):
    """Read a price. Live candles use 'close_dollars', historical candles use 'close'.

    Both are already in dollars, so they are probabilities between 0 and 1.
    """
    values = candle[side]
    return to_float(values.get(f"{field}_dollars", values.get(field)))


def read_prices(market, snapshot):
    """Return the prices of the last candle at or before the snapshot, and a flag."""
    end_ts = int(snapshot.timestamp())
    candles = [c for c in get_candles(market, snapshot) if c["end_period_ts"] <= end_ts]
    if not candles:
        return {}, "no_candle"
    candle = max(candles, key=lambda c: c["end_period_ts"])
    bid, ask = price(candle, "yes_bid", "close"), price(candle, "yes_ask", "close")
    # Last trade in this minute, otherwise the last trade before it
    last = price(candle, "price", "close")
    prices = {
        "yes_bid": bid, "yes_ask": ask, "mid": round((bid + ask) / 2, 6),
        "last_price": last if last is not None else price(candle, "price", "previous"),
        # Contracts traded in this one minute
        "volume": to_float(candle.get("volume_fp", candle.get("volume"))),
    }
    if bid == 0 and ask == 1:  # nobody is quoting, so a mid of 0.5 would be meaningless
        return {**prices, "mid": None}, "empty_book"
    return prices, ""


def build_row(day, event_ticker, market, snapshot):
    """Build one CSV row: one bin on one day."""
    prices, price_flag = read_prices(market, snapshot)
    result = {"yes": 1, "no": 0}.get(market["result"])
    flags = ["no_result" if result is None else "", price_flag]
    return {
        "date": day.isoformat(),
        "event_ticker": event_ticker,
        "market_ticker": market["ticker"],
        "bin_low": market.get("floor_strike"),   # empty for the lowest bin ("less")
        "bin_high": market.get("cap_strike"),    # empty for the highest bin ("greater")
        "strike_type": market["strike_type"],
        "snapshot_time_et": snapshot.isoformat(),
        **prices,
        "result": result,
        "flag": ";".join(f for f in flags if f),
    }


# ---------- Main ----------

def print_checks(df, skipped):
    print("\n=== Sanity checks ===")
    print(f"Days fetched: {df['date'].nunique()}")
    print(f"Days skipped: {len(skipped)}")
    for reason, count in pd.Series(list(skipped.values()), dtype=object).value_counts().items():
        print(f"  {reason}: {count}")
    if df.empty:
        return

    winners = df.groupby("date")["result"].sum()
    bad = winners[winners != 1]
    print(f"Days with exactly one winning bin: {len(winners) - len(bad)} of {len(winners)}")
    for day, count in bad.items():
        print(f"  PROBLEM {day}: {count:.0f} winning bins")

    sums = df.groupby("date")["mid"].sum()  # bins without a mid are left out
    print(f"Sum of mids per day: min {sums.min():.3f}, median {sums.median():.3f}, max {sums.max():.3f}")

    flagged = df[df["flag"] != ""]
    print(f"Rows flagged: {len(flagged)} of {len(df)}")
    for flag, count in flagged["flag"].value_counts().items():
        print(f"  {flag}: {count}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, type=date.fromisoformat, help="YYYY-MM-DD (included)")
    parser.add_argument("--time", default="12:00", help="snapshot time in New York, HH:MM")
    args = parser.parse_args()
    try:
        args.time = datetime.strptime(args.time, "%H:%M").time()
    except ValueError:
        parser.error("--time must look like 12:00")
    if args.time.hour >= 16:
        parser.error("--time must be before the 16:00 close")
    if args.start > args.end:
        parser.error("--start must not be after --end")
    if args.end >= datetime.now(ET).date():
        parser.error("--end must be before today, because results are needed")
    return args


def find_event(events, day):
    """Return the event that settles at 16:00 ET, or None and the reason to skip the day."""
    if day.weekday() >= 5:
        return None, "weekend"
    todays = events.get(day, [])
    for settles, ticker in todays:
        if (settles.hour, settles.minute) == (16, 0):
            return (settles, ticker), None
    if todays:
        return None, f"early close (settles {', '.join(f'{s:%H:%M}' for s, _ in todays)})"
    return None, "no event (holiday)"


def fetch_day(day, event, snapshot_time):
    """Return the rows of one day, lowest bin first."""
    settles, event_ticker = event
    markets = get_markets(event_ticker, settles)
    markets.sort(key=lambda m: m.get("floor_strike") or float("-inf"))  # the "less" bin has no floor
    snapshot = datetime.combine(day, snapshot_time, tzinfo=ET)
    return [build_row(day, event_ticker, market, snapshot) for market in markets]


def main():
    args = parse_args()
    events = get_events(args.end)
    rows, skipped = [], {}

    for offset in range((args.end - args.start).days + 1):
        day = args.start + timedelta(days=offset)
        event, reason = find_event(events, day)
        day_rows = fetch_day(day, event, args.time) if event else []
        if day_rows:
            rows += day_rows
            print(f"{day}  {event[1]}: {len(day_rows)} bins")
        else:
            skipped[day] = reason or "event without markets"
            if reason != "weekend":
                print(f"{day}  skipped: {skipped[day]}")

    df = pd.DataFrame(rows, columns=COLUMNS)
    df["result"] = df["result"].astype("Int64")  # keeps 1/0 as integers even if some are missing
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)
    print(f"\nSaved {len(df)} rows to {OUT_FILE.relative_to(ROOT)}")
    print_checks(df, skipped)


if __name__ == "__main__":
    main()
