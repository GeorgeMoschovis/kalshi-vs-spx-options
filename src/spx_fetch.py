"""Fetch 12:00 ET quotes of same-day SPXW options from Databento (OPRA).

Usage: python src/spx_fetch.py --date 2026-11-30    (one date)
       python src/spx_fetch.py                      (all dates in kalshi_kxinx.csv)
"""

import argparse
import os
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db
import pandas as pd
from dotenv import load_dotenv

DATASET = "OPRA.PILLAR"
PARENT = "SPXW.OPT"
QUOTE_SCHEMA = "cbbo-1m"  # consolidated best bid/offer, one record per minute
ET = ZoneInfo("America/New_York")
WINDOW_START, SNAPSHOT = time(11, 55), time(12, 0)
STRIKE_RANGE = 250  # index points on each side of the forward

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "databento"
PROCESSED = ROOT / "data" / "processed"


# ---------- Databento requests ----------

def definition_request(day):
    """All SPXW contracts listed on this day (one full UTC day)."""
    return {"dataset": DATASET, "schema": "definition", "symbols": PARENT,
            "stype_in": "parent", "start": day, "end": day + timedelta(days=1)}


def quote_request(day, symbols, stype_in="raw_symbol"):
    """Quotes from 11:55 to 12:00 ET, converted to UTC.

    A record is stamped with the end of its minute and `end` is exclusive,
    so one second is added to include the 12:00 record.
    """
    start = datetime.combine(day, WINDOW_START, tzinfo=ET).astimezone(timezone.utc)
    end = datetime.combine(day, SNAPSHOT, tzinfo=ET).astimezone(timezone.utc) + timedelta(seconds=1)
    return {"dataset": DATASET, "schema": QUOTE_SCHEMA, "symbols": symbols,
            "stype_in": stype_in, "start": start, "end": end}


def cache_path(day, kind):
    return RAW_DIR / f"{day}_{kind}.dbn.zst"


def fetch(client, day, kind, request):
    """Return the data as a DataFrame, downloading it only if it is not cached."""
    path = cache_path(day, kind)
    if not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        # Download to a temp file first, so an interrupted run cannot leave a broken cache file
        temp = path.with_name("partial_" + path.name)
        client.timeseries.get_range(**request, path=temp)
        temp.replace(path)
    return db.DBNStore.from_file(path).to_df()


def check_cost(client, days, max_cost):
    """Estimate the total cost from one day, and stop if it is above the limit."""
    todo = [d for d in days
            if not (cache_path(d, "definition").exists() and cache_path(d, QUOTE_SCHEMA).exists())]
    if not todo:
        print("Cost: $0.00, everything is cached")
        return
    day = todo[0]
    definitions = client.metadata.get_cost(**definition_request(day))
    # The same-day contracts are not known yet, so this prices ALL expiries: an upper limit
    quotes = client.metadata.get_cost(**quote_request(day, PARENT, "parent"))
    total = (definitions + quotes) * len(todo)
    print(f"Cost for one day ({day}): definitions ${definitions:.4f} + quotes at most ${quotes:.4f}")
    print(f"Estimated total for {len(todo)} dates to download: at most ${total:.2f}")
    if total > max_cost:
        raise SystemExit(f"STOP: above the ${max_cost:.2f} limit. Nothing was downloaded.")


# ---------- One day ----------

def get_contracts(client, day):
    """Return the contracts that expire on this day: symbol, strike, type."""
    df = fetch(client, day, "definition", definition_request(day))
    # OPRA expirations are dates stored as UTC midnight, so do not convert them to ET
    df = df[(df["expiration"].dt.date == day) & df["instrument_class"].isin(["C", "P"])]
    df = df.drop_duplicates("raw_symbol", keep="last")
    df = df[["raw_symbol", "strike_price", "instrument_class"]].reset_index(drop=True)
    return df.set_axis(["symbol", "strike", "type"], axis=1)


def get_quotes(client, day, contracts):
    """Add the last quote at or before 12:00 ET to each contract."""
    request = quote_request(day, contracts["symbol"].tolist())
    df = fetch(client, day, QUOTE_SCHEMA, request).reset_index()
    snapshot = pd.Timestamp(datetime.combine(day, SNAPSHOT, tzinfo=ET))
    df = df[df["ts_recv"] <= snapshot].sort_values("ts_recv").drop_duplicates("symbol", keep="last")
    df = df.rename(columns={"bid_px_00": "bid", "ask_px_00": "ask"})
    df["quote_time_et"] = df["ts_recv"].dt.tz_convert(ET)

    quotes = contracts.merge(df[["symbol", "bid", "ask", "quote_time_et"]], on="symbol", how="left")
    # An ask without a bid means nobody is bidding: count the bid as 0
    quotes.loc[quotes["bid"].isna() & quotes["ask"].notna(), "bid"] = 0.0
    quotes["mid"] = (quotes["bid"] + quotes["ask"]) / 2
    return quotes


def get_forward(quotes):
    """Put-call parity at the strike where |C - P| is smallest: F = K + C - P."""
    mids = quotes.pivot(index="strike", columns="type", values="mid").dropna()
    if mids.empty:
        raise RuntimeError("no strike has both a call and a put quote")
    diff = mids["C"] - mids["P"]
    strike = diff.abs().idxmin()
    return strike + diff[strike]


def process_day(client, day):
    """Return the quotes around the forward, and the forward. None if no contracts expire."""
    contracts = get_contracts(client, day)
    if contracts.empty:
        print(f"{day}  PROBLEM: no contracts expire on this day")
        return None
    quotes = get_quotes(client, day, contracts)
    forward = get_forward(quotes)
    quotes = quotes[(quotes["strike"] - forward).abs() <= STRIKE_RANGE].copy()
    quotes.insert(0, "date", day.isoformat())
    print(f"{day}  forward {forward:.2f}, {quotes['strike'].nunique()} strikes, "
          f"{quotes['mid'].isna().sum()} of {len(quotes)} options without a full quote")
    return quotes.sort_values(["strike", "type"]), {"date": day.isoformat(), "forward": round(forward, 4)}


# ---------- Main ----------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, help="only this date, YYYY-MM-DD")
    parser.add_argument("--max-cost", type=float, default=25, help="stop above this many dollars")
    return parser.parse_args()


def make_client():
    load_dotenv(ROOT / ".env")
    key = os.getenv("DATABENTO_API_KEY")
    if not key:
        raise SystemExit("DATABENTO_API_KEY is missing in .env")
    return db.Historical(key)


def main():
    args = parse_args()
    client = make_client()
    kalshi = pd.read_csv(PROCESSED / "kalshi_kxinx.csv", usecols=["date"])
    days = [date.fromisoformat(d) for d in sorted(kalshi["date"].unique())]
    check_cost(client, days, args.max_cost)  # always for all dates, even with --date
    if args.date:
        if args.date not in days:
            raise SystemExit(f"{args.date} is not in kalshi_kxinx.csv")
        days = [args.date]

    results = [result for day in days if (result := process_day(client, day))]
    if not results:
        raise SystemExit("No data, nothing saved")
    df = pd.concat([quotes for quotes, _ in results])
    columns = ["date", "strike", "type", "bid", "ask", "mid", "quote_time_et"]
    df[columns].to_csv(PROCESSED / "spx_quotes.csv", index=False)
    pd.DataFrame([forward for _, forward in results]).to_csv(PROCESSED / "spx_forward.csv", index=False)

    print("\n=== Sanity checks ===")
    print(f"Days saved: {len(results)}, days with a problem: {len(days) - len(results)}")
    print(f"Options without a full quote: {df['mid'].isna().sum()} of {len(df)}")
    print(f"Options with bid above ask: {(df['bid'] > df['ask']).sum()}")


if __name__ == "__main__":
    main()
