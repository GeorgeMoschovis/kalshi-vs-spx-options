"""Compare Kalshi and options-implied probabilities for each Kalshi bin, and score both.

Usage: python src/compare.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
MAX_SPREAD = 0.10        # robustness check (b): widest allowed Kalshi bid-ask spread
BOOTSTRAP_SAMPLES = 10_000
SEED = 42                # makes the bootstrap reproducible

# Distance of the bin centre from the noon forward, in index points
DISTANCE_EDGES = [-np.inf, -150, -75, -25, 25, 75, 150, np.inf]
DISTANCE_LABELS = ["below -150", "-150 to -75", "-75 to -25", "-25 to +25",
                   "+25 to +75", "+75 to +150", "above +150"]


# ---------- Probabilities ----------

def options_cdf(quotes, forward, edges):
    """Return P(close < edge) for each edge, from one day of option mids.

    The slope of the call price gives the probability of closing above a strike:
    P(close > K) = (C(K-) - C(K+)) / (K+ - K-), with K- and K+ the strikes around K.
    Discounting is ignored because the options expire the same day.
    """
    mids = quotes.pivot(index="strike", columns="type", values="mid")
    # Use out-of-the-money options, which have tighter quotes. Below the forward,
    # puts are turned into calls with put-call parity: C = P + F - K.
    from_puts = mids["P"] + forward - mids.index
    calls = mids["C"].where(mids.index >= forward, from_puts).dropna()
    strikes = calls.index.to_numpy()

    cdf = []
    for edge in edges:
        below, above = strikes[strikes < edge], strikes[strikes > edge]
        if len(below) == 0:
            cdf.append(0.0)  # lower than all quoted strikes
        elif len(above) == 0:
            cdf.append(1.0)  # higher than all quoted strikes
        else:
            low, high = below[-1], above[0]
            cdf.append(1 - (calls[low] - calls[high]) / (high - low))
    # Quotes are rounded to 0.05 or 0.10, so remove small violations:
    # a CDF stays between 0 and 1 and never decreases
    return np.maximum.accumulate(np.clip(cdf, 0, 1))


def build_day(kalshi, quotes, forward):
    """Return one day of bins with the Kalshi and the options probabilities."""
    df = kalshi.sort_values("bin_low", na_position="first").reset_index(drop=True)

    # Kalshi writes the bounds as 7225 to 7249.9999, so round to get shared edges
    edges = df["bin_low"].iloc[1:].round().to_numpy()
    cdf = options_cdf(quotes, forward, edges)
    df["options_prob"] = np.diff(np.concatenate([[0.0], cdf, [1.0]]))

    df["unpriced"] = df["mid"].isna()
    df["kalshi_raw"] = df["mid"].fillna(0.0)
    df["kalshi_prob"] = df["kalshi_raw"] / df["kalshi_raw"].sum()
    # Robustness check (c): where nobody bids, use the bid (0) and not the mid. The smallest
    # price step is 1 cent, so a 0/1 cent bin gets a mid of 0.5% however unlikely it is.
    df["kalshi_raw_c"] = df["kalshi_raw"].where(df["yes_bid"] != 0, 0.0)
    df["kalshi_prob_c"] = df["kalshi_raw_c"] / df["kalshi_raw_c"].sum()
    df["kalshi_spread"] = df["yes_ask"] - df["yes_bid"]

    # Centre of the bin; the two open-ended bins use their only bound
    centre = df[["bin_low", "bin_high"]].mean(axis=1)
    df["forward"] = forward
    df["distance"] = (centre - forward).round(2)
    df["forward_in_range"] = edges[0] <= forward < edges[-1]
    return df


# ---------- Scores ----------

def add_scores(df):
    for name in ["kalshi_prob", "kalshi_raw", "kalshi_prob_c", "options_prob"]:
        df["brier_" + name] = (df[name] - df["result"]) ** 2
    df["distance_group"] = pd.cut(df["distance"], DISTANCE_EDGES, labels=DISTANCE_LABELS)
    return df


def bootstrap_ci(values, dates):
    """95% interval for the mean of `values`, resampling whole days.

    Bins of the same day depend on each other, so days are drawn and not single bins.
    """
    per_day = values.groupby(dates).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(per_day), size=(BOOTSTRAP_SAMPLES, len(per_day)))
    totals = per_day[picks].sum(axis=1)
    return np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])


def overall_row(sample, df, kalshi_column="brier_kalshi_prob"):
    low, high = bootstrap_ci(df[kalshi_column] - df["brier_options_prob"], df["date"])
    kalshi, options = df[kalshi_column].mean(), df["brier_options_prob"].mean()
    return {"sample": sample, "days": df["date"].nunique(), "bins": len(df),
            "brier_kalshi": kalshi, "brier_options": options,
            "brier_diff": kalshi - options, "ci_low": low, "ci_high": high}


def distance_table(sample, df):
    """Brier scores and mean probability difference by distance from the forward."""
    df = df.assign(prob_diff=df["kalshi_prob"] - df["options_prob"])
    groups = df.groupby("distance_group", observed=True)
    table = groups.agg(
        bins=("result", "size"), wins=("result", "sum"),
        mean_kalshi=("kalshi_prob", "mean"), mean_options=("options_prob", "mean"),
        mean_diff=("prob_diff", "mean"),
        brier_kalshi=("brier_kalshi_prob", "mean"), brier_options=("brier_options_prob", "mean"),
    )
    intervals = [bootstrap_ci(rows["prob_diff"], rows["date"]) for _, rows in groups]
    table.insert(5, "diff_low", [low for low, _ in intervals])
    table.insert(6, "diff_high", [high for _, high in intervals])
    table["brier_diff"] = table["brier_kalshi"] - table["brier_options"]
    return table.reset_index().assign(sample=sample)


# ---------- Main ----------

def main():
    kalshi = pd.read_csv(PROCESSED / "kalshi_kxinx.csv")
    quotes = pd.read_csv(PROCESSED / "spx_quotes.csv")
    forwards = pd.read_csv(PROCESSED / "spx_forward.csv").set_index("date")["forward"]
    exclusions = []

    def exclude(rows, sample, reason):
        for row in rows.itertuples():
            exclusions.append({"sample": sample, "date": row.date,
                               "market_ticker": row.market_ticker, "reason": reason})

    # Build all days. A day is dropped for BOTH sources if Kalshi's winning bin has no price.
    days = []
    for day, bins in kalshi.groupby("date"):
        if bins.loc[bins["result"] == 1, "mid"].isna().any():
            exclude(bins, "all", "winning bin has no Kalshi price")
            continue
        days.append(build_day(bins, quotes[quotes["date"] == day], forwards[day]))
    df = add_scores(pd.concat(days, ignore_index=True))

    # Robustness samples
    outside = ~df["forward_in_range"]
    wide = df["kalshi_spread"].round(4) > MAX_SPREAD  # bins without a price have no spread: kept
    exclude(df[outside], "a", "noon forward outside Kalshi's bin range")
    exclude(df[wide], "b", f"Kalshi spread wider than {MAX_SPREAD:.2f}")
    check_c = df.assign(kalshi_prob=df["kalshi_prob_c"], brier_kalshi_prob=df["brier_kalshi_prob_c"])
    samples = {"main": df, "a: forward in range": df[~outside], "b: spread <= 0.10": df[~wide],
               "c: no bid counts as 0": check_c}

    overall = [overall_row(name, data) for name, data in samples.items()]
    overall.insert(1, overall_row("main, raw Kalshi mids", df, "brier_kalshi_raw"))
    overall = pd.DataFrame(overall)
    by_distance = pd.concat([distance_table(name, data) for name, data in samples.items()])
    exclusions = pd.DataFrame(exclusions)

    # Save
    columns = ["date", "market_ticker", "strike_type", "bin_low", "bin_high", "forward", "distance",
               "kalshi_raw", "kalshi_prob", "options_prob", "kalshi_spread", "unpriced", "result"]
    df[columns].to_csv(PROCESSED / "comparison.csv", index=False)
    overall.to_csv(PROCESSED / "brier_overall.csv", index=False)
    by_distance.to_csv(PROCESSED / "brier_by_distance.csv", index=False)
    exclusions.to_csv(PROCESSED / "exclusions.csv", index=False)

    # Print
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.5f}".format)
    print("=== Kalshi bins without a price (counted as 0) ===")
    print(f"{df['unpriced'].sum()} of {len(df)} bins, "
          f"on {df.loc[df['unpriced'], 'date'].nunique()} of {df['date'].nunique()} days")

    zero_bid = df["yes_bid"] == 0
    print(f"Bins with a price but no bid (set to 0 in check c): {zero_bid.sum()}")
    sums = df.groupby("date")[["kalshi_raw", "kalshi_raw_c"]].sum().mean()
    print(f"Average daily sum of raw Kalshi mids: {sums['kalshi_raw']:.4f}, "
          f"in check c: {sums['kalshi_raw_c']:.4f}")

    print("\n=== Exclusions (full list in exclusions.csv) ===")
    for (sample, reason), rows in exclusions.groupby(["sample", "reason"]):
        dates = rows["date"].unique()
        shown = ", ".join(dates) if len(dates) <= 5 else f"{len(dates)} days"
        print(f"{sample}: {len(rows)} bins ({shown}) - {reason}")

    print("\n=== Brier score per bin (lower is better); difference = Kalshi minus options ===")
    print(overall.to_string(index=False))
    for name, table in by_distance.groupby("sample", sort=False):
        print(f"\n=== By distance from the forward, {name} ===")
        print(table.drop(columns="sample").to_string(index=False))


if __name__ == "__main__":
    main()
