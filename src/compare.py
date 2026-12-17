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

def call_prices(quotes, forward):
    """Return one day of call mids by strike, built from the out-of-the-money options.

    These have tighter quotes. Below the forward, puts are turned into calls with
    put-call parity: C = P + F - K.
    """
    mids = quotes.pivot(index="strike", columns="type", values="mid")
    from_puts = mids["P"] + forward - mids.index
    return mids["C"].where(mids.index >= forward, from_puts).dropna()


def prob_above(calls, level):
    """P(close > level): the slope of the call price between the strikes around the level.

    Discounting is ignored because the options expire the same day.
    """
    strikes = calls.index.to_numpy()
    below, above = strikes[strikes < level], strikes[strikes > level]
    if len(below) == 0:
        return 1.0  # lower than all quoted strikes
    if len(above) == 0:
        return 0.0  # higher than all quoted strikes
    low, high = below[-1], above[0]
    return (calls[low] - calls[high]) / (high - low)


def build_day(kalshi, quotes, forward):
    """Return one day of bins with the Kalshi and the options probabilities."""
    df = kalshi.sort_values("bin_low", na_position="first").reset_index(drop=True)

    # Kalshi writes the bounds as 7225 to 7249.9999, so round to get shared edges
    edges = df["bin_low"].iloc[1:].round().to_numpy()
    calls = call_prices(quotes, forward)
    cdf = [1 - prob_above(calls, edge) for edge in edges]
    # Quotes are rounded to 0.05 or 0.10, so remove small violations:
    # a CDF stays between 0 and 1 and never decreases
    cdf = np.maximum.accumulate(np.clip(cdf, 0, 1))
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


def bootstrap_means(values, dates):
    """Mean of `values` in each bootstrap sample, resampling whole days.

    Bins of the same day depend on each other, so days are drawn and not single bins.
    """
    per_day = values.groupby(dates).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(per_day), size=(BOOTSTRAP_SAMPLES, len(per_day)))
    totals = per_day[picks].sum(axis=1)
    return totals[:, 0] / totals[:, 1]


def bootstrap_ci(values, dates):
    """95% bootstrap interval for the mean of `values`."""
    return np.percentile(bootstrap_means(values, dates), [2.5, 97.5])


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


# ---------- Samples ----------

def load_data():
    """Return the Kalshi bins, the option quotes and the forward of each day."""
    kalshi = pd.read_csv(PROCESSED / "kalshi_kxinx.csv")
    quotes = pd.read_csv(PROCESSED / "spx_quotes.csv")
    forwards = pd.read_csv(PROCESSED / "spx_forward.csv").set_index("date")["forward"]
    return kalshi, quotes, forwards


def build_all_days(kalshi, quotes, forwards):
    """Return all scored bins, and the bins of the days that are left out.

    A day is dropped for BOTH sources if Kalshi's winning bin has no price.
    """
    no_price = kalshi.loc[(kalshi["result"] == 1) & kalshi["mid"].isna(), "date"]
    dropped = kalshi["date"].isin(no_price)
    quotes_by_day = dict(list(quotes.groupby("date")))
    days = [build_day(bins, quotes_by_day[day], forwards[day])
            for day, bins in kalshi[~dropped].groupby("date")]
    return add_scores(pd.concat(days, ignore_index=True)), kalshi[dropped]


def outside_range(df):
    return ~df["forward_in_range"]


def wide_spread(df):
    return df["kalshi_spread"].round(4) > MAX_SPREAD  # bins without a price have no spread: kept


def make_samples(df):
    """Return the main sample and the robustness checks a, b and c."""
    check_c = df.assign(kalshi_prob=df["kalshi_prob_c"], brier_kalshi_prob=df["brier_kalshi_prob_c"])
    return {"main": df, "a: forward in range": df[~outside_range(df)],
            "b: spread <= 0.10": df[~wide_spread(df)], "c: no bid counts as 0": check_c}


def overall_table(samples):
    rows = [overall_row(name, df) for name, df in samples.items()]
    rows.insert(1, overall_row("main, raw Kalshi mids", samples["main"], "brier_kalshi_raw"))
    return pd.DataFrame(rows)


def exclusion_table(df, dropped):
    """List every excluded bin with the reason."""
    parts = [(dropped, "all", "winning bin has no Kalshi price"),
             (df[outside_range(df)], "a", "noon forward outside Kalshi's bin range"),
             (df[wide_spread(df)], "b", f"Kalshi spread wider than {MAX_SPREAD:.2f}")]
    return pd.concat([pd.DataFrame({"sample": sample, "date": rows["date"],
                                    "market_ticker": rows["market_ticker"], "reason": reason})
                      for rows, sample, reason in parts])


# ---------- Main ----------

def print_coverage(df, exclusions):
    print("=== Kalshi bins without a price (counted as 0) ===")
    print(f"{df['unpriced'].sum()} of {len(df)} bins, "
          f"on {df.loc[df['unpriced'], 'date'].nunique()} of {df['date'].nunique()} days")
    print(f"Bins with a price but no bid (set to 0 in check c): {(df['yes_bid'] == 0).sum()}")
    sums = df.groupby("date")[["kalshi_raw", "kalshi_raw_c"]].sum().mean()
    print(f"Average daily sum of raw Kalshi mids: {sums['kalshi_raw']:.4f}, "
          f"in check c: {sums['kalshi_raw_c']:.4f}")

    print("\n=== Exclusions (full list in exclusions.csv) ===")
    for (sample, reason), rows in exclusions.groupby(["sample", "reason"]):
        dates = rows["date"].unique()
        shown = ", ".join(dates) if len(dates) <= 5 else f"{len(dates)} days"
        print(f"{sample}: {len(rows)} bins ({shown}) - {reason}")


def print_scores(overall, by_distance):
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.5f}".format)
    print("\n=== Brier score per bin (lower is better); difference = Kalshi minus options ===")
    print(overall.to_string(index=False))
    for name, table in by_distance.groupby("sample", sort=False):
        print(f"\n=== By distance from the forward, {name} ===")
        print(table.drop(columns="sample").to_string(index=False))


def main():
    df, dropped = build_all_days(*load_data())
    samples = make_samples(df)
    exclusions = exclusion_table(df, dropped)
    overall = overall_table(samples)
    by_distance = pd.concat([distance_table(name, data) for name, data in samples.items()])

    columns = ["date", "market_ticker", "strike_type", "bin_low", "bin_high", "forward", "distance",
               "kalshi_raw", "kalshi_prob", "options_prob", "kalshi_spread", "unpriced", "result"]
    df[columns].to_csv(PROCESSED / "comparison.csv", index=False)
    overall.to_csv(PROCESSED / "brier_overall.csv", index=False)
    by_distance.to_csv(PROCESSED / "brier_by_distance.csv", index=False)
    exclusions.to_csv(PROCESSED / "exclusions.csv", index=False)

    print_coverage(df, exclusions)
    print_scores(overall, by_distance)


if __name__ == "__main__":
    main()
