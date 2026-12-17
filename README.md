# Kalshi vs. SPX Options: Who Prices the S&P 500 Better?

**Research question:** Are Kalshi's daily S&P 500 range markets priced in line with the probabilities implied by same-day SPXW options, and which is better calibrated against the actual outcome?

## Headline result

**There is no statistically significant difference in accuracy.** Over 124 trading days (June to November 2026), the Brier score per bin is 0.02414 for Kalshi and 0.02389 for options (lower is better). The difference is +0.00025, with a 95% confidence interval of -0.00015 to +0.00067, which includes zero.

The prices are close but not identical. Kalshi gives bins near the forward 3.7 percentage points less than options do. About two thirds of that gap comes from how bins without a bid are priced, see check (c) below.

**New here?** The notebook [notebooks/analysis.ipynb](notebooks/analysis.ipynb) walks through the whole project step by step, with all results and charts.

## Data and method

Each Kalshi event (series `KXINX`) splits the 16:00 ET close of the S&P 500 into 30 bins, most of them 25 points wide. Both markets are observed once a day at 12:00 ET. The Kalshi probability is the mid price of each bin, with unpriced bins counted as 0, scaled so that each day sums to 1. The options probability comes from call spreads on SPXW options expiring the same day:

$$P(S > K) \approx \frac{C(K_1) - C(K_2)}{K_2 - K_1}, \qquad K_1 < K < K_2$$

where $S$ is the 16:00 close and $K_1$, $K_2$ are the strikes around the bin edge $K$. A bin's probability is the difference between its two edges. Below the forward $F$, put prices are converted to call prices with put-call parity, $C = P + F - K$. Both sources are scored on the same days and bins with the Brier score, the average of (probability - result)². Confidence intervals come from a bootstrap that resamples whole days (10,000 samples).

## Charts

![Calibration of Kalshi and SPXW options](results/calibration.png)

Both sources stay close to the diagonal, and the intervals overlap in every group.

![Kalshi minus options probability by distance from the forward](results/difference_by_distance.png)

Each bar shows how much more probability Kalshi gives than options, on average, to bins at a given distance from the noon forward: with mid prices (purple) and with bins without a bid set to 0 (green, check c).

## Robustness

| Sample | Days | Bins | Kalshi | Options | Kalshi minus options | 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| Main | 124 | 3,720 | 0.02414 | 0.02389 | +0.00025 | -0.00015 to +0.00067 |
| Main, Kalshi mids not scaled to 1 | 124 | 3,720 | 0.02411 | 0.02389 | +0.00022 | -0.00015 to +0.00062 |
| (a) Without days where the forward is outside Kalshi's bins | 123 | 3,690 | 0.02434 | 0.02409 | +0.00025 | -0.00014 to +0.00068 |
| (b) Without bins with a bid-ask spread above 10 cents | 124 | 3,648 | 0.02164 | 0.02149 | +0.00016 | -0.00006 to +0.00037 |
| (c) Bins without a bid count as 0 | 124 | 3,720 | 0.02399 | 0.02389 | +0.00010 | -0.00027 to +0.00050 |

**Check (c), bins without a bid:** a bin that nobody bids on still gets a mid of half its ask: 0.5% at Kalshi's minimum price of 1 cent, more when the ask is higher. Of the 3,720 bins scored, 1,277 have a price but no bid. Their asks are 1 cent (704 bins), 2 cents (366), 3 cents (165), 4 cents (26) or 5 cents and more (16). Together they add 0.088 to the average daily sum of mids of 1.094, and scaling each day back to 1 takes that probability away from the centre. The 1-cent bins alone add only 0.028, so the bins asking 2 cents or more matter most. With these bins set to 0, the average sum is 1.006 and the gap near the forward shrinks from -3.7 to -1.2 percentage points. Two of the 1,277 bins won, so no bid does not mean a probability of zero. The higher Kalshi prices more than 75 points from the forward disappear. What remains is a small shift from the centre to the bins 25 to 75 points away.

One day (5 June 2026) is excluded for both sources, because Kalshi's winning bin had no price.

## Limitations

- One snapshot per day, at noon. Other times may look different.
- Only 124 days, so small differences in accuracy cannot be detected.
- Kalshi's 1-cent tick is large compared with the probability of far bins, and bid-ask spreads are sometimes wide, mostly in August and September.
- 44% of the Kalshi bins have no price in the 15 minutes before noon and count as 0. They are in the tails, outside the actively priced range, but a missing price is not the same as a zero probability.
- Options give risk-neutral probabilities, which include a risk premium. They can differ from real-world probabilities even if the market is efficient. Kalshi prices can include a premium too.

## Reproduce

The market data is not in this repository, because Kalshi and Databento do not allow redistribution. You need to fetch it with your own access. Kalshi's market data needs no key. Databento needs an account and an API key, and charges for downloads (about $5 for this period).

```
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

Put your key in a file called `.env`:

```
DATABENTO_API_KEY=your-key
```

Then run:

```
python src/kalshi_fetch.py --start 2026-06-01 --end 2026-11-30 --time 12:00
python src/spx_fetch.py
python src/compare.py
python src/charts.py
```

To run the notebook again:

```
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

`spx_fetch.py` prints a cost estimate first and stops if it is above $25 (change this with `--max-cost`). Downloads are cached in `data/raw/`, so reruns are free. The aggregate results are in `data/processed/brier_overall.csv` and `data/processed/brier_by_distance.csv`.

## Licence

The code is released under the [MIT licence](LICENSE).
