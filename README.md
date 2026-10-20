# Texas Housing Market Prediction

Can this month's housing market signals tell us whether home values in a Texas metro will fall, stay flat, or rise over the next three months?

This project builds a monthly panel of 30 Texas metro areas from Zillow Research and FRED data, then uses it to predict short-term home value direction. Dallas-Fort Worth is the main case study, but the model trains on all Texas metros, since one metro alone only has about 90 usable months.

> **Status:** work in progress. Data collection, cleaning and feature engineering are done. Modeling and evaluation are next.

![Share of Down months by year](figures/class_mix_by_year.png)

The chart above is the main reason this problem is interesting. From 2019 through 2021, almost every metro-month was followed by rising values. Since 2022 the picture has flipped, and by 2026 about 39% of months are followed by a decline. A model trained only on the boom years would never learn what a downturn looks like.

## What gets predicted

`growth_class` compares Zillow's Home Value Index (ZHVI) three months ahead with the current month:

| Class | Rule |
|---|---|
| Down | ZHVI falls by more than 0.5% |
| Flat | change between -0.5% and +0.5% |
| Up | ZHVI rises by more than 0.5% |

The continuous version (`future_growth_3m`) is kept as well, for a regression comparison later.

## Data

Nine monthly sources, merged into one row per metro per month:

| Source | Measure |
|---|---|
| Zillow ZHVI | typical home value |
| Zillow For-Sale Inventory | homes listed for sale |
| Zillow New Listings | homes newly listed |
| Zillow Newly Pending Listings | homes newly under contract |
| Zillow Share of Listings With a Price Cut | seller pricing pressure |
| Zillow Median Days to Pending | how fast homes sell |
| Zillow Median Sale-to-List Ratio | sale price relative to asking price |
| Zillow ZORI (all homes plus multifamily) | typical rent |
| FRED MORTGAGE30US | 30-year fixed mortgage rate |

From these I built 12 predictors: past 3- and 12-month home value growth, year-over-year changes in inventory, new listings and rent, price cut share, days to pending, sale-to-list ratio, months of supply (inventory divided by newly pending listings), price-to-rent ratio, mortgage rate, calendar month, and a metro size tier.

After dropping incomplete rows, the modeling table has **1,763 rows from 30 metros, March 2019 to June 2026**.

![Distribution of each kept variable](figures/all_variables.png)

## Things I am watching for

**Time leakage.** Consecutive months share most of their three-month window, and ZHVI is a smoothed index. Random cross-validation would let the model peek at near-duplicates of its test rows, so I split by time instead: train on 2019-2023 (998 rows), test on 2024 to mid-2026 (765 rows).

**A strong naive baseline.** Past 3-month growth correlates at 0.73 with future 3-month growth. Every model gets compared against the simple rule "the next three months look like the last three."

**Missing data in small metros.** Days to pending, sale-to-list and rent data are missing for most small Texas metros. Keeping only complete rows leans the sample toward larger metros, which is fine for the Dallas question but worth stating.

**Which mistake costs more.** Missing a real decline (predicting Up when values fall) is worse than a false alarm, so recall on the Down class matters more than overall accuracy.

## Reproduce it

The raw Zillow and FRED files are not included, since both sources update them regularly. To rebuild:

1. Download from [Zillow Research Housing Data](https://www.zillow.com/research/data/), choosing Metro & U.S. geography and the smoothed monthly versions:
   - `Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv`
   - `Metro_invt_fs_uc_sfrcondo_sm_month.csv`
   - `Metro_new_listings_uc_sfrcondo_sm_month.csv`
   - `Metro_new_pending_uc_sfrcondo_sm_month.csv`
   - `Metro_perc_listings_price_cut_uc_sfrcondo_sm_month.csv`
   - `Metro_med_doz_pending_uc_sfrcondo_sm_month.csv`
   - `Metro_median_sale_to_list_uc_sfrcondo_sm_month.csv`
   - `Metro_zori_uc_sfrcondomfr_sm_sa_month.csv`
2. Download [MORTGAGE30US from FRED](https://fred.stlouisfed.org/series/MORTGAGE30US) with frequency set to Monthly (average), starting 2017-01-01.
3. Put all nine files in `data/raw/`, then run:

```bash
pip install -r requirements.txt
python src/build_dataset.py
python src/make_figures.py
```

Numbers may shift slightly with newer downloads, because Zillow revises past values. The files in this repo were downloaded in October 2026.

## Repo layout

```
src/build_dataset.py     merge the nine sources, engineer features, label the class
src/make_figures.py      charts used in this README
data/processed/          modeling table (CSV and WEKA ARFF) plus every Texas metro-month with gaps kept
figures/                 charts
```

## Data credits

Housing data from [Zillow Research](https://www.zillow.com/research/data/). Mortgage rates from Freddie Mac via [FRED](https://fred.stlouisfed.org/series/MORTGAGE30US), Federal Reserve Bank of St. Louis.
