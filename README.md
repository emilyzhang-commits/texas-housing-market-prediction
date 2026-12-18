# Texas Housing Market Prediction

Given what a Texas metro's housing market looks like this month, can we tell whether its typical home value will fall, stay flat or rise over the next three months?

I built this for a graduate data mining course, using 2,073 metro-months from 36 Texas metros (March 2019 to June 2026) assembled from Zillow Research and FRED data. Dallas-Fort Worth is the market I care most about, but one metro alone only has about 90 usable months, so the models learn from all of Texas.

**Short answer:** only a little. The final model, a random forest, caught 41% of real declines on data it had never seen, and 47% of its "Down" calls were right. That is better than chance (random guessing would be right about 31% of the time), but the agreement is slight (Cohen's Kappa 0.144). It could help flag where a decline is somewhat more likely, but it is not something to act on alone.

![Project poster](docs/project_poster.png)

## Start here

If you'd rather not read code, these are the easiest way in:

- **[Project poster](docs/project_poster.pdf)** (one page): the question, the data, what I changed and why, and the results.
- **[Project slides](docs/project_slides.pdf)** (23 slides): the whole story. My first model looked great in training and fell apart on newer data; the slides follow how I worked out why, what I changed, what the final model can and can't do, and a later check in Python.
- **[Final report](docs/final_report.pdf)** (7 pages): the written version of the final round, with every table. It was written for the course, where the modeling had to be done in WEKA, so it shows the WEKA results.

If you want the whole process step by step, **[`notebooks/project_story.ipynb`](notebooks/project_story.ipynb)** walks through Part 1 (exploring the data), Part 2 (the first draft and why it failed), Part 3 (the final round) and what I checked after the course. The text keeps the WEKA numbers from the course, and the code cells redo each step in Python next to them, so anyone can run it and see whether my conclusions survive a second implementation. Mostly they do, and the places where they don't turned out to be the most useful part of the project.

![Share of Down, Flat and Up months by year](figures/class_mix_by_year.png)

This chart is the core difficulty. From 2019 through 2021 nearly every metro-month was followed by rising values. Since 2022 declines have become common, about 30% of months by 2024 to 2026. A model trained on the earlier years has very few declines to learn from and is then tested on a different kind of market.

## What gets predicted

`growth_class` compares Zillow's Home Value Index (ZHVI) three months ahead with the current month:

| Class | Rule |
|---|---|
| Down | ZHVI falls by more than 0.5% |
| Flat | change between -0.5% and +0.5% |
| Up | ZHVI rises by more than 0.5% |

I treat **Down as the class that matters most**. A buyer or investor who expects prices to rise and buys right before a drop is stuck with an asset bought at the top. Missing a rise mostly means a missed opportunity. So the main measure is **Down F1**, which rewards catching declines and being right when the model raises an alarm. **Cohen's Kappa** is a guardrail on top of that, since F1 alone says nothing about whether Flat and Up are being told apart. I don't use accuracy for decisions, because always guessing "Up" is 74% accurate on the training data while catching zero declines.

## Data

Six monthly metro-level files from Zillow Research and two series from FRED, merged into one row per metro per month:

| Source | Measure |
|---|---|
| Zillow ZHVI | typical home value |
| Zillow For-Sale Inventory | homes listed for sale |
| Zillow New Listings | homes newly listed |
| Zillow Newly Pending Listings | homes newly under contract |
| Zillow Share of Listings With a Price Cut | seller pricing pressure |
| Zillow ZORI (all homes plus multifamily) | typical rent |
| FRED MORTGAGE30US | 30-year fixed mortgage rate |
| FRED GS10 | 10-year Treasury yield |

From these I built 13 predictors: past 3- and 12-month home value growth, year-over-year changes in inventory, new listings and rent, price-cut share, months of supply, price-to-rent ratio, mortgage rate, mortgage spread, 12-month change in the mortgage rate, calendar month, and metro size.

The **mortgage spread** is the mortgage rate minus the 10-year Treasury yield. Mortgage rates normally follow Treasury yields, so the gap between them is roughly the extra that lenders charge for risk and uncertainty. It widened sharply during the 2022 rate shock. My instructor suggested adding it, on the idea that it might help tell a market in shock apart from one that has adjusted to high rates.

![Mortgage rate, Treasury yield and spread](figures/fig1_rates.png)

## How I set it up

**Splitting by time, with gaps.** Each label looks three months ahead, so neighboring months share most of their outcome window. In my first draft I used ordinary 10-fold cross-validation, and it looked far better than the model actually did on later data, because it was being tested on near-copies of its training rows. So every split here is by time, and each training period ends three months before the period it is evaluated on:

| Set | Period | Rows | Down share | Used for |
|---|---|---|---|---|
| Tuning train | Mar 2019 to Sep 2022 | 784 | 3.8% | training while choosing settings |
| Validation | 2023 | 291 | 25.8% | choosing settings |
| Full train | Mar 2019 to Sep 2023 | 1,061 | 10.7% | final training |
| Test | half of Jan 2024 to Jun 2026 | 466 | 28.5% | comparing models |
| Holdout | other half | 467 | 30.8% | one final check, chosen model only |

**Writing the selection rule down first.** Before looking at any test results, I fixed the rule for choosing the final model: highest Down F1 on the test set, among models whose Kappa beats the OneR baseline. If two are within 0.02 on Down F1, the higher Kappa wins. The holdout set was then opened exactly once, by that one model.

**Models.** ZeroR and OneR as baselines, J48 decision trees (including cost-sensitive versions that weight a missed decline 2x or 3x), logistic regression, and a random forest.

## Results

On the test set (466 rows):

| Model | Down recall | Down F1 | Kappa |
|---|---|---|---|
| ZeroR (always "Up") | 0% | n/a | 0.000 |
| OneR, bucket 30 (baseline) | 48.9% | 0.466 | 0.146 |
| J48, leaf 20, first-draft features | 50.4% | 0.477 | 0.113 |
| J48, leaf 2, with new rate features | 56.4% | 0.456 | 0.089 |
| Logistic regression, no month | 39.1% | 0.437 | 0.129 |
| **Random forest, 100 trees** | 42.1% | 0.439 | **0.162** |

Only the random forest beat OneR's Kappa, so the rule picked it, even though a few models had a higher Down F1. On the holdout set it scored almost the same as on test (Down recall 41.0%, F1 0.437, Kappa 0.144), which suggests the test score was not just luck from comparing seven models.

![Random forest on the holdout set](figures/fig3_holdout_cm.png)

A few things I learned along the way:

- **Tuning was weak almost everywhere.** With only 30 declines in the tuning data, most settings caught almost no declines in 2023.
- **Cost-sensitive learning didn't help.** Weighting a missed decline more heavily makes the few existing examples count more, but it doesn't give the model new information about what a decline looks like.
- **The new rate features helped a little at best.** Adding them to the same tree raised Down recall from 49.6% to 56.4% but lowered Kappa, and the differences are small.

## What the Python version added

The Python code in the notebook uses exactly the same rows. OneR and logistic regression (without month) match WEKA to the third decimal on the tuning data, and the trees differ in the expected way (WEKA's J48 prunes, scikit-learn's tree doesn't). The overall conclusion is the same in both tools. Two things came out of it that I hadn't seen in WEKA:

**The baseline I used as a gate was unstable.** The mortgage spread is a national number, so all 36 metros share one value each month. OneR sorts rows by value, and the order among tied rows is arbitrary. That order alone moves the spread rule's score on the training data between 802 and 822 correct rows. WEKA's ordering happened to make OneR pick past 3-month growth (test Kappa 0.146). Python's ordering makes it pick the spread (test Kappa 0). Since my selection rule depended on that number, it picks a different model in each tool.

**The random forest moves with its seed.** Across 20 seeds, its test Kappa ranges from 0.130 to 0.200 (mean 0.157) and its holdout Kappa from 0.103 to 0.171 (mean 0.134). In WEKA it cleared the 0.146 threshold by 0.016, which is well within that noise.

![Random forest Kappa across seeds](figures/rf_seed_spread.png)

So the headline holds: short-term direction is only slightly predictable from these signals, with Kappa around 0.13 to 0.16 however you run it. What is less certain is that the random forest was clearly the best choice. Next time I would average a forest over several seeds before comparing it, and check that any baseline used as a threshold gives the same answer under different row orders.

## Limitations

- **Few declines to learn from.** Only 114 of 1,061 training rows are Down, mostly from 2022 to 2023. Adding metros outside Texas that went through high-rate periods would probably help more than a new algorithm.
- **Test and holdout share a period.** Both are random halves of 2024 to 2026, so the same metro's neighboring months appear in both. A holdout from a later period would be a stricter test.
- **Small validation year.** 2023 had 75 declines, so a handful of rows decided some tuning choices.
- **Smaller metros are thin.** Days to pending and sale-to-list ratio were dropped because most small metros don't report them.

## Reproduce it

The raw Zillow and FRED files are not included, since both sources revise them regularly.

1. From [Zillow Research Housing Data](https://www.zillow.com/research/data/), with Metro & U.S. geography and the smoothed monthly versions, download:
   - `Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv`
   - `Metro_invt_fs_uc_sfrcondo_sm_month.csv`
   - `Metro_new_listings_uc_sfrcondo_sm_month.csv`
   - `Metro_new_pending_uc_sfrcondo_sm_month.csv`
   - `Metro_perc_listings_price_cut_uc_sfrcondo_sm_month.csv`
   - `Metro_zori_uc_sfrcondomfr_sm_sa_month.csv`
2. From FRED, download [MORTGAGE30US](https://fred.stlouisfed.org/series/MORTGAGE30US) and [GS10](https://fred.stlouisfed.org/series/GS10) as CSV, with frequency set to Monthly (average for the mortgage rate).
3. Put all eight files in `data/raw/`, then from the repo root:

```bash
pip install -r requirements.txt
python src/build_dataset.py          # final-round splits, written to data/processed/
python src/build_dataset_round1.py   # first-draft (Part 2) data, written to data/processed/round1/
python src/make_figures.py       # rate chart and WEKA result charts
jupyter notebook notebooks/project_story.ipynb
```

The processed files are already in the repo, so you can skip steps 1 to 3 and open the notebook directly. With newer downloads the numbers may shift a little, because Zillow revises past values. The files here were downloaded in October and December 2026.

To check the WEKA runs, open the `.arff` files in `data/processed/` (or `data/processed/round1/` for the first draft) in WEKA 3.8. The exact settings for every run are in the first lines of each file in `results/weka/output/` and `results/weka/round1/`.

## Repo layout

```
docs/                              poster (PNG and PDF), slides and report (PDF)
notebooks/project_story.ipynb      the whole project step by step, Part 1 to after the course, with outputs
src/build_dataset.py               final round: merge sources, build features and labels, split by time
src/build_dataset_round1.py        first draft (Part 2) data set and train/test files
src/weka_tools.py                  helpers that copy WEKA's split and OneR, and read WEKA output files
src/make_figures.py                rate chart and charts from the WEKA results
data/processed/                    final-round splits as .arff (WEKA) and _rows.csv (with metro and date)
data/processed/round1/             first-draft data set and splits
results/weka/output/               raw WEKA output, final round (t = tuning, f = test, h = holdout)
results/weka/round1/               raw WEKA output, first draft
results/weka/*.csv                 the final-round results collected into tables
figures/                           charts used here and in the notebook
```

## Data credits and references

Housing data from [Zillow Research](https://www.zillow.com/research/data/). Mortgage rates from Freddie Mac and 10-year Treasury yields from the Federal Reserve Board (H.15), both via [FRED](https://fred.stlouisfed.org/), Federal Reserve Bank of St. Louis.

Background reading that shaped the design: Case & Shiller (1989) on momentum in house prices; Bergmeir & Benítez (2012) on cross-validation with time series; He & Garcia (2009) on imbalanced classes; Breiman (2001) on random forests; Gordon (2023, Richmond Fed) and Frame & McCormick (2023, Dallas Fed) on mortgage spreads; Landis & Koch (1977) on interpreting Kappa.
