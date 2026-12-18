# Texas Housing Market Prediction

Given what a Texas metro's housing market looks like this month, can we tell whether its typical home value will fall, stay flat or rise over the next three months?

I built this for a graduate data mining course, using 2,073 metro-months from 36 Texas metros (March 2019 to June 2026) assembled from Zillow Research and FRED data. The modeling for the course was done in WEKA. After the course I redid it in Python.

**Short answer:** yes, for a group of metros, not for a single one. The final model, a random forest, scored almost the same on a holdout set it had never seen as on the test set, so the result holds up and is not luck. When it warns that values will fall, it is right 47% of the time, against 31% for random guessing, and it catches about 4 in 10 real declines. That makes it useful for spotting where declines are more likely across a diversified set of metros, not for calling one metro's next three months. The ceiling comes from the data more than the model: before 2022 there were almost no declines to learn from, and the market since then behaves differently from the years the model trained on.

![Share of Down, Flat and Up months by year](figures/class_mix_by_year.png)

This chart is the core difficulty. From 2019 through 2021 nearly every metro-month was followed by rising values. Since 2022 declines have become common. A model trained on the earlier years has very few declines to learn from and is then tested on a different kind of market.

## What's in here

Four things to read:

- **[Project story](notebooks/project_story.ipynb)** (Jupyter notebook): the full project, in the order I did it. Part 1 (exploring the data), Part 2 (a first model that looked great in training and fell apart on newer data), Part 3 (what I changed and the final results) and what I checked after the course. The text keeps the WEKA numbers from the course, and the code cells redo each step in Python next to them.
- **[Project slides](docs/project_slides.pdf)**: the whole project as one slide deck. My Part 1&2 slides (the question, the data and the first draft model), then the final round.
- **[Part 1&2 report](docs/part1_and_2_report.pdf)**: the report I turned in for Part 2. It starts with the revised Part 1 project plan, then the first draft model and how I worked out why it failed.
- **[Final report](docs/final_report.pdf)**: the report I submitted for the final round, with every table.

Everything else is project files: the code in `src/`, the exact rows every model was trained and tested on in `data/processed/`, and the raw WEKA output for every run in `results/weka/`.

## Running the notebook

The data the models used is already in the repo, so the notebook runs as is:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/project_story.ipynb
```

The raw Zillow and FRED downloads are not included. `src/build_dataset_round1.py` (Part 2) and `src/build_dataset.py` (Part 3) rebuild the data from them.

## Repo layout

```
notebooks/project_story.ipynb   the whole project step by step, with outputs
docs/                           project slides, Part 1&2 report, final report
src/build_dataset_round1.py     Part 2 data set and train/test files
src/build_dataset.py            Part 3: features, labels and time-based splits
src/weka_tools.py               copies WEKA's split and OneR, reads WEKA output files
src/make_figures.py             rate chart and charts from the WEKA results
data/processed/                 Part 3 splits as .arff (WEKA) and _rows.csv (with metro and date)
data/processed/round1/          Part 2 data set and splits
results/weka/output/            raw WEKA output, Part 3 (t = tuning, f = test, h = holdout)
results/weka/round1/            raw WEKA output, Part 2
results/weka/*.csv              Part 3 results collected into tables
figures/                        charts used in the notebook
```

## Data credits and references

Housing data from [Zillow Research](https://www.zillow.com/research/data/). Mortgage rates from Freddie Mac and 10-year Treasury yields from the Federal Reserve Board (H.15), both via [FRED](https://fred.stlouisfed.org/), Federal Reserve Bank of St. Louis.

Background reading that shaped the design: Case & Shiller (1989) on momentum in house prices; Bergmeir & Benítez (2012) on cross-validation with time series; He & Garcia (2009) on imbalanced classes; Breiman (2001) on random forests; Gordon (2023, Richmond Fed) and Frame & McCormick (2023, Dallas Fed) on mortgage spreads; Landis & Koch (1977) on interpreting Kappa.
