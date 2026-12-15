"""
Build the modeling files from the raw Zillow and FRED downloads.

Steps:
  * Merge six Zillow metro files and two FRED series into one row per Texas metro per month.
  * Engineer 13 predictors, including two rate features:
      mortgage_spread       = 30-yr mortgage rate - 10-yr Treasury yield (GS10)
      mortgage_rate_chg_12m = mortgage rate now - mortgage rate 12 months ago
  * Label each row Down / Flat / Up from ZHVI growth over the next 3 months (cutoff +/-0.5%).
  * Split by time. Each training set ends 3 months before the period it is evaluated on,
    so no training label looks into the evaluation period.

Days to pending and sale-to-list ratio are left out: they are missing for most small
metros, and keeping them would drop a large share of rows.

Output (data/processed/):
  train_tune   2019-03 .. 2022-09   train while tuning settings
  valid_2023   2023-01 .. 2023-12   evaluate while tuning settings
  train_full   2019-03 .. 2023-09   final training after settings are chosen
  test         half of 2024-01 ..   compare and choose models
  holdout      other half           used once, by the chosen model only
Each split is written as .arff (for WEKA) and _rows.csv (same rows plus metro and date).

Usage: python src/build_dataset.py [raw_folder] [output_folder]
"""
import sys, os
import pandas as pd
import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/processed"
ID = ['RegionID', 'SizeRank', 'RegionName', 'RegionType', 'StateName']
FILES = {
    'zhvi':         'Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv',
    'inventory':    'Metro_invt_fs_uc_sfrcondo_sm_month.csv',
    'new_listings': 'Metro_new_listings_uc_sfrcondo_sm_month.csv',
    'new_pending':  'Metro_new_pending_uc_sfrcondo_sm_month.csv',
    'price_cut':    'Metro_perc_listings_price_cut_uc_sfrcondo_sm_month.csv',
    'zori':         'Metro_zori_uc_sfrcondomfr_sm_sa_month.csv',
}
DOWN_FLAT_CUTOFF = 0.5   # +/- percent over 3 months
SEED = 706               # fixed seed for the test / holdout split

def to_long(fname, value):
    d = pd.read_csv(os.path.join(SRC, fname))
    d = d[d['StateName'] == 'TX']
    months = [c for c in d.columns if c not in ID]
    l = d.melt(id_vars=ID, value_vars=months, var_name='date', value_name=value)
    l['date'] = pd.to_datetime(l['date']).dt.to_period('M')
    return l

def fred(fname, name):
    s = pd.read_csv(os.path.join(SRC, fname))
    s.columns = ['date', name]
    s['date'] = pd.to_datetime(s['date']).dt.to_period('M')
    s[name] = pd.to_numeric(s[name], errors='coerce')
    return s

# 1. wide -> long, outer-join every Zillow file on (metro, month)
frames = {k: to_long(f, k) for k, f in FILES.items()}
meta = pd.concat([f[['RegionID', 'RegionName', 'SizeRank']] for f in frames.values()]).drop_duplicates('RegionID')
df = None
for k, f in frames.items():
    f = f[['RegionID', 'date', k]]
    df = f if df is None else df.merge(f, on=['RegionID', 'date'], how='outer')
df = df.merge(meta, on='RegionID', how='left')

# 2. national rates (monthly averages from FRED)
rates = fred('MORTGAGE30US.csv', 'mortgage_rate').merge(fred('GS10.csv', 'treasury_10y'), on='date', how='left')
rates = rates.sort_values('date').reset_index(drop=True)
rates['mortgage_spread'] = rates['mortgage_rate'] - rates['treasury_10y']
rates['mortgage_rate_chg_12m'] = rates['mortgage_rate'] - rates['mortgage_rate'].shift(12)
df = df.merge(rates, on='date', how='left')
df = df.sort_values(['RegionID', 'date']).reset_index(drop=True)

# 3. feature engineering (all lags are within the same metro)
g = df.groupby('RegionID')
pct = lambda col, n: (df[col] / g[col].shift(n) - 1) * 100
df['zhvi_growth_past_3m']  = pct('zhvi', 3)
df['zhvi_growth_past_12m'] = pct('zhvi', 12)
df['inventory_yoy']        = pct('inventory', 12)
df['new_listings_yoy']     = pct('new_listings', 12)
df['rent_growth_yoy']      = pct('zori', 12)
df['price_cut_share']      = df['price_cut'] * 100
df['months_of_supply']     = df['inventory'] / df['new_pending']
df['price_to_rent']        = df['zhvi'] / (df['zori'] * 12)
df['month']                = df['date'].dt.month
df['metro_size'] = pd.cut(df['SizeRank'], [0, 50, 200, 10**6],
                          labels=['Large', 'Mid', 'Small']).astype(str)

# 4. targets: future 3-month ZHVI growth and its class
df['future_growth_3m'] = (g['zhvi'].shift(-3) / df['zhvi'] - 1) * 100
df['growth_class'] = pd.cut(df['future_growth_3m'],
                            [-np.inf, -DOWN_FLAT_CUTOFF, DOWN_FLAT_CUTOFF, np.inf],
                            labels=['Down', 'Flat', 'Up']).astype(str).replace('nan', np.nan)

df = df[df['date'] >= pd.Period('2018-03', 'M')].copy()
df['date'] = df['date'].astype(str)
df = df.rename(columns={'RegionName': 'metro'})

PREDICTORS = ['zhvi_growth_past_3m', 'zhvi_growth_past_12m', 'inventory_yoy',
              'new_listings_yoy', 'price_cut_share', 'months_of_supply',
              'rent_growth_yoy', 'price_to_rent', 'mortgage_rate',
              'mortgage_spread', 'mortgage_rate_chg_12m', 'month', 'metro_size']
model = df.dropna(subset=PREDICTORS + ['growth_class'])[
    ['RegionID', 'metro', 'date'] + PREDICTORS + ['treasury_10y', 'future_growth_3m', 'growth_class']]

def write_arff(rows, path, relation):
    with open(path, 'w') as f:
        f.write(f'@RELATION {relation}\n\n')
        for c in PREDICTORS:
            if c == 'month':
                f.write('@ATTRIBUTE month {1,2,3,4,5,6,7,8,9,10,11,12}\n')
            elif c == 'metro_size':
                f.write('@ATTRIBUTE metro_size {Large,Mid,Small}\n')
            else:
                f.write(f'@ATTRIBUTE {c} NUMERIC\n')
        f.write('@ATTRIBUTE growth_class {Down,Flat,Up}\n\n@DATA\n')
        for _, r in rows.iterrows():
            vals = [str(int(r[c])) if c == 'month' else (r[c] if c == 'metro_size' else f'{r[c]:.4f}') for c in PREDICTORS]
            f.write(','.join(vals + [r['growth_class']]) + '\n')

# 5. splits. A row's label uses ZHVI 3 months ahead, so each training set ends
#    3 months before the period it is evaluated on.
d = model['date']
pool = model[d >= '2024-01']
test = pool.sample(frac=0.5, random_state=SEED).sort_index()
holdout = pool.drop(test.index)
splits = {
    'train_tune': model[(d >= '2019-03') & (d <= '2022-09')],
    'valid_2023': model[(d >= '2023-01') & (d <= '2023-12')],
    'train_full': model[(d >= '2019-03') & (d <= '2023-09')],
    'test': test,
    'holdout': holdout,
}
os.makedirs(OUT, exist_ok=True)
model.to_csv(os.path.join(OUT, 'all_model_rows.csv'), index=False)
for name, part in splits.items():
    write_arff(part, os.path.join(OUT, f'{name}.arff'), f'texas_{name}')
    part.to_csv(os.path.join(OUT, f'{name}_rows.csv'), index=False)

print('model rows:', len(model), '| metros:', model['metro'].nunique(), '|', d.min(), 'to', d.max())
for name, part in splits.items():
    print(f'{name:11s} {len(part):5d} rows  {part["date"].min()} to {part["date"].max()}  ',
          part['growth_class'].value_counts().reindex(['Down', 'Flat', 'Up']).to_dict())
