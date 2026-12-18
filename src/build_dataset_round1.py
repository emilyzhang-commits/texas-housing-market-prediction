"""
First version of the dataset (Parts 1 and 2 of the project).
Merges 8 Zillow metro files + the FRED 30-year mortgage rate into one row per
(Texas metro, month), engineers features, and labels the class variable.
Keeps days_pending and sale_to_list, so only 30 metros have complete rows.
The final version is src/build_dataset.py.

Usage: python src/build_dataset_round1.py [raw_folder] [output_folder]
(defaults: data/raw and data/processed/round1)
"""
import sys, os
import pandas as pd
import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/processed/round1"
ID = ['RegionID', 'SizeRank', 'RegionName', 'RegionType', 'StateName']
FILES = {
    'zhvi':         'Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv',
    'inventory':    'Metro_invt_fs_uc_sfrcondo_sm_month.csv',
    'new_listings': 'Metro_new_listings_uc_sfrcondo_sm_month.csv',
    'new_pending':  'Metro_new_pending_uc_sfrcondo_sm_month.csv',
    'price_cut':    'Metro_perc_listings_price_cut_uc_sfrcondo_sm_month.csv',
    'days_pending': 'Metro_med_doz_pending_uc_sfrcondo_sm_month.csv',
    'sale_to_list': 'Metro_median_sale_to_list_uc_sfrcondo_sm_month.csv',
    'zori':         'Metro_zori_uc_sfrcondomfr_sm_sa_month.csv',
}
DOWN_FLAT_CUTOFF = 0.5   # +/- percent over 3 months

def to_long(fname, value):
    d = pd.read_csv(os.path.join(SRC, fname))
    d = d[d['StateName'] == 'TX']
    months = [c for c in d.columns if c not in ID]
    l = d.melt(id_vars=ID, value_vars=months, var_name='date', value_name=value)
    l['date'] = pd.to_datetime(l['date']).dt.to_period('M')
    return l

# 1. wide -> long, outer-join every Zillow file on (metro, month)
frames = {k: to_long(f, k) for k, f in FILES.items()}
meta = pd.concat([f[['RegionID', 'RegionName', 'SizeRank']] for f in frames.values()]).drop_duplicates('RegionID')
df = None
for k, f in frames.items():
    f = f[['RegionID', 'date', k]]
    df = f if df is None else df.merge(f, on=['RegionID', 'date'], how='outer')
df = df.merge(meta, on='RegionID', how='left')

# 2. mortgage rate (already monthly average from FRED)
m = pd.read_csv(os.path.join(SRC, 'MORTGAGE30US.csv'))
m.columns = ['date', 'mortgage_rate']
m['date'] = pd.to_datetime(m['date']).dt.to_period('M')
df = df.merge(m, on='date', how='left')
df = df.sort_values(['RegionID', 'date']).reset_index(drop=True)

# 3. feature engineering (all lags are within the same metro)
g = df.groupby('RegionID')
pct = lambda col, n: (df[col] / g[col].shift(n) - 1) * 100
df['zhvi_growth_past_1m']  = pct('zhvi', 1)
df['zhvi_growth_past_3m']  = pct('zhvi', 3)
df['zhvi_growth_past_6m']  = pct('zhvi', 6)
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

# 5. keep months where the listing data exists
df = df[df['date'] >= pd.Period('2018-03', 'M')]
df['date'] = df['date'].astype(str)
df = df.rename(columns={'RegionName': 'metro'})

PREDICTORS = ['zhvi_growth_past_3m', 'zhvi_growth_past_12m', 'inventory_yoy',
              'new_listings_yoy', 'price_cut_share', 'days_pending', 'sale_to_list',
              'months_of_supply', 'rent_growth_yoy', 'price_to_rent',
              'mortgage_rate', 'month', 'metro_size']
KEEP = ['RegionID', 'metro', 'date'] + PREDICTORS + ['future_growth_3m', 'growth_class']
RAW = ['zhvi', 'inventory', 'new_listings', 'new_pending', 'zori', 'price_cut',
       'zhvi_growth_past_1m', 'zhvi_growth_past_6m', 'SizeRank']

os.makedirs(OUT, exist_ok=True)
df[['RegionID', 'metro', 'date'] + RAW + PREDICTORS + ['future_growth_3m', 'growth_class']] \
    .to_csv(os.path.join(OUT, 'texas_metro_month_all_rows.csv'), index=False)
model = df.dropna(subset=PREDICTORS + ['growth_class'])[KEEP]
model.to_csv(os.path.join(OUT, 'texas_model_dataset.csv'), index=False)

# 6. ARFF for WEKA: no identifiers, no continuous target (it would leak the class)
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

write_arff(model, os.path.join(OUT, 'texas_model_dataset.arff'), 'texas_home_value_direction')

# 7. Time-based split for modeling (WEKA cannot see dates, so split here)
#    train: 2019-03 to 2023-12. test pool: 2024-01 to 2026-06, later split
#    50/50 into test and holdout in WEKA (Randomize + RemovePercentage).
SPLIT = '2024-01'
train, pool = model[model['date'] < SPLIT], model[model['date'] >= SPLIT]
write_arff(train, os.path.join(OUT, 'train_2019_2023.arff'), 'texas_train_2019_2023')
write_arff(pool, os.path.join(OUT, 'test_pool_2024_2026.arff'), 'texas_test_pool_2024_2026')

print('all rows:', len(df), '| model rows:', len(model), '| metros:', model['metro'].nunique(),
      '|', model['date'].min(), 'to', model['date'].max())
for name, part in [('train', train), ('test pool', pool)]:
    print(f'{name}: {len(part)} rows ({len(part) / len(model):.1%}),', part['date'].min(), 'to', part['date'].max(),
          '|', part['growth_class'].value_counts().reindex(['Down', 'Flat', 'Up']).to_dict())
