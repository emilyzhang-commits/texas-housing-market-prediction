"""
Charts for the README: one distribution per kept variable, home values in the
four large metros, and the class mix by year.

Usage: python src/make_figures.py [processed_folder] [figures_folder]
(defaults: data/processed and figures)
"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = sys.argv[1] if len(sys.argv) > 1 else 'data/processed'
FIG = sys.argv[2] if len(sys.argv) > 2 else 'figures'
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#9a9a9a',
                     'axes.labelcolor': '#333', 'xtick.color': '#555', 'ytick.color': '#555'})
GREY, BLUE = '#8c8c8c', '#2f6db5'
CLS = {'Down': '#c0504d', 'Flat': '#b5b5b5', 'Up': '#7fae87'}

m = pd.read_csv(os.path.join(DATA, 'texas_model_dataset.csv'))
a = pd.read_csv(os.path.join(DATA, 'texas_metro_month_all_rows.csv'))

NUM = [('zhvi_growth_past_3m', 'ZHVI growth, past 3 months (%)'),
       ('zhvi_growth_past_12m', 'ZHVI growth, past 12 months (%)'),
       ('inventory_yoy', 'Inventory, year-over-year change (%)'),
       ('new_listings_yoy', 'New listings, year-over-year change (%)'),
       ('price_cut_share', 'Listings with a price cut (%)'),
       ('days_pending', 'Median days to pending (days)'),
       ('sale_to_list', 'Median sale-to-list ratio'),
       ('months_of_supply', 'Months of supply (inventory / new pending)'),
       ('rent_growth_yoy', 'Rent (ZORI) growth, year-over-year (%)'),
       ('price_to_rent', 'Price-to-rent ratio (ZHVI / annual rent)'),
       ('mortgage_rate', '30-year mortgage rate (%)')]
CAT = [('month', 'Month of year (1-12)', list(range(1, 13)), None),
       ('metro_size', 'Metro size tier', ['Large', 'Mid', 'Small'], None),
       ('growth_class', 'CLASS: growth_class (next 3 months)', ['Down', 'Flat', 'Up'], CLS)]

def hist(ax, c, t):
    v = m[c]
    ax.hist(v, bins=30, color=GREY, edgecolor='white', linewidth=0.6)
    ax.axvline(v.median(), color=BLUE, lw=1.5)
    ax.set_title(t, fontsize=9.5, loc='left', color='#222')
    ax.text(0.98, 0.92, f'median {v.median():.2f}', transform=ax.transAxes, ha='right', color=BLUE, fontsize=8)
    ax.set_ylabel('rows', fontsize=8)

def bar(ax, c, t, order, colors=None):
    vc = m[c].value_counts().reindex(order)
    col = [colors[k] for k in order] if colors else GREY
    bars = ax.bar([str(o) for o in order], vc.values, color=col, width=0.7)
    for r, val in zip(bars, vc.values):
        ax.text(r.get_x() + r.get_width() / 2, val, f'{val}', ha='center', va='bottom', fontsize=7.5, color='#333')
    ax.set_title(t, fontsize=9.5, loc='left', color='#222')
    ax.set_ylabel('rows', fontsize=8)

# 1. every kept variable on one page
fig, axs = plt.subplots(5, 3, figsize=(12, 15))
axs = axs.ravel()
for i, (c, t) in enumerate(NUM):
    hist(axs[i], c, t)
for j, (c, t, o, cl) in enumerate(CAT):
    bar(axs[11 + j], c, t, o, cl)
axs[14].axis('off')
fig.suptitle(f'Distribution of each kept variable (n = {len(m):,} metro-months, {m.metro.nunique()} Texas metros)',
             x=0.01, ha='left', fontsize=12, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig(os.path.join(FIG, 'all_variables.png'), dpi=150)

# 2. home values in the four large metros
f, ax = plt.subplots(figsize=(9, 3.6))
for name, col, lw in [('Houston, TX', '#bdbdbd', 1.2), ('San Antonio, TX', '#9e9e9e', 1.2),
                      ('Austin, TX', '#6e6e6e', 1.2), ('Dallas, TX', BLUE, 2.2)]:
    s = a[a.metro == name]
    x = pd.PeriodIndex(s.date, freq='M').to_timestamp()
    ax.plot(x, s.zhvi / 1000, color=col, lw=lw)
    ax.text(x[-1], s.zhvi.iloc[-1] / 1000, '  ' + name.replace(', TX', ''),
            color='#888' if col == '#bdbdbd' else col, va='center', fontsize=8.5)
ax.set_ylabel('typical home value ($ thousands)')
ax.set_title('Typical home value (ZHVI) in the four large Texas metros, 2018-2026', loc='left', fontsize=10.5)
ax.set_xlim(right=pd.Timestamp('2027-09-01'))
f.tight_layout()
f.savefig(os.path.join(FIG, 'zhvi_large_metros.png'), dpi=150)

# 3. class mix by year
m['year'] = m.date.str[:4]
share = pd.crosstab(m.year, m.growth_class, normalize='index')[['Down', 'Flat', 'Up']]
n = m.groupby('year').size()
f, ax = plt.subplots(figsize=(9, 4))
bottom = pd.Series(0.0, index=share.index)
for c in ['Down', 'Flat', 'Up']:
    ax.bar(share.index, share[c], bottom=bottom, color=CLS[c], width=0.62, label=c, edgecolor='white', linewidth=1)
    bottom += share[c]
for yr in share.index:
    d = share.loc[yr, 'Down']
    ax.text(yr, d + 0.02, f'{d:.0%}', ha='center', fontsize=9, fontweight='bold', color='#222')
    ax.text(yr, -0.09, f'n = {n[yr]}', ha='center', fontsize=8, color='#666')
ax.set_ylim(-0.12, 1)
ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(['0%', '50%', '100%'])
ax.set_title(f'Share of Down months rose from almost none before 2022 to {share.Down.iloc[-1]:.0%} in {share.index[-1]}',
             loc='left', fontsize=11, pad=14)
ax.legend(ncol=3, frameon=False, loc='lower right', bbox_to_anchor=(1, 1.0), fontsize=8.5)
ax.text(0, -0.2, f'{m.date.min()[:4]} starts in {m.date.min()}; {share.index[-1]} runs to {m.date.max()}. Bold = Down share.',
        transform=ax.transAxes, fontsize=8, color='#666')
f.tight_layout()
f.savefig(os.path.join(FIG, 'class_mix_by_year.png'), dpi=150)
print('figures written to', FIG)
