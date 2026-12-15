"""
Figures for the README, built from the raw FRED files and the saved WEKA results.
  fig1_rates.png        mortgage rate, 10-yr Treasury and their spread, with the data periods
  fig2_test_compare.png Down F1 and Kappa for the seven models on the test set
  fig3_holdout_cm.png   confusion matrix of the final model on the holdout set
Numbers come straight from the saved WEKA outputs (no hand copying).

Usage: python src/make_figures.py [raw_folder] [weka_results_folder] [figures_folder]
"""
import sys, os, re
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RAW = sys.argv[1] if len(sys.argv) > 1 else 'data/raw'
RES = sys.argv[2] if len(sys.argv) > 2 else 'results/weka'
FIG = sys.argv[3] if len(sys.argv) > 3 else 'figures'
os.makedirs(FIG, exist_ok=True)
INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
BLUE, ORANGE, GREY = '#257de0', '#f47230', '#b5b5b5'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#9a9a9a', 'text.color': INK,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2})

# ---- Figure 1: rates and spread
def fred(f, n):
    s = pd.read_csv(os.path.join(RAW, f)); s.columns = ['date', n]
    s['date'] = pd.to_datetime(s['date']); s[n] = pd.to_numeric(s[n], errors='coerce'); return s
r = fred('MORTGAGE30US.csv', 'mortgage').merge(fred('GS10.csv', 'treasury'), on='date')
r = r[(r['date'] >= '2019-03-01') & (r['date'] <= '2026-06-01')]
r['spread'] = r['mortgage'] - r['treasury']
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True, gridspec_kw={'height_ratios': [2, 1.2]})
periods = [('2019-03-01', '2022-09-30', 'Tuning train'), ('2023-01-01', '2023-12-31', 'Validation'),
           ('2024-01-01', '2026-06-30', 'Test + holdout')]
for ax in (a1, a2):
    for i, (s, e, _) in enumerate(periods):
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color='#f2f2f2' if i != 1 else '#e6eef9', lw=0, zorder=0)
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
a1.plot(r['date'], r['mortgage'], color=BLUE, lw=2, label='30-year mortgage rate')
a1.plot(r['date'], r['treasury'], color=ORANGE, lw=2, label='10-year Treasury yield (GS10)')
a1.set_ylabel('Percent'); a1.legend(frameon=False, loc='lower right', fontsize=8)
for s, e, lab in periods:
    mid = pd.Timestamp(s) + (pd.Timestamp(e) - pd.Timestamp(s)) / 2
    a1.text(mid, 7.9, lab, ha='center', va='bottom', fontsize=7.5, color=INK2)
a1.set_ylim(0, 8.6)
a2.plot(r['date'], r['spread'], color=INK, lw=2)
a2.set_ylabel('Spread (pp)'); a2.set_ylim(1, 3.2)
a1.set_title('Mortgage rate, 10-year Treasury yield and the spread between them, 2019-2026',
             loc='left', fontsize=10, color=INK)
fig.text(0.01, 0.005, 'Source: FRED (MORTGAGE30US, GS10), monthly averages. Spread = mortgage rate minus Treasury yield.',
         fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(FIG, 'fig1_rates.png'), dpi=300); plt.close(fig)

# ---- Figure 2: test-set comparison
t = pd.read_csv(os.path.join(RES, 'test_summary.csv'))
names = {'f01_zeror': 'ZeroR (baseline)', 'f02_oner_b30': 'OneR, -B 30 (baseline)',
         'f03_j48_m2_nonew': 'J48 -M 2, no new rate vars', 'f04_j48_m20_nonew': 'J48 -M 20, no new rate vars',
         'f05_j48_m2_new': 'J48 -M 2, with new rate vars', 'f06_logistic_nomonth': 'Logistic, month removed',
         'f07_rf_default': 'Random Forest (final)'}
t['label'] = t['run'].map(names)
t['f1'] = pd.to_numeric(t['down_f1'], errors='coerce').fillna(0)
t = t.iloc[::-1]
oner_k = float(t.loc[t['run'] == 'f02_oner_b30', 'kappa'].iloc[0])
col = [BLUE if x == 'f07_rf_default' else GREY for x in t['run']]
fig, (b1, b2) = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
for ax, vals, title in [(b1, t['f1'], 'Down F1'), (b2, t['kappa'], 'Kappa')]:
    ax.barh(t['label'], vals, color=col, height=0.6, edgecolor='white', linewidth=1)
    for y, v, run in zip(range(len(t)), vals, t['run']):
        txt = 'n/a' if (title == 'Down F1' and run == 'f01_zeror') else f'{v:.3f}'
        x = max(v, oner_k) if title == 'Kappa' else v
        ax.text(x + (0.004 if title == 'Kappa' else 0.006), y, txt, va='center', fontsize=7.5, color=INK)
    ax.set_title(title, loc='left', fontsize=9, color=INK); ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
b1.set_xlim(0, 0.58); b2.set_xlim(0, 0.21)
b2.axvline(oner_k, color=ORANGE, lw=1.5, ls='--')
b2.text(oner_k, len(t) - 0.35, f'OneR threshold {oner_k:.3f}', color=INK2, fontsize=7, ha='center')
fig.suptitle('Model comparison on the test set (n = 466)', x=0.01, ha='left', fontsize=10, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(FIG, 'fig2_test_compare.png'), dpi=300); plt.close(fig)

# ---- Figure 3: holdout confusion matrix
txt = open(os.path.join(RES, 'output', 'h01_rf_holdout.txt')).read()
block = txt.split('=== Confusion Matrix ===')[1]
m = [list(map(int, re.findall(r'\d+', line.split('|')[0]))) for line in block.strip().splitlines()[1:4]]
cls = ['Down', 'Flat', 'Up']
fig, ax = plt.subplots(figsize=(4.2, 3.2))
rowpct = [[v / sum(row) for v in row] for row in m]
ax.imshow(rowpct, cmap='Blues', vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f'{m[i][j]}\n({rowpct[i][j]:.0%})', ha='center', va='center', fontsize=8.5,
                color='white' if rowpct[i][j] > 0.55 else INK)
ax.set_xticks(range(3), cls); ax.set_yticks(range(3), cls)
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
fig.text(0.01, 0.96, 'Random Forest on the holdout set (n = 467)', fontsize=9.5, color=INK, va='top')
fig.text(0.01, 0.01, 'Row percentages: share of each actual class.', fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.92)); fig.savefig(os.path.join(FIG, 'fig3_holdout_cm.png'), dpi=300); plt.close(fig)
print('saved to', FIG)
