"""
Small helpers for redoing my WEKA work in Python.

  weka_split     reproduces WEKA's Randomize (seed) + RemovePercentage split row for row
  OneR           follows weka.classifiers.rules.OneR
  read_weka      pulls the main numbers out of a saved WEKA output file
"""
import math
import re
import numpy as np
import pandas as pd

CLASSES = ['Down', 'Flat', 'Up']


class JavaRandom:
    """java.util.Random. WEKA's Randomize filter shuffles with it."""
    MASK = (1 << 48) - 1

    def __init__(self, seed):
        self.state = (seed ^ 0x5DEECE66D) & self.MASK

    def _next(self, bits):
        self.state = (self.state * 0x5DEECE66D + 0xB) & self.MASK
        r = self.state >> (48 - bits)
        return r - (1 << bits) if r >= (1 << (bits - 1)) else r

    def next_int(self, bound):
        if bound & -bound == bound:
            return (bound * (self._next(31) & 0x7FFFFFFF)) >> 31
        while True:
            bits = self._next(31) & 0x7FFFFFFF
            val = bits % bound
            if bits - val + (bound - 1) < (1 << 31):
                return val


def weka_split(df, seed=42, percent=50):
    """Randomize(seed), then RemovePercentage(percent).
    Returns (kept, removed): kept is what RemovePercentage leaves, removed is what -V (invert) leaves."""
    order = list(range(len(df)))
    rng = JavaRandom(seed)
    for j in range(len(order) - 1, 0, -1):
        k = rng.next_int(j + 1)
        order[j], order[k] = order[k], order[j]
    shuffled = df.iloc[order].reset_index(drop=True)
    cut = math.floor(len(shuffled) * percent / 100 + 0.5)   # Java's Math.round
    return shuffled.iloc[cut:].reset_index(drop=True), shuffled.iloc[:cut].reset_index(drop=True)


class OneR:
    """One rule on the single predictor that makes the fewest training mistakes,
    built the way weka.classifiers.rules.OneR builds it."""

    def __init__(self, min_bucket=6, nominal=('month', 'metro_size')):
        self.min_bucket = min_bucket
        self.nominal = set(nominal)

    def numeric_rule(self, x, y):
        order = np.argsort(x, kind='mergesort')
        x, y = x[order], y[order]
        n, idx = len(x), {c: k for k, c in enumerate(CLASSES)}
        cuts, labels, correct, i = [], [], 0, 0
        while i < n:
            counts = np.zeros(len(CLASSES), int)
            while True:                          # fill until one class reaches the bucket size
                last = y[i]; counts[idx[last]] += 1; i += 1
                if counts[idx[last]] >= self.min_bucket or i >= n:
                    break
            while i < n and y[i] == last:        # keep going while the class stays the same
                counts[idx[y[i]]] += 1; i += 1
            while i < n and x[i - 1] == x[i]:    # never split between equal values
                counts[idx[y[i]]] += 1; i += 1
            majority = CLASSES[int(np.argmax(counts))]
            correct += counts.max()
            if labels and labels[-1] == majority:
                if i < n:
                    cuts[-1] = (x[i - 1] + x[i]) / 2
                else:
                    cuts.pop()
            else:
                labels.append(majority)
                if i < n:
                    cuts.append((x[i - 1] + x[i]) / 2)
        return (cuts[:len(labels) - 1], labels), n - correct

    def fit(self, X, y):
        y, best = np.asarray(y), None
        for col in X.columns:
            x = X[col].to_numpy(dtype=float)
            if col in self.nominal:
                rule = {v: pd.Series(y[x == v]).value_counts().idxmax() for v in np.unique(x)}
                errors, kind = sum((y[x == v] != c).sum() for v, c in rule.items()), 'nominal'
            else:
                rule, errors = self.numeric_rule(x, y)
                kind = 'numeric'
            if best is None or errors < best[0]:
                best = (errors, col, kind, rule)
        self.errors_, self.attribute_, self.kind_, self.rule_ = best
        self.default_ = pd.Series(y).value_counts().idxmax()
        return self

    def predict(self, X):
        x = X[self.attribute_].to_numpy(dtype=float)
        if self.kind_ == 'nominal':
            return np.array([self.rule_.get(v, self.default_) for v in x])
        cuts, labels = self.rule_
        return np.array(labels)[np.searchsorted(cuts, x, side='right')]

    def n_switches(self):
        return len(self.rule_[1]) - 1 if self.kind_ == 'numeric' else None

    def __repr__(self):
        if self.kind_ == 'nominal':
            return f'OneR on {self.attribute_}: {self.rule_}'
        cuts, labels = self.rule_
        edges = ['-inf'] + [f'{c:.4g}' for c in cuts] + ['inf']
        return f'OneR on {self.attribute_}: ' + ', '.join(
            f'[{a}, {b}) -> {l}' for a, b, l in zip(edges, edges[1:], labels))


def read_weka(path):
    """Main numbers from a WEKA classifier output: accuracy, Kappa, the Down row
    and column of the confusion matrix, Down precision and F1, Down ROC area,
    tree size and the confusion matrix itself."""
    text = open(path).read()
    out = {}
    m = re.search(r'Correctly Classified Instances\s+\d+\s+([\d.]+)\s*%', text)
    out['accuracy'] = float(m.group(1)) / 100
    out['kappa'] = float(re.search(r'Kappa statistic\s+(-?[\d.]+)', text).group(1))
    rows = re.findall(r'^\s*((?:\d+\s+){3})\|\s+\w = (\w+)', text, re.M)
    cm = pd.DataFrame([[int(v) for v in r[0].split()] for r in rows], index=[r[1] for r in rows], columns=CLASSES)
    tp, actual_down, predicted_down = cm.loc['Down', 'Down'], cm.loc['Down'].sum(), cm['Down'].sum()
    out['down_caught'] = f'{tp} / {actual_down}'
    out['down_tp_rate'] = tp / actual_down
    out['false_alarms'] = f'{predicted_down - tp} / {cm.values.sum() - actual_down}'
    out['fp_rate'] = (predicted_down - tp) / (cm.values.sum() - actual_down)
    out['down_precision'] = tp / predicted_down if predicted_down else np.nan
    out['down_f1'] = 2 * tp / (actual_down + predicted_down) if predicted_down else np.nan
    out['confusion'] = cm
    roc = re.search(r'^\s*(?:[\d.?]+\s+){6}([\d.?]+)\s+[\d.?]+\s+Down\s*$', text, re.M)
    out['down_roc_area'] = float(roc.group(1)) if roc else np.nan
    leaves = re.search(r'Number of Leaves\s*:\s*(\d+)', text)
    out['leaves'] = int(leaves.group(1)) if leaves else np.nan
    return out
