"""Long-budget run (D=30, N=50, 10000 iterations, 10 runs), the setting reported by
Zheng & Luo (2019) for basic SSA; also counts how often the seasonal condition fires."""
import csv, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ssa import ssa
from benchmarks import FUNCTIONS

DIM, N, ITERS, RUNS = 30, 50, 10000, 10
rows = []
# seasonal-condition counts for the short budget (T=500, 30 runs)
with open(ROOT / "results" / "seasonal_triggers_T500.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["function", "mean", "max"])
    for name, (f, lo, hi) in FUNCTIONS.items():
        counts = []
        for s in range(30):
            st = {}
            ssa(f, lo, hi, DIM, N, 500, seed=s, stats=st)
            counts.append(st["season"])
        w.writerow([name, np.mean(counts), max(counts)])
for name, (f, lo, hi) in FUNCTIONS.items():
    vals, fired = [], []
    for s in range(RUNS):
        st = {}
        vals.append(ssa(f, lo, hi, DIM, N, ITERS, seed=s, stats=st)[1])
        fired.append(st["season"])
    v = np.array(vals)
    rows.append([name, v.mean(), v.std(ddof=1), np.median(v), v.min(), v.max(), np.mean(fired)])
    print(name, " ".join(f"{a:.4e}" for a in rows[-1][1:]))
with open(ROOT / "results" / "long_budget_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["function", "mean", "std", "median", "best", "worst", "mean_seasonal_triggers"])
    w.writerows(rows)
