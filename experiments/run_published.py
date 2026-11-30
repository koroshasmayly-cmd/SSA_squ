"""Compare the basic SSA with published values for basic SSA.

Source: L. Chen, B. Zhao, Y. Ma, "FSSSA: A fuzzy squirrel search algorithm based on
wide-area search for numerical and engineering optimization problems",
Mathematics 11(17), 3722, 2023, doi:10.3390/math11173722, Table 6, column SSA
(30 dimensions, 20,000 function evaluations, 30 runs).  The text of that comparison
does not state a population size; 50 is the value the article gives for SSA elsewhere.
N=20 and N=100 are also run to see whether the conclusion depends on this choice.

ssa() evaluates N points at start and N per iteration, so FES // N - 1 iterations
give exactly 20,000 evaluations.
"""
import csv, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ssa import ssa
from benchmarks import FUNCTIONS

DIM, N, FES, RUNS = 30, 50, 20_000, 30
ITERS = FES // N - 1
# function: [(row in the source table, mean, std)]; Rosenbrock is not in the visible list
PUBLISHED = {
    "Sphere": [("F1", 3.63e-5, 1.86e-4)],
    "Rastrigin": [("F5", 4.13e-4, 5.53e-4), ("F11", 1.42e-3, 4.02e-3)],
    "Ackley": [("F13", 2.49e-2, 3.23e-2)],
    "Griewank": [("F14", 1.17e-3, 6.03e-3)],
}

rows = []
for name, entries in PUBLISHED.items():
    f, lo, hi = FUNCTIONS[name]
    evals = [0]

    def counted(x, f=f):
        evals[0] += len(x)
        return f(x)

    v = []
    for s in range(RUNS):
        evals[0] = 0
        v.append(ssa(counted, lo, hi, DIM, N, ITERS, seed=s)[1])
        assert evals[0] == FES, evals
    v = np.array(v)
    for label, pm, ps in entries:
        rows.append([name, label, pm, ps, v.mean(), v.std(ddof=1), np.median(v), v.min(),
                     v.mean() / pm, int(np.sum(v <= pm))])
        print(name, label, " ".join(f"{a:.3e}" for a in rows[-1][2:]))

with open(ROOT / "results" / "published_comparison.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["function", "source_row", "published_mean", "published_std", "mean", "std",
                "median", "best", "mean_ratio", "runs_at_or_below_published_mean"])
    w.writerows(rows)

pop = []
for name, entries in PUBLISHED.items():
    f, lo, hi = FUNCTIONS[name]
    for n in (20, 50, 100):
        v = np.array([ssa(f, lo, hi, DIM, n, FES // n - 1, seed=s)[1] for s in range(RUNS)])
        low = min(pm for _, pm, _ in entries)
        high = max(pm for _, pm, _ in entries)
        pop.append([name, n, v.mean(), v.std(ddof=1), v.min(),
                    int(np.sum(v <= low)), int(np.sum(v <= high))])
        print(pop[-1])
with open(ROOT / "results" / "published_population.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["function", "population", "mean", "std", "best",
                "runs_le_lowest_published_mean", "runs_le_highest_published_mean"])
    w.writerows(pop)
