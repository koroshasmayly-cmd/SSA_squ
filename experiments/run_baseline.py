"""Reproduce: python experiments/run_baseline.py   (writes into results/)"""
import csv, platform, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ssa import ssa
from benchmarks import FUNCTIONS

DIM, N, ITERS, RUNS = 30, 50, 500, 30
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
rows, curves, finals = [], {}, {}
for shifted in (False, True):
    for k, (name, (f, lo, hi)) in enumerate(FUNCTIONS.items()):
        # shifted variant: optimum moved by a fixed random vector (within 40% of the half-range)
        o = np.random.default_rng(1000 + k).uniform(0.4 * lo, 0.4 * hi, DIM) if shifted else 0.0
        g = lambda x, f=f, o=o: f(x - o)
        res = [ssa(g, lo, hi, DIM, N, ITERS, seed=s) for s in range(RUNS)]
        final = np.array([r[1] for r in res])
        finals[(name, shifted)] = final
        curves[(name, shifted)] = (np.median([r[2] for r in res], 0), np.median([r[3] for r in res], 0))
        rows.append([name, "shifted" if shifted else "original", final.mean(), final.std(ddof=1),
                     np.median(final), final.min(), final.max()])
        print(rows[-1][:2], " ".join(f"{v:.3e}" for v in rows[-1][2:]))

with open(OUT / "baseline_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["function", "variant", "mean", "std", "median", "best", "worst"])
    w.writerows(rows)

# original vs shifted: two-sided Mann-Whitney U (independent samples), Holm-corrected
raw = {n: mannwhitneyu(finals[(n, False)], finals[(n, True)]).pvalue for n in FUNCTIONS}
holm, prev = {}, 0.0
for i, n in enumerate(sorted(raw, key=raw.get)):
    prev = max(prev, min(1.0, (len(raw) - i) * raw[n]))
    holm[n] = prev
with open(OUT / "shift_test.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["function", "p_raw", "p_holm"])
    w.writerows([n, raw[n], holm[n]] for n in FUNCTIONS)
    print({n: (f"{raw[n]:.2g}", f"{holm[n]:.2g}") for n in FUNCTIONS})

styles = ["-", "--"]
for idx, label, fname in [(0, "Best fitness (median of 30 runs)", "convergence.png"),
                          (1, "Normalised diversity (median)", "diversity.png")]:
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for ax, name in zip(axes.flat, FUNCTIONS):
        for shifted, ls, color in zip((False, True), styles, ("#000000", "#808080")):
            ax.plot(np.arange(1, ITERS + 1), curves[(name, shifted)][idx], ls, color=color, lw=2,
                    label="shifted" if shifted else "original")
        ax.set_yscale("log"); ax.set_title(name); ax.set_xlabel("Iteration"); ax.grid(alpha=0.25)
        ax.set_ylabel("Best fitness" if idx == 0 else "Diversity")
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=13)
    fig.suptitle(f"SSA, D={DIM}, N={N}: {label}")
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=300)
(OUT / "environment.txt").write_text(
    f"python {platform.python_version()}\nnumpy {np.__version__}\nscipy {scipy.__version__}\n"
    f"matplotlib {matplotlib.__version__}\n"
    f"dim={DIM} n={N} iters={ITERS} runs={RUNS} seeds=0..{RUNS-1}\n")
