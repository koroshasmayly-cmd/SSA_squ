"""Step 4: comparison, hypothesis tests, ablation, sensitivity, runtime and figures.

Needs results/tables/*.npz (python src/problems.py). Run:
    OMP_NUM_THREADS=1 python experiments/run_comparison.py"""
import csv, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, levene, rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bmossa_tv import nondominated_ranks
from mo_algorithms import BASELINE, METHODS, run
from problems import NAMES, TABLE_DIR

OUT = ROOT / "results" / "comparison"
OUT.mkdir(parents=True, exist_ok=True)
REF, RUNS, N, BUDGET, D = (1.1, 1.1), 30, 20, 300, 14
PROPOSED = "BMOSSA-TV"


def save(name, header, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def hypervolume(F):
    """Exact 2-D hypervolume (minimisation) with respect to REF."""
    hv, best = 0.0, REF[1]
    for a, b in F[np.lexsort((F[:, 1], F[:, 0]))]:
        if b < best and a < REF[0]:
            hv += (REF[0] - a) * (best - b)
            best = b
    return hv


def true_front(T):
    """Non-dominated objective vectors of the whole table (sort and sweep)."""
    U = np.unique(T, axis=0)                      # sorted by f1, then f2
    keep, best = [], np.inf
    for row in U:
        if row[1] < best:
            keep.append(row)
            best = row[1]
    return np.array(keep)


def hv_curve(T, history):
    """Hypervolume of everything evaluated so far, after each distinct evaluation."""
    front = np.empty((0, 2))
    hv, out = 0.0, np.empty(len(history))
    for k, i in enumerate(history):
        p = T[i]
        if not np.any((front <= p).all(1)):
            front = np.vstack([front[~(p <= front).all(1)], p])
            hv = hypervolume(front)
        out[k] = hv
    return out


def holm(pvalues):
    p = np.asarray(pvalues, float)
    adj, prev = np.empty(len(p)), 0.0
    for k, i in enumerate(np.argsort(p)):
        prev = max(prev, min(1.0, (len(p) - k) * p[i]))
        adj[i] = prev
    return adj


def signed_rank(a, b):
    return 1.0 if np.all(a == b) else wilcoxon(a, b).pvalue


def experiment(method, tables, truth, n=N, params=None):
    """30 runs of one configuration on every problem."""
    out = {}
    for name in NAMES:
        T, hv_true = tables[name], truth[name]
        rec = dict(final=[], t95=[], t99=[], curve=[], used=[], seconds=[], trace=[], found=[])
        for seed in range(RUNS):
            start = time.perf_counter()
            AF, hist, trace = run(method, T, seed, D, n, BUDGET, params=params)
            rec["seconds"].append(time.perf_counter() - start)
            c = hv_curve(T, hist) / hv_true
            c = np.pad(c, (0, BUDGET - len(c)), mode="edge")
            rec["curve"].append(c)
            rec["final"].append(hypervolume(AF) / hv_true)
            for key, level in (("t95", 0.95), ("t99", 0.99)):
                hit = np.nonzero(c >= level)[0]
                rec[key].append(hit[0] + 1 if hit.size else BUDGET)
            rec["used"].append(len(hist))
            rec["trace"].append(trace)
        out[name] = {k: (v if k == "trace" else np.array(v)) for k, v in rec.items()}
    return out


def main():
    tables = {n: np.load(TABLE_DIR / f"{n}.npz")["F"] for n in NAMES}
    cost = {n: float(np.load(TABLE_DIR / f"{n}.npz")["seconds_per_config"]) for n in NAMES}
    fronts = {n: true_front(t) for n, t in tables.items()}
    truth = {n: hypervolume(f) for n, f in fronts.items()}
    save("problems.csv",
         ["problem", "min_error", "max_error", "min_size", "max_size", "distinct_objectives",
          "front_points", "true_hv", "seconds_per_config"],
         [[n, t[:, 0].min(), t[:, 0].max(), t[:, 1].min(), t[:, 1].max(), len(np.unique(t, axis=0)),
           len(fronts[n]), truth[n], cost[n]] for n, t in tables.items()])

    methods = list(METHODS)
    res = {m: experiment(m, tables, truth) for m in methods}
    print("comparison done", flush=True)

    save("runs.csv", ["method", "problem", "seed", "final_hv_ratio", "evals_to_95", "evals_to_99",
                      "unique_evals", "algorithm_seconds"],
         [[m, p, s, r["final"][s], r["t95"][s], r["t99"][s], r["used"][s], r["seconds"][s]]
          for m in methods for p in NAMES for r in [res[m][p]] for s in range(RUNS)])
    save("summary.csv", ["method", "problem", "mean", "std", "median", "iqr", "mean_t95", "median_t95",
                         "median_t99", "mean_unique", "algorithm_seconds", "estimated_total_seconds"],
         [[m, p, r["final"].mean(), r["final"].std(ddof=1), np.median(r["final"]),
           np.subtract(*np.percentile(r["final"], [75, 25])), r["t95"].mean(), np.median(r["t95"]),
           np.median(r["t99"]), r["used"].mean(), r["seconds"].mean(),
           r["seconds"].mean() + cost[p] * r["used"].mean()]
          for m in methods for p in NAMES for r in [res[m][p]]])

    # Friedman test on the per-problem mean hypervolume ratio (rank 1 = largest)
    means = np.array([[res[m][p]["final"].mean() for m in methods] for p in NAMES])
    ranks = np.array([rankdata(-np.round(row, 12)) for row in means])
    stat, p = friedmanchisquare(*means.T)
    save("friedman.csv", ["method", "mean_rank"], sorted(zip(methods, ranks.mean(0)), key=lambda r: r[1]))
    save("friedman_test.csv", ["chi2", "p"], [[stat, p]])

    # BMOSSA-TV against every other method: paired Wilcoxon, Holm within each problem
    rows = []
    others = [m for m in methods if m != PROPOSED]
    for name in NAMES:
        a = res[PROPOSED][name]["final"]
        raw = [signed_rank(a, res[m][name]["final"]) for m in others]
        for m, pr, pa in zip(others, raw, holm(raw)):
            diff = a - res[m][name]["final"]
            rk = rankdata(np.abs(diff[diff != 0]))
            sgn = np.sum(rk * np.sign(diff[diff != 0]))
            mark = "=" if pa >= 0.05 else ("+" if sgn > 0 else "-")
            rows.append([name, m, a.mean() - res[m][name]["final"].mean(), pr, pa, mark])
    save("wilcoxon.csv", ["problem", "other", "mean_difference", "p_raw", "p_holm", "mark"], rows)

    # Pre-stated hypotheses
    base = "BMOSSA-0"
    h1_raw = [signed_rank(res[PROPOSED][n]["t95"], res[base][n]["t95"]) for n in NAMES]
    h1 = []
    for n, pr, pa in zip(NAMES, h1_raw, holm(h1_raw)):
        a, b = np.median(res[PROPOSED][n]["t95"]), np.median(res[base][n]["t95"])
        h1.append([n, a, b, pr, pa, int(pa < 0.05 and a < b)])
    save("h1.csv", ["problem", "median_t95_tv", "median_t95_base", "p_raw", "p_holm", "supported"], h1)
    h1b_raw = [signed_rank(res[PROPOSED][n]["t99"], res[base][n]["t99"]) for n in NAMES]
    save("h1_t99_added_afterwards.csv",
         ["problem", "median_t99_tv", "median_t99_base", "p_raw", "p_holm", "tv_faster_and_significant"],
         [[n, np.median(res[PROPOSED][n]["t99"]), np.median(res[base][n]["t99"]), pr, pa,
           int(pa < 0.05 and np.median(res[PROPOSED][n]["t99"]) < np.median(res[base][n]["t99"]))]
          for n, pr, pa in zip(NAMES, h1b_raw, holm(h1b_raw))])
    pairs = [(n, m) for n in NAMES for m in (base, "NSGA-II")]
    h2_raw = [signed_rank(res[PROPOSED][n]["final"], res[m][n]["final"]) for n, m in pairs]
    h2 = []
    for (n, m), pr, pa in zip(pairs, h2_raw, holm(h2_raw)):
        diff = res[PROPOSED][n]["final"] - res[m][n]["final"]
        nz = diff[diff != 0]
        sgn = np.sum(rankdata(np.abs(nz)) * np.sign(nz))
        h2.append([n, m, res[PROPOSED][n]["final"].mean(), res[m][n]["final"].mean(), pr, pa,
                   int(pa < 0.05 and sgn > 0)])
    save("h2.csv", ["problem", "other", "mean_tv", "mean_other", "p_raw", "p_holm", "supported"], h2)
    h3 = []
    for n in NAMES:
        a, b = res[PROPOSED][n]["final"], res[base][n]["final"]
        pv = levene(a, b, center="median").pvalue
        sa, sb = a.std(ddof=1), b.std(ddof=1)
        h3.append([n, sa, sb, pv, int(pv < 0.05 and sa < sb)])
    save("h3.csv", ["problem", "std_tv", "std_base", "p_brown_forsythe", "supported"], h3)

    # Ablation
    variants = {"A0": BASELINE, "A1": dict(tau_max=4.0, tau_min=0.5, mu=0.0),
                "A2": dict(tau_max=1.0, tau_min=1.0, mu=None), "A3": {}}
    abl = {v: experiment("BMOSSA-TV", tables, truth, params=prm) for v, prm in variants.items()}
    amean = np.array([[abl[v][p]["final"].mean() for v in variants] for p in NAMES])
    arank = np.array([rankdata(-np.round(r, 12)) for r in amean]).mean(0)
    rows = []
    for j, v in enumerate(variants):
        for p in NAMES:
            r = abl[v][p]
            grid = np.arange(N, BUDGET + 1, 5)          # diversity averaged over equal budget halves
            div = np.mean([np.interp(grid, t[:, 0], t[:, 1]) for t in r["trace"]], axis=0)
            rows.append([v, p, r["final"].mean(), r["final"].std(ddof=1), np.median(r["t95"]),
                         np.median(r["t99"]), div[grid <= BUDGET // 2].mean(),
                         div[grid > BUDGET // 2].mean(), arank[j]])
    save("ablation.csv", ["variant", "problem", "mean", "std", "median_t95", "median_t99",
                          "early_diversity", "late_diversity", "mean_rank"], rows)
    rows = []
    for p in NAMES:
        raw = [signed_rank(abl["A3"][p]["final"], abl[v][p]["final"]) for v in ("A0", "A1", "A2")]
        for v, pr, pa in zip(("A0", "A1", "A2"), raw, holm(raw)):
            rows.append([p, v, abl["A3"][p]["final"].mean() - abl[v][p]["final"].mean(), pr, pa])
    save("ablation_wilcoxon.csv", ["problem", "variant", "a3_minus_variant", "p_raw", "p_holm"], rows)
    # added after seeing the ablation: mutation floor alone (A2) against the baseline (A0)
    raw = [signed_rank(abl["A2"][p]["final"], abl["A0"][p]["final"]) for p in NAMES]
    save("ablation_a2_a0_added_afterwards.csv", ["problem", "a2_minus_a0", "p_raw", "p_holm"],
         [[p, abl["A2"][p]["final"].mean() - abl["A0"][p]["final"].mean(), pr, pa]
          for p, pr, pa in zip(NAMES, raw, holm(raw))])
    print("ablation done", flush=True)

    # One-at-a-time sensitivity (defaults: tau_max 4, tau_min 0.5, mu 1/d, N 20)
    sweep = [("tau_max", v, N, dict(tau_max=v)) for v in (2.0, 4.0, 8.0)]
    sweep += [("tau_min", v, N, dict(tau_min=v)) for v in (0.25, 0.5, 1.0)]
    sweep += [("mu_times_d", v, N, dict(mu=v / D)) for v in (0, 1, 2, 4)]
    sweep += [("N", v, v, {}) for v in (10, 20, 40)]
    rows = []
    for par, value, n, prm in sweep:
        r = experiment("BMOSSA-TV", tables, truth, n=n, params=prm)
        per = [r[p]["final"].mean() for p in NAMES]
        rows.append([par, value, np.mean(per), np.mean([np.median(r[p]["t99"]) for p in NAMES]), *per])
    save("sensitivity.csv", ["parameter", "value", "mean_hv_ratio", "mean_median_t99", *NAMES], rows)
    print("sensitivity done", flush=True)

    figures(res)


def figures(res):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6,
                         "lines.linewidth": 1.1})
    styles = {"BMOSSA-TV": dict(ls="-", lw=1.8, marker="o"), "BMOSSA-0": dict(ls="--", marker="s"),
              "NSGA-II": dict(ls="-.", marker="^"), "MOBPSO": dict(ls=":", lw=1.6, marker="D"),
              "RS": dict(ls="-", color="#808080", marker="x")}
    x = np.arange(1, BUDGET + 1)
    fig, axes = plt.subplots(3, 2, figsize=(6.4, 7.0), sharex=True)
    for ax, name in zip(axes.T.ravel(), NAMES):
        for k, (m, st) in enumerate(styles.items()):
            gap = np.maximum(1 - res[m][name]["curve"].mean(0), 1e-6)
            kw = dict(color="#000000", markersize=3.2, markerfacecolor="white", markevery=(20 + 9 * k, 55))
            kw.update(st)
            ax.plot(x[19:], gap[19:], label=m, **kw)
        ax.set_yscale("log")
        ax.set_title(name)
        ax.grid(True, which="major", color="#cccccc", lw=0.4)
    for ax in axes[-1]:
        ax.set_xlabel("distinct evaluations")
    for ax in axes[:, 0]:
        ax.set_ylabel("1 − HV / HV$_{true}$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(OUT / "convergence_comparison.png", dpi=400)
    plt.close(fig)

    grid = np.arange(N, BUDGET + 1, 5)
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 3.8), sharex=True, sharey=True)
    for ax, name in zip(axes.ravel(), NAMES):
        for m in ("BMOSSA-TV", "BMOSSA-0"):
            div = np.mean([np.interp(grid, t[:, 0], t[:, 1]) for t in res[m][name]["trace"]], axis=0)
            ax.plot(grid, div, color="#000000", ls="-" if m == PROPOSED else "--", label=m)
        ax.set_title(name)
        ax.grid(True, color="#cccccc", lw=0.4)
    for ax in axes[-1]:
        ax.set_xlabel("distinct evaluations")
    for ax in axes[:, 0]:
        ax.set_ylabel("Hamming diversity")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "diversity_comparison.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    main()
