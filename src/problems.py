"""Six hyperparameter-tuning problems with a 14-bit search space each.

Every configuration (2**14 = 16384) is evaluated once and stored in results/tables/,
so the true Pareto front is known and all algorithms query the same values.
f1 = pooled 3-fold cross-validation error, f2 = normalised model size (both minimised)."""
import time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

D = 14
DATASETS = {"Breast": load_breast_cancer, "Wine": load_wine, "Digits": load_digits}
MODELS = ("SVM", "DT")
NAMES = [f"{m}-{d}" for m in MODELS for d in DATASETS]
TABLE_DIR = Path(__file__).resolve().parents[1] / "results" / "tables"


def gray_to_int(code, bits):
    """Integer whose reflected-Gray representation is `code`."""
    z = 0
    for k in range(bits):
        z ^= code >> k
    return z


def index_of(bits):
    """Row of the table for a 0/1 vector (first bit is the most significant)."""
    return int(bits @ (1 << np.arange(len(bits) - 1, -1, -1)))


def build(name):
    model, data = name.split("-")
    X, y = DATASETS[data](return_X_y=True)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(X, y))
    wrong, size, n_train = np.zeros(2 ** D), np.zeros(2 ** D), sum(len(tr) for tr, _ in folds)
    start = time.perf_counter()
    if model == "SVM":
        # bits 0-6: C in 2^[-5, 15]; bits 7-13: gamma in 2^[-15, 3] (both Gray coded)
        value = lambda code, lo, hi: 2.0 ** (lo + gray_to_int(code, 7) / 127 * (hi - lo))
        for tr, te in folds:
            sc = StandardScaler().fit(X[tr])
            a, b = sc.transform(X[tr]), sc.transform(X[te])
            sq = lambda p, q: np.maximum((p * p).sum(1)[:, None] + (q * q).sum(1)[None] - 2 * p @ q.T, 0)
            d_tr, d_te = sq(a, a), sq(b, a)
            for g in range(128):
                gamma = value(g, -15, 3)
                k_tr, k_te = np.exp(-gamma * d_tr), np.exp(-gamma * d_te)
                for c in range(128):
                    m = SVC(C=value(c, -5, 15), kernel="precomputed").fit(k_tr, y[tr])
                    i = (c << 7) | g
                    wrong[i] += np.sum(m.predict(k_te) != y[te])
                    size[i] += m.n_support_.sum()
    else:
        # bits 0-3: max_depth 1..16; bits 4-8: min_samples_leaf 1..32; bits 9-13: ccp_alpha 2^[-12, -3]
        for i in range(2 ** D):
            depth = gray_to_int(i >> 10, 4) + 1
            leaf = gray_to_int((i >> 5) & 31, 5) + 1
            alpha = 2.0 ** (-12 + gray_to_int(i & 31, 5) / 31 * 9)
            for tr, te in folds:
                m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, ccp_alpha=alpha,
                                           random_state=0).fit(X[tr], y[tr])
                wrong[i] += np.sum(m.predict(X[te]) != y[te])
                size[i] += m.tree_.node_count
    F = np.column_stack([wrong / len(y), size / n_train])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TABLE_DIR / f"{name}.npz", F=F,
                        seconds_per_config=(time.perf_counter() - start) / 2 ** D)
    return F


def load(name):
    return np.load(TABLE_DIR / f"{name}.npz")["F"]


if __name__ == "__main__":
    from multiprocessing import Pool
    todo = [n for n in NAMES if not (TABLE_DIR / f"{n}.npz").exists()]
    order = sorted(todo, key=lambda n: n != "SVM-Digits")       # longest first
    with Pool(2) as pool:
        for n, F in zip(order, pool.imap(build, order)):
            print(n, "done", F.min(0), flush=True)
