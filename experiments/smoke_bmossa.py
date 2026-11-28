"""Smoke test only (checks that BMOSSA-TV runs end to end). Not a performance study:
no baselines, one seed, small budget. Task: tune an RBF-SVM (C, gamma)."""
import sys
from pathlib import Path
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bmossa_tv import bmossa_tv, decode_gray

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(3, shuffle=True, random_state=0)
BITS = 7


def objective(s):
    C = decode_gray(s[:BITS], -5, 15)
    gamma = decode_gray(s[BITS:], -15, 3)
    res = cross_validate(make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma)), X, y, cv=cv,
                         return_estimator=True)
    wrong, n_sv, n_tr = 0, 0, 0
    for est, (tr, te) in zip(res["estimator"], cv.split(X, y)):
        wrong += np.sum(est.predict(X[te]) != y[te])          # pooled over folds
        n_sv += est[-1].n_support_.sum()
        n_tr += len(tr)
    err, sv = wrong / len(y), n_sv / n_tr
    return err, sv


AX, AF, calls = bmossa_tv(objective, 2 * BITS, n=20, iters=15, seed=0)
lines = [f"unique evaluations: {calls}", f"archive size: {len(AX)}", "C, gamma, cv_error, sv_fraction"]
for s, f in sorted(zip(AX, AF), key=lambda p: p[1][0]):
    lines.append(f"{decode_gray(s[:BITS], -5, 15):.5g}, {decode_gray(s[BITS:], -15, 3):.5g}, {f[0]:.4f}, {f[1]:.4f}")
(ROOT / "results" / "smoke_bmossa.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
