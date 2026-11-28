"""Squirrel Search Algorithm (Jain, Singh & Rani, 2019) for minimisation.

Equations follow the description reproduced by Zheng & Luo (2019),
doi:10.1155/2019/6291968. Choices the sources leave open are marked CHOICE.
"""
from math import gamma, pi, sin
import numpy as np


def levy(rng, size, beta=1.5):
    sigma = (gamma(1 + beta) * sin(pi * beta / 2)
             / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    ra = rng.standard_normal(size) * sigma
    rb = rng.standard_normal(size)
    return 0.01 * ra / np.abs(rb) ** (1 / beta)


def ssa(f, lb, ub, dim, n=50, iters=500, seed=0, n_acorn=3, pdp=0.1, gc=1.9,
        sf=18.0, hg=8.0, cd=0.6, stats=None):
    """f maps an (m, dim) array to m fitness values.
    Returns best position, best value, history of best values, history of diversity."""
    rng = np.random.default_rng(seed)
    x = lb + rng.random((n, dim)) * (ub - lb)
    fit = f(x)
    hist = np.empty(iters)
    div = np.empty(iters)
    for t in range(1, iters + 1):
        order = np.argsort(fit, kind="stable")
        x, fit = x[order], fit[order]          # 0: hickory, 1..n_acorn: acorn, rest: normal
        acorn = np.arange(1, n_acorn + 1)
        normal = np.arange(n_acorn + 1, n)
        # CHOICE: each normal-tree squirrel heads to acorn or hickory with equal probability
        to_acorn = rng.random(normal.size) < 0.5

        target = np.zeros((n, dim))
        target[acorn] = x[0]
        target[normal[to_acorn]] = x[rng.choice(acorn, to_acorn.sum())]
        target[normal[~to_acorn]] = x[0]

        # gliding distance: tan(phi) = D/L = C_D/C_L, d_g = h_g / (tan(phi) * sf)
        cl = rng.uniform(0.675, 1.5, (n, 1))
        dg = hg / ((cd / cl) * sf)
        new = x + dg * gc * (target - x)
        predator = rng.random(n) < pdp
        new[predator] = lb + rng.random((predator.sum(), dim)) * (ub - lb)
        new[0] = x[0]                            # the hickory-tree squirrel stays

        # seasonal monitoring condition
        sc = np.linalg.norm(new[acorn] - new[0], axis=1)
        smin = 10e-6 / 365 ** (t / (iters / 2.5))
        if stats is not None:
            stats["season"] = stats.get("season", 0) + int(np.any(sc < smin))
        if np.any(sc < smin):                    # CHOICE: any acorn squirrel triggers it
            new[normal] = lb + levy(rng, (normal.size, dim)) * (ub - lb)

        x = np.clip(new, lb, ub)
        fit = f(x)
        best = np.argmin(fit)
        hist[t - 1] = fit[best]
        # normalised mean distance to the population centroid
        div[t - 1] = np.mean(np.linalg.norm((x - x.mean(0)) / (ub - lb), axis=1)) / np.sqrt(dim)
    best = np.argmin(fit)
    return x[best], fit[best], hist, div
