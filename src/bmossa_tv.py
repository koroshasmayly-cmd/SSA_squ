"""BMOSSA-TV: Binary Multi-Objective Squirrel Search Algorithm with a Time-Varying
transfer function (proposed method, step 3). All objectives are minimised."""
import numpy as np


def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def nondominated_ranks(F):
    dom = (F[:, None] <= F[None]).all(2) & (F[:, None] < F[None]).any(2)   # dom[i, j]: i dominates j
    ranks = np.full(len(F), -1)
    count = dom.sum(0)
    r = 0
    while (ranks < 0).any():
        front = np.where((ranks < 0) & (count == 0))[0]
        ranks[front] = r
        count = count - dom[front].sum(0)
        r += 1
    return ranks


def crowding(F):
    n, m = F.shape
    cd = np.zeros(n)
    for k in range(m):
        o = np.argsort(F[:, k], kind="stable")
        span = F[o[-1], k] - F[o[0], k]
        cd[o[[0, -1]]] = np.inf
        if n > 2 and span > 0:
            cd[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / span
    return cd


def update_archive(X, F, size):
    """Keep unique non-dominated solutions; truncate the most crowded ones."""
    _, u = np.unique(X, axis=0, return_index=True)
    X, F = X[u], F[u]
    keep = nondominated_ranks(F) == 0
    X, F = X[keep], F[keep]
    while len(X) > size:
        drop = np.argmin(crowding(F))
        X, F = np.delete(X, drop, 0), np.delete(F, drop, 0)
    return X, F


def sort_population(F):
    ranks = nondominated_ranks(F)
    cd = np.zeros(len(F))
    for r in range(ranks.max() + 1):
        idx = np.where(ranks == r)[0]
        cd[idx] = crowding(F[idx])
    return np.lexsort((-cd, ranks))


def bmossa_tv(objective, d, n=30, iters=50, seed=0, n_acorn=3, pdp=0.1, gc=1.9, sf=18.0,
              hg=8.0, cd_drag=0.6, tau_max=4.0, tau_min=0.5, mu=None, archive_size=None):
    """objective: 1-D 0/1 array of length d -> sequence of objective values.
    Returns archive solutions, archive objectives, number of calls to `objective`."""
    rng = np.random.default_rng(seed)
    mu = 1.0 / d if mu is None else mu
    archive_size = n if archive_size is None else archive_size
    cache = {}

    def evaluate(X):
        out = []
        for row in X:
            key = row.tobytes()
            if key not in cache:
                cache[key] = np.asarray(objective(row), float)
            out.append(cache[key])
        return np.array(out)

    X = rng.integers(0, 2, (n, d), dtype=np.int8)
    F = evaluate(X)
    AX, AF = update_archive(X, F, archive_size)
    for t in range(1, iters + 1):
        order = sort_population(F)
        X = X[order]
        tau = tau_max - (tau_max - tau_min) * t / iters
        acd = crowding(AF)
        new = X.copy()
        for i in range(n):
            if rng.random() < pdp:                       # predator: random relocation
                new[i] = rng.integers(0, 2, d)
                continue
            a, b = rng.integers(0, len(AX), 2)           # leader: crowding tournament
            target = AX[a] if acd[a] >= acd[b] else AX[b]
            if i >= n_acorn and rng.random() < 0.5:      # normal squirrel -> acorn squirrel
                target = X[rng.integers(0, n_acorn)]
            cl = rng.uniform(0.675, 1.5)
            dg = hg / ((cd_drag / cl) * sf)
            delta = dg * gc * (target.astype(float) - X[i])
            p = mu + (1 - mu) * np.abs(np.tanh(delta / tau))
            flip = rng.random(d) < p
            new[i] = np.where(flip, 1 - X[i], X[i])
        if np.all(new[:n_acorn] == new[0]):              # season: acorn squirrels collapsed
            new[n_acorn:] = rng.integers(0, 2, (n - n_acorn, d))
        X = new
        F = evaluate(X)
        AX, AF = update_archive(np.vstack([AX, X]), np.vstack([AF, F]), archive_size)
    return AX, AF, len(cache)


def decode_gray(bits, lo, hi, log2=True):
    """Gray-coded bit string -> value in [lo, hi] (exponents of 2 when log2=True)."""
    b = np.bitwise_xor.accumulate(bits.astype(np.int64))
    z = int("".join(map(str, b)), 2)
    v = lo + z / (2 ** len(bits) - 1) * (hi - lo)
    return 2.0 ** v if log2 else v
