"""Multi-objective binary optimisers sharing one evaluation framework (step 4).

Every method starts from the same population for a given seed, may request at most
`budget` distinct configurations, and keeps a crowding-truncated Pareto archive.
Time-varying parameters are driven by progress = used evaluations / budget."""
import math
import numpy as np
from bmossa_tv import crowding, nondominated_ranks, sort_population, update_archive


class Evaluator:
    """Table look-up that counts distinct configurations and stops at the budget."""

    def __init__(self, table, d, budget):
        self.table, self.budget = table, budget
        self.weights = 1 << np.arange(d - 1, -1, -1)
        self.history, self.seen = [], set()

    def __call__(self, X):
        """Objectives of the longest prefix of X that fits in the budget."""
        out = []
        for i in (X @ self.weights).tolist():
            if i not in self.seen:
                if len(self.history) >= self.budget:
                    break
                self.seen.add(i)
                self.history.append(i)
            out.append(self.table[i])
        return np.array(out).reshape(-1, self.table.shape[1])

    @property
    def progress(self):
        return len(self.history) / self.budget

    @property
    def exhausted(self):
        return len(self.history) >= self.budget


def dominates(a, b):
    return bool((a <= b).all() and (a < b).any())


def hamming_diversity(X):
    """Mean pairwise Hamming distance divided by the number of bits."""
    n, d = X.shape
    ones = X.sum(0)
    return float((ones * (n - ones)).sum() / (d * n * (n - 1) / 2))


class Base:
    def __init__(self, rng, n, d, **params):
        self.rng, self.n, self.d, self.params = rng, n, d, params

    def start(self, X, F):
        pass

    def leader(self, AX, AF, acd):
        a, b = self.rng.integers(0, len(AX), 2)
        return AX[a] if acd[a] >= acd[b] else AX[b]

    def binarise(self, x, new):
        """V-shaped adapter for continuous moves: flip bit j with probability |tanh(new_j - x_j)|."""
        flip = self.rng.random(self.d) < np.abs(np.tanh(new - x))
        return np.where(flip, 1 - x, x)

    def step(self, X, F, AX, AF, ev):
        """Return (new population, objectives, evaluated candidates for the archive)."""
        new = self.move(X, F, AX, AF, ev.progress)
        Fn = ev(new)
        return new, Fn, (new[:len(Fn)], Fn)


class RandomSearch(Base):
    def move(self, X, F, AX, AF, p):
        return self.rng.integers(0, 2, X.shape, dtype=np.int8)


class NSGA2(Base):
    def step(self, X, F, AX, AF, ev):
        rng, n, d = self.rng, self.n, self.d
        rank = nondominated_ranks(F)
        cd = np.zeros(n)
        for r in range(rank.max() + 1):
            idx = np.where(rank == r)[0]
            cd[idx] = crowding(F[idx])

        def pick():
            a, b = rng.integers(0, n, 2)
            return X[a] if (rank[a], -cd[a]) <= (rank[b], -cd[b]) else X[b]

        kids = []
        while len(kids) < n:
            a, b = pick().copy(), pick().copy()
            if rng.random() < 0.9:                                   # uniform crossover
                swap = rng.random(d) < 0.5
                a[swap], b[swap] = b[swap], a[swap].copy()
            for c in (a, b):
                kids.append(np.where(rng.random(d) < 1 / d, 1 - c, c))
        kids = np.array(kids[:n], dtype=np.int8)
        Fk = ev(kids)
        kids = kids[:len(Fk)]
        U, FU = np.vstack([X, kids]), np.vstack([F, Fk])
        keep = sort_population(FU)[:n]
        return U[keep], FU[keep], (kids, Fk)


class MOBPSO(Base):
    def start(self, X, F):
        self.v = np.zeros(X.shape)
        self.pb, self.pf = X.copy(), F.copy()

    def move(self, X, F, AX, AF, p):
        rng = self.rng
        for i in range(len(F)):                                      # personal bests
            if dominates(F[i], self.pf[i]) or (not dominates(self.pf[i], F[i]) and rng.random() < 0.5):
                self.pb[i], self.pf[i] = X[i], F[i]
        w, acd = 0.9 - 0.5 * p, crowding(AF)
        new = X.copy()
        for i in range(self.n):
            g = self.leader(AX, AF, acd)
            self.v[i] = np.clip(w * self.v[i] + 2 * rng.random(self.d) * (self.pb[i] - X[i])
                                + 2 * rng.random(self.d) * (g - X[i]), -4, 4)
            flip = rng.random(self.d) < np.abs(np.tanh(self.v[i]))
            new[i] = np.where(flip, 1 - X[i], X[i])
        return new


class MOBGWO(Base):
    def move(self, X, F, AX, AF, p):
        rng, a, acd = self.rng, 2 * (1 - p), crowding(AF)
        new = X.copy()
        for i in range(self.n):
            pool, chosen = list(range(len(AX))), []                  # three leaders, sparse ones favoured
            while pool and len(chosen) < 3:
                u, v = (pool[j] for j in rng.integers(0, len(pool), 2))
                k = u if acd[u] >= acd[v] else v
                chosen.append(k)
                pool.remove(k)
            chosen = [chosen[j % len(chosen)] for j in range(3)]
            moves = []
            for k in chosen:
                A = 2 * a * rng.random(self.d) - a
                C = 2 * rng.random(self.d)
                moves.append(AX[k] - A * np.abs(C * AX[k] - X[i]))
            new[i] = self.binarise(X[i], np.mean(moves, axis=0))
        return new


class MOBWOA(Base):
    def move(self, X, F, AX, AF, p):
        rng, a, acd = self.rng, 2 * (1 - p), crowding(AF)
        new = X.copy()
        for i in range(self.n):
            L = self.leader(AX, AF, acd)
            A, C = 2 * a * rng.random() - a, 2 * rng.random()
            if rng.random() < 0.5:
                ref = L if abs(A) < 1 else X[rng.integers(0, self.n)]
                cand = ref - A * np.abs(C * ref - X[i])
            else:
                l = rng.uniform(-1, 1)
                cand = np.abs(L - X[i]) * math.exp(l) * math.cos(2 * math.pi * l) + L
            new[i] = self.binarise(X[i], cand)
        return new


class MOBHHO(Base):
    beta = 1.5
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
             / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)

    def levy(self):
        u = self.rng.standard_normal(self.d) * self.sigma
        v = self.rng.standard_normal(self.d)
        return 0.01 * u / np.abs(v) ** (1 / self.beta)

    def step(self, X, F, AX, AF, ev):
        rng, d = self.rng, self.d
        acd, mean = crowding(AF), X.mean(0)
        X, F = X.copy(), F.copy()
        seen_X, seen_F = [], []

        def try_(x):
            f = ev(x[None])
            if len(f):
                seen_X.append(x)
                seen_F.append(f[0])
                return f[0]
            return None

        for i in range(self.n):
            if ev.exhausted:
                break
            L = self.leader(AX, AF, acd)
            E = 2 * rng.uniform(-1, 1) * (1 - ev.progress)
            x = X[i].copy()
            if abs(E) >= 1:                                          # exploration
                if rng.random() >= 0.5:
                    r = X[rng.integers(0, self.n)]
                    cand = r - rng.random() * np.abs(r - 2 * rng.random() * x)
                else:
                    cand = (L - mean) - rng.random() * rng.random(d)
            else:
                r, J = rng.random(), 2 * (1 - rng.random())
                if r >= 0.5:
                    cand = ((L - x) - E * np.abs(J * L - x)) if abs(E) >= 0.5 else (L - E * np.abs(L - x))
                else:                                                # progressive rapid dives
                    base = x if abs(E) >= 0.5 else mean
                    Y = L - E * np.abs(J * L - base)
                    for dive in (Y, Y + rng.random(d) * self.levy()):
                        z = self.binarise(x, dive)
                        f = try_(z)
                        if f is not None and dominates(f, F[i]):
                            X[i], F[i] = z, f
                            break
                    continue
            z = self.binarise(x, cand)
            f = try_(z)
            if f is not None:
                X[i], F[i] = z, f
        return X, F, (np.array(seen_X, np.int8).reshape(-1, d), np.array(seen_F).reshape(-1, F.shape[1]))


class MOBRIME(Base):
    """RIME with greedy (dominance) selection; fitness for the hard-rime rule is the rank position."""

    def step(self, X, F, AX, AF, ev):
        rng, d, p, w = self.rng, self.d, ev.progress, 5
        acd = crowding(AF)
        position = np.empty(self.n)
        position[sort_population(F)] = np.arange(1, self.n + 1)
        score = position / np.linalg.norm(position)                  # worse agents get larger values
        theta = math.pi * p / 10
        beta = 1 - math.floor(w * p + 0.5) / w
        E = math.sqrt(p)
        new = X.copy()
        for i in range(self.n):
            L = self.leader(AX, AF, acd)
            cand = X[i].astype(float)
            soft = rng.random(d) < E
            cand[soft] = L[soft] + rng.uniform(-1, 1) * math.cos(theta) * beta * rng.random(soft.sum())
            hard = rng.random(d) < score[i]
            cand[hard] = L[hard]
            new[i] = self.binarise(X[i], cand)
        Fn = ev(new)
        X, F = X.copy(), F.copy()
        for i in range(len(Fn)):
            if dominates(Fn[i], F[i]):
                X[i], F[i] = new[i], Fn[i]
        return X, F, (new[:len(Fn)], Fn)


class BMOSSA(Base):
    """BMOSSA-TV (tau_max -> tau_min, mutation floor mu). tau_max = tau_min = 1, mu = 0 gives BMOSSA-0."""

    def step(self, X, F, AX, AF, ev):
        rng, n, d = self.rng, self.n, self.d
        tau_max = self.params.get("tau_max", 4.0)
        tau_min = self.params.get("tau_min", 0.5)
        mu = self.params.get("mu")
        mu = 1 / d if mu is None else mu
        n_acorn, pdp, gc, sf, hg, cd_drag = 3, 0.1, 1.9, 18.0, 8.0, 0.6
        order = sort_population(F)
        X = X[order]
        tau = tau_max - (tau_max - tau_min) * ev.progress
        acd = crowding(AF)
        new = X.copy()
        for i in range(n):
            if rng.random() < pdp:                                   # predator: random relocation
                new[i] = rng.integers(0, 2, d)
                continue
            target = self.leader(AX, AF, acd)
            if i >= n_acorn and rng.random() < 0.5:
                target = X[rng.integers(0, n_acorn)]
            dg = hg / ((cd_drag / rng.uniform(0.675, 1.5)) * sf)
            delta = dg * gc * (target.astype(float) - X[i])
            flip = rng.random(d) < mu + (1 - mu) * np.abs(np.tanh(delta / tau))
            new[i] = np.where(flip, 1 - X[i], X[i])
        if np.all(new[:n_acorn] == new[0]):                          # seasonal condition
            new[n_acorn:] = rng.integers(0, 2, (n - n_acorn, d))
        Fn = ev(new)
        return new, Fn, (new[:len(Fn)], Fn)


BASELINE = dict(tau_max=1.0, tau_min=1.0, mu=0.0)
METHODS = {
    "BMOSSA-TV": (BMOSSA, {}),
    "BMOSSA-0": (BMOSSA, BASELINE),
    "NSGA-II": (NSGA2, {}),
    "MOBPSO": (MOBPSO, {}),
    "MOBGWO": (MOBGWO, {}),
    "MOBWOA": (MOBWOA, {}),
    "MOBHHO": (MOBHHO, {}),
    "MOBRIME": (MOBRIME, {}),
    "RS": (RandomSearch, {}),
}


def run(method, table, seed, d=14, n=20, budget=300, max_gen=2000, params=None):
    """One run. Returns the final archive objectives, the ordered list of evaluated
    table rows and a (used evaluations, population diversity) trace."""
    cls, defaults = METHODS[method]
    init = np.random.default_rng(10_000 + seed).integers(0, 2, (n, d), dtype=np.int8)
    algo = cls(np.random.default_rng(seed), n, d, **(defaults if params is None else params))
    ev = Evaluator(table, d, budget)
    X, F = init, ev(init)
    AX, AF = update_archive(X, F, 20)
    algo.start(X, F)
    trace = [(len(ev.history), hamming_diversity(X))]
    for _ in range(max_gen):
        if ev.exhausted:
            break
        newX, newF, (CX, CF) = algo.step(X, F, AX, AF, ev)
        if len(CF):
            AX, AF = update_archive(np.vstack([AX, CX]), np.vstack([AF, CF]), 20)
        if len(newF) < n:                                            # budget ran out inside a generation
            break
        X, F = newX, newF
        trace.append((len(ev.history), hamming_diversity(X)))
    return AF, np.array(ev.history), np.array(trace)
