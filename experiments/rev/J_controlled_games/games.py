"""Item J: controlled synthetic games.

Game specs, the deterministic generator, coalition values and every closed form (Shapley, Banzhaf,
pair index, size-weighted dividend sums).  No shapcub import: the warning worker (current library)
and the main process (frozen library) both regenerate games from this module.

A game is v = v_low + lam * r, with
  v_low  constant 0.5 + main effects + |P| pairs + |P|//2 triples + |P|//2 quadruples (order <= 4),
  r      either a sparse sum of s size-k dividends (signs pm / plus / bal), or a threshold
         [|S & G| >= q] on a group G (closed form, dividends (-1)^(t-q) C(t-1, q-1) on T <= G),
and genuine null players Z (in no group).  lam makes ||phi(lam r)|| = rho ||phi(v_low)||; "pure"
sets v_low to its constant and ||phi(lam r)|| = 1.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from math import comb

import numpy as np

SEED_ROOT = 20261114
NS = (16, 17, 32, 33, 64, 65)
SWEEP_NO = {"J_order": 1, "J_sparsity": 2, "J_signs": 3, "J_amplitude": 4, "J_threshold": 5}
ORDER_LEVELS = (4, 5, 6, 7, 8, 10, 12, 15, 19, 24)
SPARSITY_LEVELS = (1, 2, 4, 8, 16, 32, 64)
RHO_LEVELS = (0.0, 1e-12, 1e-9, 1e-6, 1e-3, 0.03, 0.3, 3.0, "pure")
REPS = {"J_order": 20, "J_sparsity": 10, "J_signs": 10, "J_amplitude": 10, "J_threshold": 5}
SMOKE_REP0 = 900          # smoke and probe draws use reps >= 900 (never experiment draws)
STREAM = {"gen": 0, "flip": 1, "base": 2}
N_FLIPS = 16


def n_null(n: int) -> int:
    return 2 if n <= 17 else 4


def n_active(n: int) -> int:
    return n - n_null(n)


def rho_label(rho) -> str:
    return "pure" if rho == "pure" else f"rho{rho:g}"


# ------------------------------------------------------------------------------ cells
@dataclass(frozen=True)
class Cell:
    sweep: str
    cell_no: int          # index within the sweep (identifies the cell)
    gen_no: int           # generator id (J_amplitude: 0 for every rho, so a rep is one draw)
    label: str            # model column of the rows
    family: str           # "sparse" or "threshold"
    k: int = 0
    s: int = 0
    signs: str = "pm"
    rho: object = 0.3
    g: object = None      # int or "full"
    q: object = None      # int or "half"


def cells(n: int) -> list[Cell]:
    """Every cell of every sweep at n, in a fixed order."""
    P = n_active(n)
    out: list[Cell] = []
    for j, k in enumerate(ORDER_LEVELS):
        if k > P or (n == 16 and k > 12) or (n == 17 and k > 15):
            continue
        out.append(Cell("J_order", j, j, f"k{k}_s8_pm_rho0.3", "sparse", k=k, s=8, signs="pm", rho=0.3))
    j = 0
    for k in (6, 10):
        for s in SPARSITY_LEVELS:
            out.append(Cell("J_sparsity", j, j, f"k{k}_s{s}_pm_rho0.3", "sparse", k=k, s=s, signs="pm", rho=0.3))
            j += 1
    j = 0
    for k in (6, 10):
        for sg in ("plus", "bal"):
            out.append(Cell("J_signs", j, j, f"k{k}_s8_{sg}_rho0.3", "sparse", k=k, s=8, signs=sg, rho=0.3))
            j += 1
    for j, rho in enumerate(RHO_LEVELS):
        out.append(Cell("J_amplitude", j, 0, f"k8_s8_pm_{rho_label(rho)}", "sparse", k=8, s=8, signs="pm", rho=rho))
    j = 0
    for g in (8, 12, "full"):
        for q in (2, 3, "half"):
            for rho in (0.3, "pure"):
                gl = "full" if g == "full" else g
                out.append(Cell("J_threshold", j, j, f"thr_g{gl}_q{q if q != 'half' else 'half'}_{rho_label(rho)}",
                                "threshold", g=g, q=q, rho=rho))
                j += 1
    return out


def cell_by_label(n: int, sweep: str, label: str) -> Cell:
    for c in cells(n):
        if c.sweep == sweep and c.label == label:
            return c
    raise KeyError((n, sweep, label))


def game_id(sweep: str, n: int, label: str, rep: int) -> str:
    return f"{sweep}|n{n}|{label}|r{rep}"


def seed_seq(sweep: str, n: int, gen_no: int, rep: int, stream: str) -> np.random.SeedSequence:
    base = [SEED_ROOT, SWEEP_NO[sweep], n, gen_no, rep]
    if stream != "gen":
        base.append(STREAM[stream])
    return np.random.SeedSequence(base)


def column_seed(rep: int) -> int:
    """The library's ``seed`` (column assignment) of the hybrid: rep mod 5."""
    return rep % 5


def baseline_seed(cell: Cell, n: int, rep: int) -> int:
    return int(seed_seq(cell.sweep, n, cell.gen_no, rep, "base").generate_state(1)[0])


def flip_masks(cell: Cell, n: int, rep: int, L: int = N_FLIPS) -> np.ndarray:
    """(L, n) bool: independent uniform column-flip patterns (convention:
    flipped array = A ^ F[None, :])."""
    rng = np.random.default_rng(seed_seq(cell.sweep, n, cell.gen_no, rep, "flip"))
    return rng.integers(0, 2, size=(L, n)).astype(bool)


# ------------------------------------------------------------------------------ the game
@dataclass
class Game:
    n: int
    cell: Cell
    rep: int
    nulls: np.ndarray                      # sorted player indices of Z
    groups: list                           # distinct sparse dividends: tuples (sorted)
    coefs: np.ndarray                      # their coefficients (lam already applied to residual)
    const: float
    lam: float
    thr_G: np.ndarray | None = None        # threshold group (sorted) or None
    thr_q: int = 0
    resid_groups: list = field(default_factory=list)   # residual draws (before merging), tuples
    resid_coefs: np.ndarray | None = None              # their coefficients without lam
    norms: dict = field(default_factory=dict)
    eval_seconds: float = 0.0

    # --- bookkeeping
    @property
    def n_players(self) -> int:
        return self.n

    @property
    def gid(self) -> str:
        return game_id(self.cell.sweep, self.n, self.cell.label, self.rep)

    def spec(self) -> dict:
        return dict(sweep=self.cell.sweep, n=self.n, label=self.cell.label, rep=self.rep)

    # --- values
    def _membership(self):
        if not hasattr(self, "_M"):
            n = self.n
            M = np.zeros((n, len(self.groups)), dtype=np.float32)
            for j, T in enumerate(self.groups):
                M[list(T), j] = 1.0
            self._M = M
            self._sz = np.array([len(T) for T in self.groups], dtype=np.float32)
        return self._M, self._sz

    def values(self, S) -> np.ndarray:
        import time

        t0 = time.perf_counter()
        S = np.atleast_2d(np.asarray(S, dtype=bool))
        M, sz = self._membership()
        out = np.empty(len(S), dtype=np.float64)
        step = 1 << 15
        for a in range(0, len(S), step):
            Sf = S[a:a + step].astype(np.float32)
            hit = (Sf @ M) == sz[None, :] if len(sz) else np.zeros((len(Sf), 0), bool)
            v = np.full(len(Sf), self.const) + hit.astype(np.float64) @ self.coefs
            if self.thr_G is not None and self.lam != 0.0:
                v = v + self.lam * (S[a:a + step][:, self.thr_G].sum(1) >= self.thr_q)
            out[a:a + step] = v
        self.eval_seconds += time.perf_counter() - t0
        return out

    __call__ = values

    # --- closed forms
    def size_sum(self, f, threshold_f=None) -> np.ndarray:
        """sum_{T containing i} m(T) f(|T|) for every player i (sparse dividends; f float-valued),
        plus lam * [i in G] * sum_{t=q}^{g} C(g-1, t-1) m_t f(t) for the threshold part, computed
        in exact fractions when ``threshold_f`` (int -> Fraction) is given, else with f."""
        out = np.zeros(self.n)
        for T, c in zip(self.groups, self.coefs):
            out[list(T)] += c * f(len(T))
        if self.thr_G is not None and self.lam != 0.0:
            ff = threshold_f or (lambda t: Fraction(f(t)))
            g, q = len(self.thr_G), self.thr_q
            tot = sum(Fraction(comb(g - 1, t - 1)) * thr_dividend(t, q) * ff(t) for t in range(q, g + 1))
            out[self.thr_G] += self.lam * float(tot)
        return out

    def shapley(self) -> np.ndarray:
        return self.size_sum(lambda t: 1.0 / t, lambda t: Fraction(1, t))

    def banzhaf(self) -> np.ndarray:
        return self.size_sum(lambda t: 2.0 ** (1 - t), lambda t: Fraction(1, 2 ** (t - 1)))

    def pair_index(self) -> np.ndarray:
        """Shapley interaction index I_ij = sum_{T >= {i,j}} m(T)/(|T|-1) (diagonal 0)."""
        n = self.n
        I = np.zeros((n, n))
        for T, c in zip(self.groups, self.coefs):
            if len(T) >= 2:
                idx = np.array(T)
                I[np.ix_(idx, idx)] += c / (len(T) - 1)
        if self.thr_G is not None and self.lam != 0.0:
            g, q = len(self.thr_G), self.thr_q
            tot = sum(Fraction(comb(g - 2, t - 2)) * thr_dividend(t, q) / (t - 1) for t in range(max(q, 2), g + 1))
            I[np.ix_(self.thr_G, self.thr_G)] += self.lam * float(tot)
        np.fill_diagonal(I, 0.0)
        return I

    def walsh_sparse(self) -> dict:
        """beta_U = sum_{T >= U} m(T) 2^-|T| over the sparse dividends of size >= 5 only, for every
        U subset of such a dividend with |U| >= 5 (smaller U never alias under strength 5).
        Keys: tuples (sorted).  For the flip-variance prediction (k <= 12)."""
        from itertools import combinations

        beta: dict = {}
        for T, c in zip(self.groups, self.coefs):
            k = len(T)
            if k < 5:
                continue
            w = c * 2.0 ** (-k)
            for u in range(5, k + 1):
                for U in combinations(T, u):
                    beta[U] = beta.get(U, 0.0) + w
        return beta

    def grand_values(self) -> tuple[float, float]:
        e = np.zeros((1, self.n), bool)
        v = self.values(np.vstack([e, ~e]))
        return float(v[0]), float(v[1])


def thr_dividend(t: int, q: int) -> Fraction:
    """Dividend of [|S & G| >= q] on a set T <= G of size t >= q."""
    return Fraction((-1) ** (t - q) * comb(t - 1, q - 1))


def resolve_g(cell: Cell, n: int) -> int:
    return n_active(n) if cell.g == "full" else int(cell.g)


def resolve_q(cell: Cell, n: int) -> int:
    g = resolve_g(cell, n)
    return int(math.ceil(g / 2)) if cell.q == "half" else int(cell.q)


def _distinct_subsets(rng, P: np.ndarray, size: int, count: int) -> list:
    seen, out = set(), []
    total = comb(len(P), size)
    count = min(count, total)
    while len(out) < count:
        T = tuple(sorted(int(x) for x in rng.choice(P, size=size, replace=False)))
        if T not in seen:
            seen.add(T)
            out.append(T)
    return out


def _phi_norm(groups, coefs, n, thr=None) -> float:
    phi = np.zeros(n)
    for T, c in zip(groups, coefs):
        phi[list(T)] += c / len(T)
    if thr is not None:
        G, _ = thr
        phi[G] += 1.0 / len(G)
    return float(np.linalg.norm(phi))


def make_game(sweep: str, n: int, label: str, rep: int) -> Game:
    """Regenerate a game from its id (deterministic)."""
    cell = cell_by_label(n, sweep, label)
    rng = np.random.default_rng(seed_seq(sweep, n, cell.gen_no, rep, "gen"))
    Z = np.sort(rng.choice(n, size=n_null(n), replace=False))
    P = np.array([i for i in range(n) if i not in set(Z.tolist())])
    p = len(P)
    # v_low (always drawn, so that the stream is the same for every cell family)
    low_g = [(int(i),) for i in P]
    low_c = list(rng.normal(0.0, 1.0, size=p))
    for size, cnt, sd in ((2, p, 0.5), (3, p // 2, 0.35), (4, p // 2, 0.35)):
        Ts = _distinct_subsets(rng, P, size, cnt)
        low_g += Ts
        low_c += list(rng.normal(0.0, sd, size=len(Ts)))
    low_c = np.array(low_c, dtype=np.float64)
    # residual
    thr = None
    r_groups: list = []
    r_coefs = np.zeros(0)
    if cell.family == "sparse":
        k, s = cell.k, cell.s
        if cell.signs == "bal" and s % 2:
            raise ValueError("bal needs an even s")
        r_groups = [tuple(sorted(int(x) for x in rng.choice(P, size=k, replace=False))) for _ in range(s)]
        xi = np.abs(rng.normal(0.0, 1.0, size=s))
        if cell.signs == "pm":
            sig = rng.choice([-1.0, 1.0], size=s)
            r_coefs = sig * xi
        elif cell.signs == "plus":
            r_coefs = xi.copy()
        elif cell.signs == "bal":
            r_coefs = xi.copy()
            r_coefs[1::2] = -r_coefs[0::2]
        else:
            raise ValueError(cell.signs)
        r_norm = _phi_norm(r_groups, r_coefs, n)
    else:
        g = resolve_g(cell, n)
        q = resolve_q(cell, n)
        G = P.copy() if g == p else np.sort(rng.choice(P, size=g, replace=False))
        thr = (G, q)
        r_norm = 1.0 / math.sqrt(g)          # ||phi(r)||: 1/g on each of g players
    low_norm = _phi_norm(low_g, low_c, n)
    if cell.rho == "pure":
        lam = 1.0 / r_norm
        low_c = np.zeros_like(low_c)
    else:
        lam = float(cell.rho) * low_norm / r_norm
    # merge dividends (identical groups add)
    merged: dict = {}
    for T, c in zip(low_g, low_c):
        if c != 0.0:
            merged[T] = merged.get(T, 0.0) + float(c)
    if lam != 0.0:
        for T, c in zip(r_groups, r_coefs):
            merged[T] = merged.get(T, 0.0) + lam * float(c)
    groups = sorted(merged, key=lambda T: (len(T), T))
    coefs = np.array([merged[T] for T in groups], dtype=np.float64)
    keep = coefs != 0.0
    groups = [T for T, kk in zip(groups, keep) if kk]
    coefs = coefs[keep]
    game = Game(n=n, cell=cell, rep=rep, nulls=Z, groups=groups, coefs=coefs, const=0.5, lam=lam,
                thr_G=None if thr is None else thr[0], thr_q=0 if thr is None else thr[1],
                resid_groups=r_groups, resid_coefs=r_coefs)
    game.norms = dict(phi_low=0.0 if cell.rho == "pure" else low_norm, phi_r=r_norm,
                      phi_lam_r=abs(lam) * r_norm)
    return game


def descriptors(game: Game) -> dict:
    """One row of games.csv."""
    c = game.cell
    phi = game.shapley()
    d = dict(game_id=game.gid, sweep=c.sweep, n=game.n, cell=c.label, rep=game.rep, family=c.family,
             k=c.k if c.family == "sparse" else np.nan, s=c.s if c.family == "sparse" else np.nan,
             signs=c.signs if c.family == "sparse" else "", rho=str(c.rho), lam=game.lam,
             g=len(game.thr_G) if game.thr_G is not None else np.nan, q=game.thr_q or np.nan,
             nulls=" ".join(map(str, game.nulls.tolist())), n_active=n_active(game.n),
             column_seed=column_seed(game.rep), phi_norm=float(np.linalg.norm(phi)),
             phi_low_norm=game.norms["phi_low"], phi_r_norm=game.norms["phi_r"],
             phi_lam_r_norm=game.norms["phi_lam_r"], n_dividends=len(game.groups),
             realised_order=max([len(T) for T in game.groups] + ([len(game.thr_G)] if game.thr_G is not None and game.lam else [0])))
    if c.family == "sparse":
        d["n_distinct_groups"] = len(set(game.resid_groups))
        d["resid_coef_sum"] = float(np.sum(game.resid_coefs))
        d["M_k"] = float(game.lam * np.sum(game.resid_coefs))
    else:
        d["n_distinct_groups"] = np.nan
        d["resid_coef_sum"] = np.nan
        d["M_k"] = np.nan
    h = hashlib.sha256(json.dumps([list(T) for T in game.groups]).encode()).hexdigest()[:12]
    d["groups_hash"] = h
    return d


def all_games(n: int, sweeps=None, reps=None) -> list[tuple[str, str, int]]:
    """(sweep, label, rep) of every experiment game at n (J_signs `pm` is not regenerated)."""
    out = []
    for c in cells(n):
        if sweeps and c.sweep not in sweeps:
            continue
        for r in (reps if reps is not None else range(REPS[c.sweep])):
            out.append((c.sweep, c.label, r))
    return out


def enumerate_values(game: Game) -> np.ndarray:
    """v on all 2^n coalitions, index = bit mask (bit i = player i); n <= 20 only."""
    n = game.n
    if n > 20:
        raise ValueError("enumeration only for n <= 20")
    masks = np.arange(1 << n, dtype=np.int64)
    S = ((masks[:, None] >> np.arange(n)) & 1).astype(bool)
    return game.values(S)
