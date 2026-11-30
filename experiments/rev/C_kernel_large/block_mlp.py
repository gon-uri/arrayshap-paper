"""C2: additive-over-blocks MLP.

f(z) = out_mean + out_scale * (b0 + sum_k g_k(z'_{B_k})), z' standardised with the training rows'
scaler, g_k an MLP |B_k| -> 64 -> 64 -> 1 (ReLU).  Regression: out_mean, out_scale = mean and std of
the training target (the network is trained on the standardised target); classification: the
logit (out_mean = 0, out_scale = 1).

torch is needed only by ``train`` (laptop).  Everything else is numpy float64 from the exported
npz, so the cluster needs no torch.
"""
from __future__ import annotations

import os

import numpy as np

HIDDEN = 64
EPOCHS = 500
BATCH = 200
LR = 1e-3
ALPHA = 1e-4             # sklearn's L2 convention: 0.5 * alpha * ||W||^2 / batch size (weights only)
TORCH_SEED = 0
PARTITION_SEED = 20261114
N_BLOCKS = {30: 2, 79: 6, 101: 7}


def partition(dataset: str, n: int) -> list[np.ndarray]:
    """Fixed partition: default_rng([20261114, crc(dataset)]).permutation(n), np.array_split into
    K blocks; each block sorted (bit i of a block table <-> the i-th smallest player of the block)."""
    import common as C

    perm = np.random.default_rng([PARTITION_SEED, C.crc(dataset)]).permutation(n)
    return [np.sort(b) for b in np.array_split(perm, N_BLOCKS[n])]


# =========================================================================== training (torch)
def train(Xs, y, blocks, task: str, epochs: int = EPOCHS, log=None) -> dict:
    """Train the block network on standardised inputs Xs (float32 copy is made) and the target y
    (regression: already standardised).  Returns float64 numpy weights."""
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(TORCH_SEED)
    X = torch.tensor(np.asarray(Xs, dtype=np.float32))
    Y = torch.tensor(np.asarray(y, dtype=np.float32)).reshape(-1)
    idx = [torch.tensor(b, dtype=torch.long) for b in blocks]
    nets = torch.nn.ModuleList([torch.nn.Sequential(
        torch.nn.Linear(len(b), HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, 1)) for b in blocks])
    b0 = torch.nn.Parameter(torch.zeros(()))
    params = list(nets.parameters()) + [b0]
    opt = torch.optim.Adam(params, lr=LR)
    weights = [m.weight for net in nets for m in net if isinstance(m, torch.nn.Linear)]
    gen = torch.Generator().manual_seed(TORCH_SEED)

    def forward(Z):
        return b0 + sum(net(Z[:, ix]).reshape(-1) for net, ix in zip(nets, idx))

    N = len(X)
    for ep in range(epochs):
        order = torch.randperm(N, generator=gen)
        for s in range(0, N, BATCH):
            bi = order[s: s + BATCH]
            out = forward(X[bi])
            if task == "classification":
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out, Y[bi])
            else:
                loss = 0.5 * torch.mean((out - Y[bi]) ** 2)
            loss = loss + 0.5 * ALPHA * sum((W ** 2).sum() for W in weights) / len(bi)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if log and (ep + 1) % 100 == 0:
            log(f"epoch {ep + 1}: loss {float(loss):.4g}")
    out = dict(b0=float(b0.detach()))
    for k, net in enumerate(nets):
        lin = [m for m in net if isinstance(m, torch.nn.Linear)]
        for li, m in enumerate(lin, start=1):
            out[f"W{li}_{k}"] = m.weight.detach().numpy().astype(np.float64).T.copy()     # (in, out)
            out[f"b{li}_{k}"] = m.bias.detach().numpy().astype(np.float64).copy()
    out["_torch_forward"] = lambda Z32: forward(torch.tensor(np.asarray(Z32, dtype=np.float32))).detach().numpy()
    return out


# =========================================================================== numpy model
def save(path: str, p: dict) -> None:
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez(tmp, **{k: np.asarray(v) for k, v in p.items() if not k.startswith("_")})
    os.replace(tmp, path)


def load(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        p = {k: z[k] for k in z.files}
    for k in ("b0", "out_mean", "out_scale"):
        p[k] = float(p[k])
    p["task"] = str(p["task"])
    p["K"] = int(p["K"])
    p["blocks"] = [p[f"block_{k}"] for k in range(p["K"])]
    return p


def block_forward(p: dict, k: int, Zb) -> np.ndarray:
    """g_k on standardised block inputs Zb (rows x |B_k|), float64."""
    h = np.maximum(Zb @ p[f"W1_{k}"] + p[f"b1_{k}"], 0.0)
    h = np.maximum(h @ p[f"W2_{k}"] + p[f"b2_{k}"], 0.0)
    return (h @ p[f"W3_{k}"] + p[f"b3_{k}"]).reshape(-1)


def output(p: dict, Z, chunk: int = 65536) -> np.ndarray:
    """f(Z) in float64 (raw feature units in, explained output out)."""
    Z = np.atleast_2d(np.asarray(Z, dtype=np.float64))
    out = np.empty(len(Z))
    for s in range(0, len(Z), chunk):
        Zs = (Z[s: s + chunk] - p["mu"]) / p["sd"]
        raw = p["b0"] + sum(block_forward(p, k, Zs[:, b]) for k, b in enumerate(p["blocks"]))
        out[s: s + chunk] = p["out_mean"] + p["out_scale"] * raw
    return out


def block_tables(p: dict, x, bg, rows_per_call: int = 2 ** 18) -> tuple[list[np.ndarray], float]:
    """(tables, const): t_k[mask] = out_scale * mean_b g_k(x'_T, b'_{B_k \\ T}) for every T of block k
    (bit i <-> blocks[k][i]); v(S) = const + sum_k t_k[S cap B_k]."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    bg = np.atleast_2d(np.asarray(bg, dtype=np.float64))
    xs, bs = (x - p["mu"]) / p["sd"], (bg - p["mu"]) / p["sd"]
    nb = len(bs)
    tables = []
    for k, blk in enumerate(p["blocks"]):
        m = len(blk)
        N = 1 << m
        t = np.empty(N)
        step = max(1, rows_per_call // nb)
        for s in range(0, N, step):
            masks = np.arange(s, min(N, s + step))
            bits = ((masks[:, None] >> np.arange(m)) & 1).astype(bool)
            Z = np.where(bits[:, None, :], xs[blk][None, None, :], bs[:, blk][None, :, :]).reshape(-1, m)
            t[s: s + len(masks)] = block_forward(p, k, Z).reshape(len(masks), nb).mean(1)
        tables.append(p["out_scale"] * t)
    return tables, p["out_mean"] + p["out_scale"] * p["b0"]


class BlockGame:
    """v(S) = const + sum_k t_k[S cap B_k] (lookup), callable on boolean (m, n) or (n,)."""

    def __init__(self, tables, const: float, blocks, n: int) -> None:
        self.tables, self.const, self.blocks = tables, float(const), [np.asarray(b) for b in blocks]
        self.n = self.n_players = n
        self._w = [(1 << np.arange(len(b))).astype(np.int64) for b in self.blocks]

    def __call__(self, coalitions) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        if c.shape[1] != self.n:
            raise ValueError(f"coalitions must have {self.n} columns, got {c.shape[1]}")
        out = np.full(len(c), self.const)
        for t, b, w in zip(self.tables, self.blocks, self._w):
            out += t[c[:, b].astype(np.int64) @ w]
        return out


def block_exact(tables, blocks, n: int) -> dict:
    """Exact Shapley values from the block tables: per block E3.shapley_direct (reference) and
    E3.per_order_shapley(E3.moebius) (check); the order decomposition and the dividend spectrum of
    the whole game (orders are additive over blocks)."""
    import e3_blackbox as E3

    phi_a, phi_b = np.zeros(n), np.zeros(n)
    po = np.zeros((n + 1, n))
    m2 = np.zeros(n + 1)
    eff_abs = 0.0
    for t, b in zip(tables, blocks):
        m = len(b)
        pa = E3.shapley_direct(t, m)
        mob = E3.moebius(t, m)
        pob = E3.per_order_shapley(mob, m, lambda k: 1.0 / k)
        phi_a[b] = pa
        phi_b[b] = pob.sum(0)
        po[: m + 1, b] = pob
        _, pc = E3.popcounts(m)
        m2[: m + 1] += np.bincount(pc, weights=mob ** 2, minlength=m + 1)
        eff_abs = max(eff_abs, abs(pa.sum() - (t[-1] - t[0])))
    return dict(phi=phi_a, phi_moebius=phi_b, per_order=po, m2=m2)


def spectrum_record(phi, po, m2) -> dict:
    """E3.spectrum's dividend descriptors from the order decomposition (n + 1 x n) and the sums
    of squared dividends by order."""
    import e3_blackbox as E3

    na2 = max(float(phi @ phi), 1e-300)
    nk = (po ** 2).sum(1)
    tot = max(nk.sum(), 1e-300)
    rec = {}
    for name, v in zip(E3.ORDER_BINS, E3.bin_orders(nk / tot)):
        rec[f"div_share_{name}"] = v
    for name, v in zip(E3.ORDER_BINS, E3.bin_orders(po @ phi / na2)):
        rec[f"div_proj_{name}"] = v
    cum = np.cumsum(po, axis=0)
    for k in (1, 2, 3, 4):
        rec[f"tail_gt{k}"] = float(np.sum((phi - cum[k]) ** 2) / na2)
    big = np.nonzero(m2[1:] > 1e-24 * max(m2[1:].sum(), 1e-300))[0]
    rec["max_order"] = int(big.max() + 1) if len(big) else 0
    return rec
