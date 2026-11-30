"""Item F1 games through the LIVE library's media layer.

Each builder returns a ``GameDef``: the anchor explanation (cheap rule H(1,1), 2n+2 coalitions plus the
library's repeatability call), the callable that scores any coalitions with the anchor's own renderer,
adapter, batching and target (``expl._game``), and metadata. The chunked enumeration
(``enumeration.py``) calls that callable; nothing here computes a table.

Call ``fcommon.use_live()`` before importing this module's functions' dependencies (run_units does).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

import fcommon as F

IMG_SIDE = 384
GRID = (4, 4)
PATCH = 32


@dataclass
class GameDef:
    family: str
    game: int
    n: int
    expl: object                       # the anchor explanation (live library)
    score: object                      # callable: bool coalitions (m, n) -> float64 (m,)
    meta: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)   # stored with every chunk (label maps, token ids)

    def anchor(self) -> tuple[np.ndarray, np.ndarray]:
        """(masks, values) of the anchor explanation's distinct coalitions."""
        c = np.asarray(self.expl._coalitions, dtype=bool)
        v = np.asarray(self.expl._raw_table, dtype=np.float64)
        return F.masks_of(c), v


def quiet(game) -> None:
    """No progress lines from the library's batcher during the enumeration."""
    b = getattr(game, "batches", None)
    if b is not None and hasattr(b, "progress"):
        b.progress = None


def as_score(game):
    quiet(game)

    def score(coal: np.ndarray) -> np.ndarray:
        return np.asarray(game(np.asarray(coal, dtype=bool)), dtype=np.float64).reshape(-1)
    return score


# ================================================================== F1-text (DistilBERT SST-2, n = 14)
_TEXT_MODEL: dict = {}


def load_text_model(device: str = "cpu"):
    """(tokenizer, model, adapter), cached per process. Weights from the local cache only."""
    if device not in _TEXT_MODEL:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from shapcub import language
        mid, rev = F.MODEL_IDS["distilbert_sst2"]
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
        model = AutoModelForSequenceClassification.from_pretrained(mid, revision=rev, dtype=torch.float32)
        model = model.eval().to(device)
        _TEXT_MODEL[device] = (tok, model, language.from_transformers(model, tok))
    return _TEXT_MODEL[device]


def text_units(sentence: str, tok):
    from shapcub import language
    return language.units(sentence, unit="word", tokenizer=tok)


def text_game(sentence: str, game: int, n_expected: int = 14, device: str = "cpu",
              family: str = "f1_text") -> GameDef:
    import shapcub
    tok, _, adapter = load_text_model(device)
    units = text_units(sentence, tok)
    if units.n != n_expected:
        raise ValueError(f"{units.n} word units, expected {n_expected}")
    expl = shapcub.explain_text(adapter, sentence, units, removal="mask", output="log_odds",
                                method="hermite(1,1)", batch_size=F.BATCH["f1_text"], seed=0)
    op = dict(expl.media.output_params)
    meta = dict(target=int(op["target"]), target_label=str(op["target_label"]), removal=expl.media.removal,
                n_tokens=int(len(expl.media.arrays["token_ids"])), model=F.MODEL_IDS["distilbert_sst2"][0],
                revision=F.MODEL_IDS["distilbert_sst2"][1], batch=F.BATCH["f1_text"], device=device,
                precision="float32")
    arrays = dict(token_ids=np.asarray(expl.media.arrays["token_ids"]),
                  token_unit=np.asarray(expl.media.arrays["token_unit"]))
    return GameDef(family, game, units.n, expl, as_score(expl._game), meta, arrays)


# ================================================================== F1-image (ViT-B/32-384, n = 16)
_IMAGE_MODEL: dict = {}


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def strict_fp32() -> None:
    """TF32 off, highest float32 matmul precision."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def load_image_model(device: str | None = None, batch: int | None = None):
    """(processor, model, adapter) for ViT-B/32-384, cached per process (do_resize=False, float32)."""
    device = device or pick_device()
    batch = batch or F.BATCH["f1_image"]
    key = (device, batch)
    if key not in _IMAGE_MODEL:
        import torch
        from transformers import AutoImageProcessor, ViTForImageClassification

        from shapcub import image
        strict_fp32()
        mid, rev = F.MODEL_IDS["vit_b32_384"]
        proc = AutoImageProcessor.from_pretrained(mid, revision=rev, do_resize=False)
        model = ViTForImageClassification.from_pretrained(mid, revision=rev, dtype=torch.float32)
        adapter = image.from_transformers(model, proc, device=device, batch_size=batch)
        _IMAGE_MODEL[key] = (proc, model, adapter)
    return _IMAGE_MODEL[key]


def load_imagenette(path: str) -> np.ndarray:
    """Shorter side to 384 (Lanczos), central 384 x 384 crop, float32 in [0, 1]."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = IMG_SIDE / min(w, h)
    im = im.resize((max(IMG_SIDE, round(w * s)), max(IMG_SIDE, round(h * s))), Image.LANCZOS)
    w, h = im.size
    left, top = (w - IMG_SIDE) // 2, (h - IMG_SIDE) // 2
    im = im.crop((left, top, left + IMG_SIDE, top + IMG_SIDE))
    return np.asarray(im).astype(np.float32) / 255.0


def image_game(img: np.ndarray, game: int, grid=GRID, patch: int | None = PATCH, device: str | None = None,
               family: str = "f1_image") -> GameDef:
    import shapcub
    from shapcub import image
    device = device or pick_device()
    _, _, adapter = load_image_model(device)
    P = image.players(img, method="grid", k=grid, patch=patch)
    expl = shapcub.explain_image(adapter, img, P, removal="blur", output="log_odds", method="hermite(1,1)",
                                 batch_size=F.BATCH["f1_image"], seed=0)
    op = dict(expl.media.output_params)
    meta = dict(target=int(op["target"]), target_label=str(op["target_label"]), removal=expl.media.removal,
                removal_params={k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                                for k, v in dict(expl.media.removal_params).items()},
                model=F.MODEL_IDS["vit_b32_384"][0], revision=F.MODEL_IDS["vit_b32_384"][1],
                batch=F.BATCH["f1_image"], device=str(device), precision="float32", grid=list(grid))
    arrays = dict(labels=np.asarray(expl.media.players, dtype=np.int16))
    return GameDef(family, game, P.n, expl, as_score(expl._game), meta, arrays)


def instances_csv(kind: str) -> str:
    return os.path.join(F.RESULTS, f"f1_{kind}_instances.csv")


def text_instance(game: int) -> str:
    import pandas as pd
    d = pd.read_csv(instances_csv("text"))
    row = d[d.instance == game]
    if len(row) != 1:
        raise KeyError(f"instance {game} not in {instances_csv('text')}")
    return str(row.sentence.iloc[0])


def image_instance(game: int) -> str:
    import pandas as pd
    d = pd.read_csv(instances_csv("image"))
    row = d[d.instance == game]
    if len(row) != 1:
        raise KeyError(f"instance {game} not in {instances_csv('image')}")
    return os.path.join(F.DATA, "imagenette", str(row.relpath.iloc[0]))
