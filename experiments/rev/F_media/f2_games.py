"""Item F2 games (the paper's own models) through the LIVE library's media layer.

F2-image: Qwen3-VL-2B-Instruct on the three CC0 photographs of Section 8, 16 SLIC regions, two
questions. The scorer, the photo crops and the questions are those of the article's image example
(``VLMScorer``, ``PHOTOS``, ``QUESTIONS``, ``load_photo``), with a ``dtype`` argument (float32 by default).

F2-text: Qwen3.5-4B (bfloat16 on the GPU), the texts of ``f2_texts.json``, sentences as players, removal
by deletion, output log p(answer) - log p(rival) through ``language.from_causal_lm(..., rival=...)``;
the chat template is that of the article's text example (``chat_template``, ``FIXED_DATE``). The enumeration
scores coalitions grouped by size k, left-padded to P_k; the anchor explanation uses the library's own fixed
padding.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

import fcommon as F
from f1_games import GameDef, as_score, quiet, strict_fp32

# ----------------------------------------------------------------- as in the image example
PHOTOS = {
    "cats_ehrenbach": dict(crop=(220, 360, 1280, 900), species="cat"),
    "cats_chair": dict(crop=(0, 150, 1280, 1300), species="cat"),
    "staffordshire_dogs": dict(crop=(60, 0, 1280, 860), species="dog"),
}
QUESTIONS = {
    "yes": ("Is there a {s} in this picture? Answer yes or no.", ["yes", "no"], "yes"),
    "count": ("How many {s}s are in this picture? Answer with a number.", ["1", "2", "3", "0"], "2"),
}
VLM_BATCH = F.BATCH["f2_image"]
FIXED_DATE = "13 November 2026"                 # the date in the system prompt of the text example


def load_photo(name: str, short_side: int = 224, folder: str = F.PHOTOS) -> np.ndarray:
    from PIL import Image
    im = Image.open(os.path.join(folder, f"{name}.jpg")).convert("RGB").crop(PHOTOS[name]["crop"])
    w, h = im.size
    s = short_side / min(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255.0


class VLMScorer:
    """The image example's scorer: f(batch (m, H, W, 3) in [0, 1]) -> (m, len(answers) + 1): the
    next-token logits of the answers after the fixed question, and the log-sum-exp of all other tokens
    as one more column. Every forward pass has exactly ``batch_size`` images."""

    def __init__(self, model, processor, question: str, answers: list[str], batch_size: int = VLM_BATCH):
        self.model, self.proc, self.batch_size, self.n_model_calls = model, processor, batch_size, 0
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        self.prompt = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        self.ids = []
        for a in answers:
            t = processor.tokenizer.encode(a, add_special_tokens=False)
            assert len(t) == 1, f"answer {a!r} is not one token: {t}"
            self.ids.append(t[0])
        self.class_names = list(answers) + ["(any other token)"]

    def logits(self, batch: np.ndarray) -> np.ndarray:
        import torch
        imgs = [np.clip(np.round(b * 255), 0, 255).astype(np.uint8) for b in batch]
        inp = self.proc(text=[self.prompt] * len(imgs), images=imgs, return_tensors="pt", padding=True)
        dt = next(self.model.parameters()).dtype
        inp = {k: (v.to(self.model.device, dtype=dt) if v.is_floating_point() else v.to(self.model.device))
               for k, v in inp.items()}
        with torch.inference_mode():
            return self.model(**inp).logits[:, -1].float().cpu().numpy().astype(np.float64)

    def reduce(self, z: np.ndarray) -> np.ndarray:
        rest = np.delete(z, self.ids, axis=1)
        mx = rest.max(1, keepdims=True)
        return np.c_[z[:, self.ids], mx[:, 0] + np.log(np.exp(rest - mx).sum(1))]

    def __call__(self, batch) -> np.ndarray:
        batch = np.asarray(batch, np.float32)
        out = []
        for s in range(0, len(batch), self.batch_size):
            b = batch[s:s + self.batch_size]
            k = len(b)
            if k < self.batch_size:
                b = np.concatenate([b, np.repeat(b[-1:], self.batch_size - k, 0)])
            out.append(self.reduce(self.logits(b))[:k])
            self.n_model_calls += 1
        return np.concatenate(out)


_VLM: dict = {}


def load_vlm(dtype_name: str = "float32", device: str | None = None, model_id: str | None = None,
             revision: str | None = None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from f1_games import pick_device
    device = device or pick_device()
    mid, rev = F.MODEL_IDS["qwen3vl_2b"]
    mid, rev = model_id or mid, revision if model_id else rev
    key = (mid, dtype_name, device)
    if key not in _VLM:
        _VLM.clear()
        strict_fp32()
        dt = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype_name]
        model = AutoModelForImageTextToText.from_pretrained(mid, revision=rev, dtype=dt).eval().to(device)
        _VLM[key] = (model, AutoProcessor.from_pretrained(mid, revision=rev))
    return _VLM[key]


def vlm_scorer(model, proc, name: str, qkey: str, batch: int = VLM_BATCH) -> tuple[VLMScorer, str]:
    q, answers, target = QUESTIONS[qkey]
    return VLMScorer(model, proc, q.format(s=PHOTOS[name]["species"]), answers, batch_size=batch), target


def f2_image_game(game: int, dtype_name: str = "float32", device: str | None = None, img: np.ndarray | None = None,
                  photo: tuple[str, str] | None = None, k: int = 16, labels: np.ndarray | None = None,
                  vlm=None) -> GameDef:
    """Game ``game`` of F2-image (or, for tests, any image ``img`` with question key ``photo[1]``)."""
    import shapcub
    from shapcub import image
    name, qkey = photo or F.F2_IMAGE_GAMES[game]
    model, proc = vlm or load_vlm(dtype_name, device)
    x = load_photo(name) if img is None else img
    if labels is None:
        P = image.players(x, method="slic", k=k, seed=0)
    else:
        P = image.players(x, labels=labels)
    if P.n != k:
        raise ValueError(f"{P.n} players, expected {k}")
    f, target = vlm_scorer(model, proc, name, qkey)
    expl = shapcub.explain_image(f, x, P, removal="blur", output="log_odds", target=target,
                                 class_names=f.class_names, batch_size=VLM_BATCH, method="hermite(1,1)", seed=0)
    op = dict(expl.media.output_params)
    meta = dict(target=int(op["target"]), target_label=str(op["target_label"]), photo=name, question=qkey,
                model=F.MODEL_IDS["qwen3vl_2b"][0], revision=F.MODEL_IDS["qwen3vl_2b"][1], batch=VLM_BATCH,
                device=str(next(model.parameters()).device), precision=dtype_name, image_shape=list(x.shape))
    arrays = dict(labels=np.asarray(expl.media.players, dtype=np.int16))
    gd = GameDef("f2_image", game, P.n, expl, as_score(expl._game), meta, arrays)
    gd.meta["_scorer"], gd.meta["_question"] = f, QUESTIONS[qkey][0].format(s=PHOTOS[name]["species"])
    return gd


def rescorer_image(gd: GameDef, batch: int):
    """Another batching of the same image game: the anchor's renderer, a scorer copy with ``batch``."""
    from shapcub import evaluation, image
    f0 = gd.meta["_scorer"]
    f = VLMScorer(f0.model, f0.proc, gd.meta["_question"], f0.class_names[:-1], batch_size=batch)
    render = image.renderer(gd.expl.media)
    game = evaluation.RenderedGame(render, f, batch, output=image._reducer("log_odds", "logits",
                                                                            len(f.class_names), gd.meta["target"]))
    return as_score(game)


# ----------------------------------------------------------------- F2-text
def load_texts() -> dict:
    with open(F.TEXTS_JSON) as fh:
        return json.load(fh)


_LM: dict = {}


def load_lm(dtype_name: str = "bfloat16", device: str | None = None, model_id: str | None = None,
            revision: str | None = None):
    """(tokenizer, model): AutoModelForCausalLM, eager attention (as Section 8)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from f1_games import pick_device
    device = device or pick_device()
    mid, rev = F.MODEL_IDS["qwen35_4b"]
    mid, rev = model_id or mid, revision if model_id else rev
    key = (mid, dtype_name, device)
    if key not in _LM:
        _LM.clear()
        strict_fp32()
        dt = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype_name]
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
        lm = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=dt, attn_implementation="eager")
        _LM[key] = (tok, lm.eval().to(device))
    return _LM[key]


def chat_template(tok, instruction: str) -> str:
    msgs = [{"role": "user", "content": instruction}]
    try:
        template = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        template = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return re.sub(r"Today Date: [^\n]*", f"Today Date: {FIXED_DATE}", template)


def text_spec(game: int, texts: dict | None = None) -> dict:
    texts = texts or load_texts()
    key = F.F2_TEXT_GAMES[game]
    t = texts["texts"][key]
    sentences = [s for _, s in t["sentences"]]
    instruction = texts["instruction"].replace("{question}", t["question"])
    return dict(key=key, sentences=sentences, names=[k for k, _ in t["sentences"]], instruction=instruction,
                answer=t["answer"], rival=t["rival"], text=" ".join(sentences))


class SizePaddedLM:
    """bool coalitions (m, n) -> log p(answer) - log p(rival) (float64), coalitions grouped by size k,
    each group left-padded to ``pad[k]`` tokens, in batches of exactly ``batch`` (the last batch of a
    group padded with copies of its first text; their scores are dropped). ``order`` = "forward" or
    "reverse" (V6 uses another order, batch size and padding)."""

    def __init__(self, scorer, render, pad: dict[int, int], batch: int, order: str = "forward",
                 extra_pad: int = 0) -> None:
        self.scorer, self.render, self.pad, self.batch = scorer, render, pad, int(batch)
        self.order, self.extra_pad = order, int(extra_pad)
        self.n_model_calls = 0

    def __call__(self, coal: np.ndarray) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coal, dtype=bool))
        size = c.sum(1)
        out = np.empty(len(c), dtype=np.float64)
        ks = sorted(set(size.tolist()), reverse=(self.order == "reverse"))
        for k in ks:
            rows = np.nonzero(size == k)[0]
            if self.order == "reverse":
                rows = rows[::-1]
            s = self.scorer.with_padding(self.pad[int(k)] + self.extra_pad)
            for b0 in range(0, len(rows), self.batch):
                r = rows[b0:b0 + self.batch]
                texts = [self.render(c[i]) for i in r]
                texts += [texts[0]] * (self.batch - len(texts))
                v = np.asarray(s(texts), dtype=np.float64)[:len(r)]
                out[r] = v
                self.n_model_calls += 2
        return out


def padding_table(scorer, render, n: int) -> dict[int, int]:
    """P_k = the longest prompt among all coalitions of size k plus the longer reply."""
    reply = max(len(scorer.answer_ids), len(scorer.rival_ids))
    pad = {k: 0 for k in range(n + 1)}
    allc = F.bits(np.arange(1 << n), n)
    size = allc.sum(1)
    for i in range(len(allc)):
        L = len(scorer.encode_prompt(render(allc[i]))) + reply
        k = int(size[i])
        if L > pad[k]:
            pad[k] = L
    return pad


def f2_text_game(game: int, dtype_name: str = "bfloat16", device: str | None = None, spec: dict | None = None,
                 lm=None, pad_cache: str | None = None) -> GameDef:
    """Game ``game`` of F2-text (or, for tests, a ``spec`` dict with text/sentences/answer/rival/instruction)."""
    import shapcub
    from shapcub import language
    spec = spec or text_spec(game)
    tok, model = lm or load_lm(dtype_name, device)
    template = chat_template(tok, spec["instruction"])
    scorer = language.from_causal_lm(model, tok, answer=spec["answer"], template=template, rival=spec["rival"])
    for ids, s in ((scorer.answer_ids, spec["answer"]), (scorer.rival_ids, spec["rival"])):
        full = tok(template.replace("{text}", "x") + s, add_special_tokens=False)["input_ids"]
        if list(full[-len(ids):]) != list(ids):
            raise ValueError("a reply tokenizes differently in context")
    text = spec["text"]
    units = language.units(text, unit="sentence")
    want = []
    pos = 0
    for s in spec["sentences"]:
        a = text.index(s, pos)
        want.append((a, a + len(s)))
        pos = a + len(s)
    if [tuple(map(int, sp)) for sp in np.asarray(units.spans)] != want:
        units = language.units(text, spans=want)
    n = units.n
    if n != len(spec["sentences"]):
        raise ValueError(f"{n} sentence units, expected {len(spec['sentences'])}")
    expl = shapcub.explain_text(scorer, text, units=units, removal="delete", method="hermite(1,1)",
                                batch_size=F.BATCH["f2_text"], seed=0)
    render = language.renderer(expl.media)
    pad = None
    if pad_cache and os.path.exists(pad_cache):
        with open(pad_cache) as fh:
            pad = {int(k): int(v) for k, v in json.load(fh).items()}
    if pad is None:
        pad = padding_table(scorer, render, n)
        if pad_cache:
            F.write_json_atomic(pad_cache, {str(k): v for k, v in pad.items()})
    game_fn = SizePaddedLM(scorer, render, pad, F.BATCH["f2_text"])
    meta = dict(model=F.MODEL_IDS["qwen35_4b"][0], revision=F.MODEL_IDS["qwen35_4b"][1], text=spec["key"] if "key" in spec else "test",
                answer_ids=scorer.answer_ids.tolist(), rival_ids=scorer.rival_ids.tolist(),
                keep_arg=str(scorer._keep_arg), padding={str(k): v for k, v in pad.items()},
                batch=F.BATCH["f2_text"], device=str(next(model.parameters()).device), precision=dtype_name,
                target=-1, target_label=f"{spec['answer']} vs {spec['rival']}")
    gd = GameDef("f2_text", game, n, expl, game_fn, meta, {})
    gd.meta["_scorer"], gd.meta["_render"], gd.meta["_pad"] = scorer, render, pad
    return gd


def rescorer_text(gd: GameDef, batch: int, extra_pad: int = 8):
    """V6 for F2-text: reverse order, another batch size and 8 more padding tokens."""
    return SizePaddedLM(gd.meta["_scorer"], gd.meta["_render"], gd.meta["_pad"], batch, order="reverse",
                        extra_pad=extra_pad)


__all__ = ["f2_image_game", "f2_text_game", "rescorer_image", "rescorer_text", "load_vlm", "load_lm", "quiet"]
