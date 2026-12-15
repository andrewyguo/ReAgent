"""The capture-style reference: how every val image was photographed (device, degradation, lighting,
time of day, colour, intent) and a short style phrase, one Qwen call per image. The style agent
compares the model's errors and the generated pool against it (feedback/, properties/reference.py
loads it).

Two instruments, both the paper's (assets/style_instrument/):
  capture_style_v1   detection and segmentation, over the positive val images: the class is named
                     in the prompt (plainly; the paper's segmentation references named it
                     `chair_fold0100`), 400 tokens, images above 2048 px downscaled, one strict-JSON
                     retry; an out-of-vocabulary answer becomes null (degradation: ["clean"])
  cls_style_v1_qwen35  classification, over every val image: no class name, its own vocabulary,
                     300 tokens, images downscaled to 1024 px, no retry; an out-of-vocabulary value
                     drops that facet, an unparseable reply drops the image (counted)

Answers are cached per image (keyed on the instrument, its tag, the prompt, the file name and the
image's sha256), so a killed build resumes.
"""
from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from ..properties.vlm import STRICT_RETRY_SUFFIX, VLMServerEngine, _sha256_file

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "style_instrument"
CAPTURE = "capture_style_v1"
CLS = "cls_style_v1"


def load_instrument(name: str) -> dict:
    return yaml.safe_load((ASSETS / f"{name}.yaml").read_text())


def instrument_for(task: str) -> str:
    return CLS if task == "classification" else CAPTURE


# ---------------------------------------------------------------- prompts
def capture_prompt(class_text: str, inst: dict | None = None) -> str:
    inst = inst or load_instrument(CAPTURE)
    facets = inst["facets"]
    keys = list(facets)
    multi = {k for k, f in facets.items() if f.get("multi")}
    lines = [
        f"Look at this photograph, which contains at least one {class_text}.",
        "Classify the CAPTURE STYLE of this photograph -- how it was taken and rendered, NOT "
        f"what is in it. Do not describe the {class_text} or any other scene content.",
        "Answer ALL of the following questions. For each single-select question, choose EXACTLY "
        "ONE listed value. The question marked SELECT ALL THAT APPLY takes a JSON array instead.",
        "",
    ]
    for i, key in enumerate(keys, 1):
        f = facets[key]
        marker = "SELECT ALL THAT APPLY. " if key in multi else ""
        lines.append(f"{i}. {marker}{f['question']}")
        for value, label in f["choices"]:
            lines.append(f'   - {json.dumps(value)}: {label}')
        lines.append("")
    n = len(keys)
    lines.append(f"{n + 1}. style_prompt: a SHORT phrase (5-12 words), in the style of an "
                 f"image-generation prompt PREFIX, describing capture style ONLY (no scene "
                 f"content), ending with the word \"of\" -- e.g. \"Dim point-and-shoot photo, warm "
                 f"cast, of\".")
    lines.append(f"{n + 2}. style_notes: one or two sentences explaining WHY you chose these "
                 f"facets, citing specifics of the photograph itself (not the scene).")
    lines.append("")
    schema = ", ".join(f'"{k}": [<value>, ...]' if k in multi else f'"{k}": <string>'
                       for k in keys + list(inst["free_text"]))
    lines.append("Respond with STRICT JSON only, no other text, with exactly these keys:")
    lines.append("{" + schema + "}")
    return "\n".join(lines)


def cls_prompt(inst: dict | None = None) -> str:
    inst = inst or load_instrument(CLS)
    p = inst["prompt"]
    for facet, vocab in inst["vocab"].items():
        p = p.replace("{" + facet + "}", str(list(vocab)))
    return p


# ---------------------------------------------------------------- parsing
def _json_object(raw: str):
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0), strict=False)
    except json.JSONDecodeError:
        return None


def parse_capture(raw: str, inst: dict) -> dict | None:
    """{facet: value or None (degradation: a list), style_prompt, style_notes} or None when the reply
    holds no JSON object."""
    obj = _json_object(raw)
    if obj is None:
        return None
    facets = inst["facets"]
    out = {}
    for k, f in facets.items():
        allowed = {c[0] for c in f["choices"]}
        v = obj.get(k)
        if f.get("multi"):
            seen, keep = set(), []
            for x in (v if isinstance(v, list) else []):
                if x in allowed and x not in seen:
                    seen.add(x)
                    keep.append(x)
            out[k] = keep or (["clean"] if k == "degradation" else keep)
        else:
            out[k] = v if v in allowed else None
    for k in inst["free_text"]:
        v = obj.get(k)
        out[k] = v.strip()[:int(inst["free_text_max_chars"])] if isinstance(v, str) else ""
    return out


def parse_cls(raw: str, inst: dict) -> dict | None:
    """Lenient about fences and case, strict about the vocabulary: an out-of-vocabulary value drops
    that facet; None when nothing usable came back."""
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not m:
        return None
    try:
        doc = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(doc, dict):
        return None
    vocab, ans = inst["vocab"], {}
    for facet in vocab:
        v = doc.get(facet)
        if facet == "degradation":
            if isinstance(v, str):
                v = [v]
            keep = [str(x).strip().lower() for x in (v or []) if str(x).strip().lower() in vocab[facet]]
            if keep:
                ans[facet] = keep
        else:
            s = str(v or "").strip().lower()
            if s in vocab[facet]:
                ans[facet] = s
    for k in ("style_prompt", "style_notes"):
        s = str(doc.get(k) or "").strip()
        if s:
            ans[k] = s
    return ans or None


# ---------------------------------------------------------------- measuring
def make_engine(cfg: dict, inst: dict) -> VLMServerEngine:
    """The instrument's own request settings (tokens, image size cap) on the run's Qwen server."""
    v = cfg["vlm"]
    return VLMServerEngine(v.get("url") or cfg["servers"]["llm_url"], v.get("model"),
                           int(inst["max_new_tokens"]), max_parallel=int(v.get("max_parallel") or 8),
                           timeout=float(v.get("timeout_s") or 90),
                           max_image_side=int(inst["max_image_side"]), usage_tag="style_reference")


def measure(engine, inst: dict, prompt: str, cache_dir: Path, image_path: Path) -> dict | None:
    """One image's answers (cached), or None when the reply could not be parsed."""
    # keyed on the file name too, as the paper's was: two val images with the same bytes (Objects365
    # has such pairs) are each asked
    key = hashlib.sha256(f"style|{inst['name']}|{engine.instrument_tag}|{prompt}|"
                         f"{Path(image_path).name}|{_sha256_file(image_path)}".encode()).hexdigest()
    cpath = Path(cache_dir) / key[:2] / f"{key}.json"
    if cpath.exists():
        try:
            cached = json.loads(cpath.read_text())
            if cached.get("answers"):
                return cached["answers"]
        except Exception:  # noqa: BLE001 - an unreadable entry is asked again
            pass
    parse = parse_capture if inst["name"] == CAPTURE else parse_cls
    raw = engine.ask([str(image_path)], prompt)
    ans = parse(raw, inst)
    if ans is None and inst.get("strict_retry"):
        raw2 = engine.ask([str(image_path)], prompt + STRICT_RETRY_SUFFIX,
                          max_new_tokens=max(600, engine.max_new_tokens))
        ans = parse(raw2, inst)
        raw = f"{raw}\n--- strict retry ---\n{raw2}"
    if ans is None:                         # not cached: a rerun asks again
        return None
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps({"model": engine.model_id, "instrument_tag": engine.instrument_tag,
                                 "raw": raw, "answers": ans}))
    return ans


def val_images(run, inst_name: str) -> list[str]:
    """The val images the instrument is asked about: detection's and segmentation's positives in the
    split's order, every classification image in sorted order."""
    items = run.task.val_items(run)
    if inst_name == CLS:
        return sorted(name for name, _pos in items)
    return [name for name, pos in items if pos]


def build_style_reference(run, engine=None, progress_every: int = 50) -> dict:
    """The style reference document for the run's class and fold."""
    task = run.cfg["class"]["task"]
    name = instrument_for(task)
    inst = load_instrument(name)
    engine = engine or make_engine(run.cfg, inst)
    engine.ensure_loaded()
    tag = engine.model_id.replace("/", "_")
    want = run.cfg["styles"]["reference_model"]
    if tag != want:
        raise RuntimeError(f"[analyze] the server serves {engine.model_id!r}, but the config's "
                           f"styles.reference_model is {want!r}: a reference must be named after "
                           f"the model that measured it (--set styles.reference_model={tag})")
    prompt = cls_prompt(inst) if name == CLS else capture_prompt(run.display, inst)
    names = val_images(run, name)
    img_dir = run.val_image_dir()
    for n in names:
        if not (img_dir / n).exists():
            raise FileNotFoundError(f"[analyze] val image missing: {img_dir / n}")
    cache_dir = run.cache_root / "style"

    def one(i, n):
        ans = measure(engine, inst, prompt, cache_dir, img_dir / n)
        if progress_every and (i + 1) % progress_every == 0:
            print(f"[analyze style] {i + 1}/{len(names)}", flush=True)
        return n, ans

    with ThreadPoolExecutor(max_workers=max(1, min(engine.max_parallel, len(names)))) as pool:
        results = list(pool.map(lambda a: one(*a), list(enumerate(names))))
    images = {n: a for n, a in results if a}
    n_bad = len(results) - len(images)
    if n_bad:
        print(f"[analyze style] {n_bad} of {len(names)} replies could not be parsed; those images "
              f"are left out", flush=True)
    doc = {"instrument": name, "model": tag, "model_id": engine.model_id, "class": run.cls}
    if name == CAPTURE:
        doc["cls_display"] = run.display
    doc.update({"split": "val", "real_n": run.real_n, "n_images": len(images),
                "n_unparseable": n_bad, "max_side": int(inst["max_image_side"]), "images": images})
    return doc


def write(doc: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = {"width": 100} if doc["instrument"] == CLS else {}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, **kw))
    tmp.replace(path)
