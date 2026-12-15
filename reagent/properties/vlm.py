"""The VLM instrument: the class's VLM questions, on the local Qwen server, in one of two framings
(the task adapter's `vlm_framing`):

  box    (detection)     one call per box with two images, the full scene and a padded crop of the
                         box, about the object in the crop (`measure_box`)
  image  (segmentation)  one call per image with the plain photograph, about the class content of
                         the scene as a whole (`measure_image`); multi-select questions
                         (`axes.VLM_MULTI_AXES`) are answered with arrays

Every answer is strict JSON over the closed choice sets of `axes.VLM_AXES`. Greedy decoding, so the
answer cache is a real cache: answers are cached on (instrument tag | instrument prompt | image sha
[| crop sha]), across runs. Images above `max_image_side` are downscaled before sending (larger
requests fall off a cliff on this server: they never answer).

`configure_instrument(class_name, framing)` builds the prompt for the run's class. The release
names the class plainly ("fire extinguisher"); the paper's runs named the class id with its fold
("fire extinguisher fold0050"), so the release's answers can differ slightly from the paper's.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from ..backends import usage_log
from . import axes as spec

CROP_PAD_FRAC = 0.4
CROP_MIN_SIDE = 512
CROP_QUALITY = 95
SERVER_MAX_IMAGE_SIDE = 2048
SERVER_SEND_QUALITY = 92
STRICT_RETRY_SUFFIX = ("\n\nCRITICAL: reply with the JSON object ONLY. No reasoning, no explanation, "
                       "no markdown fence. Your entire reply must start with { and end with }.")


class VLMServerEngine:
    """`ask()` over the server's OpenAI-compatible API. Thread-safe: `max_parallel` concurrent calls
    are the intended use. Transport failures are retried, then raised: a box that silently comes
    back unmeasured would change the distribution it feeds."""
    RETRY_SLEEPS = (5, 15, 45)

    def __init__(self, base_url: str, model_id: str | None, max_new_tokens: int = 400,
                 max_parallel: int = 8, timeout: float = 90.0,
                 max_image_side: int = SERVER_MAX_IMAGE_SIDE, usage_tag: str = "vlm"):
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id            # None -> the served model, resolved on ensure_loaded()
        self.max_new_tokens = max_new_tokens
        self.max_parallel = max(1, int(max_parallel))
        self.timeout = timeout
        self.max_image_side = int(max_image_side)
        self.usage_tag = usage_tag
        self._checked = False
        self._lock = threading.Lock()

    @property
    def instrument_tag(self) -> str:
        """Model and size cap: both change the answers, so both key the cache and the val
        reference."""
        return f"{self.model_id}|ms{self.max_image_side}"

    def served_models(self) -> list:
        with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=30) as r:
            return [m["id"] for m in json.loads(r.read()).get("data", [])]

    def ensure_loaded(self):
        """Check that the server is up and serves the model the measurements are attributed to."""
        with self._lock:
            if self._checked:
                return
            try:
                ids = self.served_models()
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"[vlm] server {self.base_url} unreachable ({e!r}); start it "
                                   f"with servers/launch.sh") from e
            if not ids:
                raise RuntimeError(f"[vlm] server {self.base_url} serves no model")
            if self.model_id is None:
                if len(ids) > 1:
                    raise RuntimeError(f"[vlm] server serves {ids}; set vlm.model explicitly")
                self.model_id = ids[0]
            elif self.model_id not in ids:
                raise RuntimeError(f"[vlm] server {self.base_url} does not serve {self.model_id!r} "
                                   f"(it serves {ids})")
            self._checked = True
            print(f"[vlm] server backend: {self.base_url} model={self.model_id} "
                  f"max_parallel={self.max_parallel}", flush=True)

    def unload(self):
        return None      # the model is the server's

    def ask(self, image_paths: list, text: str, max_new_tokens: int | None = None,
            temperature: float | None = None, top_p: float = 0.95, seed: int | None = None) -> str:
        """One completion over N images and a text prompt; greedy unless `temperature` is given."""
        self.ensure_loaded()
        content = [{"type": "image_url", "image_url": {"url": _data_uri(p, self.max_image_side)}}
                   for p in image_paths]
        content.append({"type": "text", "text": text})
        payload = {"model": self.model_id,
                   "messages": [{"role": "user", "content": content}],
                   "max_tokens": max_new_tokens or self.max_new_tokens,
                   "temperature": float(temperature) if temperature else 0.0,
                   "chat_template_kwargs": {"enable_thinking": False}}
        if temperature:
            payload["top_p"] = top_p
        if seed is not None:
            payload["seed"] = int(seed)
        body = json.dumps(payload).encode()
        for attempt in range(len(self.RETRY_SLEEPS) + 1):
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/v1/chat/completions", method="POST", data=body,
                    headers={"Content-Type": "application/json"})
                t0 = time.monotonic()
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    d = json.loads(r.read())
                usage_log.record(self.usage_tag, d.get("usage"), model=self.model_id,
                                 n_images=len(image_paths), latency_s=time.monotonic() - t0,
                                 finish_reason=(d.get("choices") or [{}])[0].get("finish_reason"))
                return (d["choices"][0]["message"]["content"] or "").strip()
            except Exception as e:  # noqa: BLE001
                if attempt >= len(self.RETRY_SLEEPS):
                    raise RuntimeError(
                        f"[vlm] server call failed after {attempt + 1} attempts: {e!r}") from e
                print(f"[vlm] server call failed ({e!r}); retry "
                      f"{attempt + 1}/{len(self.RETRY_SLEEPS)} in {self.RETRY_SLEEPS[attempt]}s",
                      flush=True)
                time.sleep(self.RETRY_SLEEPS[attempt])


def _data_uri(path, max_side: int = 0) -> str:
    """The image as a base64 data URI, downscaled (LANCZOS, JPEG q92) only if it exceeds
    `max_side`; otherwise its bytes are sent unchanged."""
    p = Path(path)
    if max_side:
        with Image.open(p) as im:
            if max(im.size) > max_side:
                s = max_side / max(im.size)
                small = im.convert("RGB").resize(
                    (max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
                buf = io.BytesIO()
                small.save(buf, format="JPEG", quality=SERVER_SEND_QUALITY)
                return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


class NoInstrument:
    """The engine of a task with no VLM question (classification): nothing to load or call, and no
    instrument tag for rho_R to match."""
    max_parallel = 1
    instrument_tag = None

    def ensure_loaded(self):
        return None

    def unload(self):
        return None


def make_vlm_engine(cfg: dict, usage_tag: str = "vlm") -> VLMServerEngine:
    """The run's instrument, from the config's `vlm:` block (url null = servers.llm_url)."""
    v = cfg["vlm"]
    return VLMServerEngine(v.get("url") or cfg["servers"]["llm_url"], v.get("model"),
                           int(v.get("max_new_tokens", 400)),
                           max_parallel=int(v.get("max_parallel") or 8),
                           timeout=float(v.get("timeout_s") or 90),
                           max_image_side=int(v.get("max_image_side") or SERVER_MAX_IMAGE_SIDE),
                           usage_tag=usage_tag)


# ---------------------------------------------------------------- the instrument prompt
_CHOOSE_ONE = ("For each, choose EXACTLY ONE of the listed options and use its exact value (the "
               "part before the colon) in your answer -- not the description after the colon.")


def _framing(class_name: str, framing: str) -> list[str]:
    if framing == "box":
        return [
            f"Look at this image, which shows a scene containing a {class_name}.",
            f"Image 1 is the full scene. Image 2 is a zoomed-in crop of the region containing that "
            f"{class_name}, for a closer look. Use both when answering. Answer about the "
            f"{class_name} shown in Image 2's crop.",
            "Answer ALL of the following questions about it. " + _CHOOSE_ONE,
        ]
    if framing == "image":
        return [
            f"Look at this photograph, which contains at least one {class_name}.",
            f"Answer about the {class_name} content of this scene AS A WHOLE. If the scene contains "
            f"several, answer for them collectively -- describe what is true of them taken together, "
            f"and if they genuinely differ from one another, choose the option that fits the largest "
            f"or most prominent of them.",
            "Answer ALL of the following questions. " + _CHOOSE_ONE,
        ]
    raise ValueError(f"[vlm] unknown framing {framing!r} (box | image)")


def _build_instrument_prompt(class_name: str, framing: str = "box") -> str:
    lines = _framing(class_name, framing)
    if spec.VLM_MULTI_KEYS:
        lines.append("A question marked SELECT ALL THAT APPLY is the one exception: answer it "
                     "with a JSON array of exact values instead of a single one.")
    lines.append("")
    schema_keys = []
    for i, key in enumerate(spec.VLM_KEYS, 1):
        q = spec.VLM_AXES[key]
        lines.append(f"{i}. {q['question']}")
        for value, label in q["choices"]:
            lines.append(f'   - {json.dumps(value)}: {label}')
        schema_keys.append(key)
        ft = q.get("free_text_key")
        if ft:                              # the model names what it saw when it answers "other"
            lines.append(f'   If and only if you answer {json.dumps("other")} here, also set '
                         f'{json.dumps(ft)} to a short free-text phrase naming what it actually '
                         f'is. Otherwise set {json.dumps(ft)} to an empty string.')
            schema_keys.append(ft)
        lines.append("")
    for i, key in enumerate(spec.VLM_MULTI_KEYS, len(spec.VLM_KEYS) + 1):
        q = spec.VLM_MULTI_AXES[key]
        lines.append(f"{i}. SELECT ALL THAT APPLY. {q['question']} Answer as a JSON array of "
                     f"exact values (the part before the colon in each option) -- not the "
                     f"description after the colon. Use an empty array [] if none apply.")
        for value, label in q["choices"]:
            lines.append(f'   - {json.dumps(value)}: {label}')
        schema_keys.append(key)
        lines.append("")
    schema = ", ".join(f'"{k}": [<value>, ...]' if k in spec.VLM_MULTI_KEYS else f'"{k}": <value>'
                       for k in schema_keys)
    suffix = ", arrays for the multi-select questions" if spec.VLM_MULTI_KEYS else ""
    lines.append(f"Respond with STRICT JSON only, no other text, with exactly these keys "
                 f"(strings quoted{suffix}):")
    lines.append("{" + schema + "}")
    return "\n".join(lines)


CLASS_NAME = ""
FRAMING = ""
INSTRUMENT_PROMPT = ""


def configure_instrument(class_name: str, framing: str = "box") -> str:
    """Build the instrument prompt for the run's class and the task's framing (after
    axes.configure). Call once."""
    global CLASS_NAME, FRAMING, INSTRUMENT_PROMPT
    CLASS_NAME, FRAMING = class_name, framing
    # a task with no VLM instrument (classification) has no framing and no prompt
    INSTRUMENT_PROMPT = _build_instrument_prompt(class_name, framing) if framing else ""
    return INSTRUMENT_PROMPT


def parse_vlm_json(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0), strict=False)
    except json.JSONDecodeError:
        return None


def _coerce(val, key) -> str | None:
    allowed = {c[0] for c in spec.VLM_AXES[key]["choices"]}
    return val if val in allowed else None


def _coerce_multi(val, key) -> list:
    """A multi-select answer filtered to its closed choice set (duplicates and stray values dropped;
    anything but a list is no answer)."""
    allowed = {c[0] for c in spec.VLM_MULTI_AXES[key]["choices"]}
    if not isinstance(val, list):
        return []
    seen, out = set(), []
    for v in val:
        if v in allowed and v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_crop(image_path, box_xyxy, out_path, pad_frac: float = CROP_PAD_FRAC) -> Path:
    """Padded crop of a box: pad by `pad_frac` of the box's own size, upscale (LANCZOS) so the
    long side is at least 512, JPEG q95. Reused if it exists."""
    out_path = Path(out_path)
    if out_path.exists():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        W, H = im.size
        x0, y0, x1, y1 = [float(v) for v in box_xyxy]
        w, h = x1 - x0, y1 - y0
        px, py = w * pad_frac, h * pad_frac
        crop = im.crop((max(0, int(x0 - px)), max(0, int(y0 - py)),
                        min(W, int(x1 + px)), min(H, int(y1 + py))))
        if max(crop.size) < CROP_MIN_SIDE and min(crop.size) > 0:
            s = CROP_MIN_SIDE / max(crop.size)
            crop = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))),
                               Image.LANCZOS)
        crop.save(out_path, quality=CROP_QUALITY)
    return out_path


def measure_box(engine, cache_dir: Path, image_path, box_xyxy, crop_path) -> dict:
    """The VLM answers for one box ({axis: value or None}), cached. A cached entry with no answer
    at all is asked again rather than trusted; an unparseable answer gets one strict retry."""
    if not INSTRUMENT_PROMPT:
        raise RuntimeError("[vlm] configure_instrument() has not run")
    crop = make_crop(image_path, box_xyxy, crop_path)
    key = hashlib.sha256(
        f"v4inst|{engine.instrument_tag}|{INSTRUMENT_PROMPT}|{_sha256_file(image_path)}|"
        f"{_sha256_file(crop)}".encode()).hexdigest()
    cpath = Path(cache_dir) / key[:2] / f"{key}.json"
    if cpath.exists():
        try:
            cached = json.load(open(cpath))["answers"]
            if any(v is not None for v in cached.values()):
                return cached
        except Exception:  # noqa: BLE001 - an unreadable cache entry is re-measured
            pass
    raw = engine.ask([image_path, crop], INSTRUMENT_PROMPT)
    obj = parse_vlm_json(raw)
    if obj is None:
        raw2 = engine.ask([image_path, crop], INSTRUMENT_PROMPT + STRICT_RETRY_SUFFIX,
                          max_new_tokens=max(600, engine.max_new_tokens))
        obj2 = parse_vlm_json(raw2)
        raw, obj = (raw2, obj2) if obj2 is not None else (f"{raw}\n--- strict retry ---\n{raw2}", {})
    answers = {k: _coerce(obj.get(k), k) for k in spec.VLM_KEYS}
    for k in spec.VLM_KEYS:
        ft = spec.VLM_AXES[k].get("free_text_key")
        if ft and answers.get(k) == "other":
            txt = obj.get(ft)
            if isinstance(txt, str) and txt.strip():
                answers[ft] = txt.strip()[:200]
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps({"model": engine.model_id, "instrument_tag": engine.instrument_tag,
                                 "raw": raw, "answers": answers}))
    return answers


def measure_image(engine, cache_dir: Path, image_path) -> dict:
    """The VLM answers for one image, asked about its whole scene with the plain photograph only
    ({axis: value or None}, multi-select axes as lists), cached on (instrument tag | instrument
    prompt | image sha). As `measure_box`: a cached entry with no answer at all is asked again, an
    unparseable answer gets one strict retry."""
    if not INSTRUMENT_PROMPT:
        raise RuntimeError("[vlm] configure_instrument() has not run")
    key = hashlib.sha256(
        f"s1inst|{engine.instrument_tag}|{INSTRUMENT_PROMPT}|"
        f"{_sha256_file(image_path)}".encode()).hexdigest()
    cpath = Path(cache_dir) / key[:2] / f"{key}.json"
    if cpath.exists():
        try:
            cached = json.load(open(cpath))["answers"]
            if any(v is not None for v in cached.values()):
                return cached
        except Exception:  # noqa: BLE001 - an unreadable cache entry is re-measured
            pass
    imgs = [image_path]
    raw = engine.ask(imgs, INSTRUMENT_PROMPT)
    obj = parse_vlm_json(raw)
    if obj is None:
        raw2 = engine.ask(imgs, INSTRUMENT_PROMPT + STRICT_RETRY_SUFFIX,
                          max_new_tokens=max(600, engine.max_new_tokens))
        obj2 = parse_vlm_json(raw2)
        raw, obj = (raw2, obj2) if obj2 is not None else (f"{raw}\n--- strict retry ---\n{raw2}", {})
    answers = {k: _coerce(obj.get(k), k) for k in spec.VLM_KEYS}
    answers.update({k: _coerce_multi(obj.get(k), k) for k in spec.VLM_MULTI_KEYS})
    for k in spec.VLM_KEYS:
        ft = spec.VLM_AXES[k].get("free_text_key")
        if ft and answers.get(k) == "other":
            txt = obj.get(ft)
            if isinstance(txt, str) and txt.strip():
                answers[ft] = txt.strip()[:200]
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps({"model": engine.model_id, "instrument_tag": engine.instrument_tag,
                                 "raw": raw, "answers": answers}))
    return answers


def measure_images(engine, cache_dir: Path, items: list, progress_every: int = 0,
                   label: str = "vlm") -> list:
    """`measure_image` over image paths, up to the engine's `max_parallel` at a time, returned in
    order. Exceptions propagate."""
    n = getattr(engine, "max_parallel", 1)
    engine.ensure_loaded()

    def one(i, path):
        out = measure_image(engine, cache_dir, path)
        if progress_every and (i + 1) % progress_every == 0:
            print(f"[{label}] {i + 1}/{len(items)} images", flush=True)
        return out

    if n <= 1 or len(items) <= 1:
        return [one(i, p) for i, p in enumerate(items)]
    with ThreadPoolExecutor(max_workers=min(n, len(items))) as pool:
        return list(pool.map(lambda a: one(*a), list(enumerate(items))))


def measure_boxes(engine, cache_dir: Path, items: list, progress_every: int = 0,
                  label: str = "vlm") -> list:
    """`measure_box` over (image_path, box_xyxy, crop_path) triples, up to the engine's
    `max_parallel` at a time, returned in order. Exceptions propagate."""
    n = getattr(engine, "max_parallel", 1)
    engine.ensure_loaded()

    def one(i, it):
        out = measure_box(engine, cache_dir, it[0], it[1], it[2])
        if progress_every and (i + 1) % progress_every == 0:
            print(f"[{label}] {i + 1}/{len(items)} boxes", flush=True)
        return out

    if n <= 1 or len(items) <= 1:
        return [one(i, it) for i, it in enumerate(items)]
    with ThreadPoolExecutor(max_workers=min(n, len(items))) as pool:
        return list(pool.map(lambda p: one(*p), list(enumerate(items))))
