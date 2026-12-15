"""SAM3, the segmentation annotator.

SAM3 is prompted with one text concept (`annotator.text`, default the class name) and returns one
binary mask for the whole frame, thresholded at `annotator.threshold`. That mask is the label. An
image gets no label (and is not trained on) when:
  - SAM3's presence score, its own "is this concept in the image" head, is below
    `annotator.min_presence`. This is the decision that matters: asked for an absent concept, SAM3
    still returns a confident, plausibly sized, wrong mask, so the mask cannot tell;
  - the mask is empty, or covers less than `min_area` or more than `max_area` of the frame.
There is no tile or rotation recovery (they recover boxes GroundingDINO missed; SAM3 answers for
every pixel in one pass), and one concept per prompt (nesting concepts does not OR them).

SAM3 runs in a worker process by default, so its GPU memory is returned when it is unloaded
between generation and training, and a worker failure raises: it never turns into an empty mask,
which would read as "concept absent".
"""
from __future__ import annotations

import gc
import io

import numpy as np
from PIL import Image

from ...models import pretrained

FG_VALUE = 255
DEFAULT_MIN_PRESENCE = 0.5
MAX_SPAWNS = 5


class _InProcessSegmenter:
    def __init__(self, repo_id: str, revision: str | None = None):
        self.repo_id = repo_id
        self.revision = revision
        self._proc = None
        self._model = None
        self._device = None

    def ensure_loaded(self):
        if self._model is not None:
            return
        import torch
        from transformers import Sam3Model, Sam3Processor
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[segment] loading {self.repo_id} on {self._device} ...", flush=True)
        source, kw = pretrained(self.repo_id, self.revision)
        self._proc = Sam3Processor.from_pretrained(source, **kw)
        self._model = Sam3Model.from_pretrained(source, **kw).to(self._device).eval()

    def unload(self):
        if self._model is None:
            return
        import torch
        self._model = None
        self._proc = None
        gc.collect()
        torch.cuda.empty_cache()

    def run(self, image: Image.Image, text: str, threshold: float) -> tuple[np.ndarray, float]:
        """One forward pass: (the 0/1 mask at the image's resolution, the presence score)."""
        self.ensure_loaded()
        import torch
        W, H = image.size
        inputs = self._proc(images=image, text=text, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        masks = self._proc.post_process_semantic_segmentation(
            outputs, target_sizes=[(H, W)], threshold=threshold)
        presence = float(torch.sigmoid(outputs.presence_logits.float()).flatten()[0].item())
        return masks[0].cpu().numpy().astype(np.uint8), presence


def encode_mask_png(mask: np.ndarray) -> bytes:
    """A 0/1 mask -> the label PNG's bytes (0 background, 255 the class)."""
    buf = io.BytesIO()
    Image.fromarray((mask.astype(np.uint8) > 0).astype(np.uint8) * FG_VALUE).save(buf, format="PNG")
    return buf.getvalue()


def decode_mask_png(data: bytes) -> np.ndarray:
    """The inverse of `encode_mask_png`: a 0/1 uint8 array."""
    return (np.array(Image.open(io.BytesIO(data))) > 0).astype(np.uint8)


def mask_components(mask: np.ndarray) -> tuple[int, list]:
    """(number of 8-connected components, [(area px, (x0, y0, x1, y1))] largest first)."""
    import cv2
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                            int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]),
                            int(stats[i, cv2.CC_STAT_AREA]))
        out.append((area, (x, y, x + w, y + h)))
    out.sort(key=lambda t: -t[0])
    return len(out), out


def _annotate_in_process(seg, image_path, cfg: dict, cls_display: str) -> dict:
    """Annotate one image: {"mask_png": bytes | None, "mask_frac", "n_components", "dominant_bbox",
    "dominant_frac", "presence", "reject_reason": None | str}; `mask_png` is None exactly when the
    image is rejected."""
    text = (cfg.get("text") or cls_display).strip().lower()
    threshold = float(cfg.get("threshold", 0.5))
    min_presence = float(cfg.get("min_presence", DEFAULT_MIN_PRESENCE))
    min_area = float(cfg.get("min_area", 0.0))
    max_area = float(cfg.get("max_area", 1.0))
    image = Image.open(image_path).convert("RGB")
    mask, presence = seg.run(image, text, threshold)
    frac = float(mask.sum()) / float(mask.size) if mask.size else 0.0

    def reject(reason):
        return {"mask_png": None, "mask_frac": round(frac, 6), "n_components": 0,
                "dominant_bbox": None, "dominant_frac": 0.0,
                "presence": round(presence, 6), "reject_reason": reason}

    if presence < min_presence:
        return reject(f"concept_absent(presence={presence:.4f}<{min_presence})")
    if frac <= 0.0:
        return reject("no_segmentation")
    if frac < min_area:
        return reject(f"mask_too_small({frac:.5f}<{min_area})")
    if frac > max_area:
        return reject(f"mask_too_large({frac:.5f}>{max_area})")
    n_comp, comps = mask_components(mask)
    dom_area, dom_bbox = comps[0]
    return {
        "mask_png": encode_mask_png(mask),
        "mask_frac": round(frac, 6),
        "n_components": n_comp,
        "dominant_bbox": [int(v) for v in dom_bbox],
        "dominant_frac": round(dom_area / float(mask.size), 6),
        "presence": round(presence, 6),
        "reject_reason": None,
    }


def _worker_main(conn, repo_id: str, revision: str | None) -> None:
    """The worker process: loads SAM3 once in its own CUDA context, then serves requests. Every
    reply is tagged, so a crash cannot look like a clean "no segmentation" result."""
    seg = None
    try:
        seg = _InProcessSegmenter(repo_id, revision)
        seg.ensure_loaded()
        conn.send(("ready", None))
    except BaseException as e:  # noqa: BLE001 - report, then exit
        conn.send(("fatal", f"{type(e).__name__}: {e}"))
        return
    while True:
        try:
            msg = conn.recv()
        except (EOFError, KeyboardInterrupt):
            break
        if msg is None:
            break
        image_path, cfg, cls_display = msg
        try:
            conn.send(("ok", _annotate_in_process(seg, image_path, cfg, cls_display)))
        except BaseException as e:  # noqa: BLE001
            conn.send(("err", f"{type(e).__name__}: {e}"))
    if seg is not None:
        seg.unload()


class Segmenter:
    """SAM3 in a worker process (or in this process with `in_process=True`). `unload()` ends the
    worker, which frees its GPU memory. A worker problem raises; it never turns into an empty
    mask."""

    def __init__(self, repo_id: str, revision: str | None = None, in_process: bool = False):
        self.repo_id = repo_id
        self.revision = revision
        self._child = None
        self._conn = None
        self._local = None
        self._subproc = not in_process
        self._spawns = 0

    def ensure_loaded(self):
        if not self._subproc:
            if self._local is None:
                self._local = _InProcessSegmenter(self.repo_id, self.revision)
            self._local.ensure_loaded()
            return
        if self._child is not None and self._child.is_alive():
            return
        if self._spawns >= MAX_SPAWNS:
            raise RuntimeError(f"[segment] annotator worker (re)spawned {self._spawns} times in one "
                               f"iteration; it keeps dying, stopping")
        self._spawns += 1
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        self._child = ctx.Process(target=_worker_main, args=(child_conn, self.repo_id, self.revision),
                                  name="sam3-annotator", daemon=True)
        try:
            self._child.start()
        except Exception as e:
            parent_conn.close()
            child_conn.close()
            self._child = None
            raise RuntimeError(f"[segment] could not start the annotator worker: {e!r}") from e
        child_conn.close()
        self._conn = parent_conn
        try:
            tag, payload = self._conn.recv()
        except EOFError as e:
            code = self._child.exitcode
            self.unload()
            raise RuntimeError(f"[segment] annotator worker died before it was ready "
                               f"(exitcode={code})") from e
        if tag != "ready":
            self.unload()
            raise RuntimeError(f"[segment] annotator worker failed to load: {payload}")
        print(f"[segment] annotator worker pid={self._child.pid} ready", flush=True)

    def unload(self):
        if not self._subproc:
            if self._local is not None:
                self._local.unload()
            return
        if self._child is None:
            return
        try:
            if self._conn is not None and self._child.is_alive():
                self._conn.send(None)
                self._child.join(timeout=20)
        except (BrokenPipeError, OSError):
            pass
        if self._child.is_alive():
            self._child.terminate()
            self._child.join(timeout=10)
        if self._child.is_alive():
            self._child.kill()
            self._child.join(timeout=10)
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
        self._child, self._conn = None, None
        self._spawns = 0
        gc.collect()

    def annotate(self, image_path, cfg: dict, cls_display: str) -> dict:
        if not self._subproc:
            self.ensure_loaded()
            return _annotate_in_process(self._local, image_path, cfg, cls_display)
        self.ensure_loaded()
        try:
            self._conn.send((str(image_path), cfg, cls_display))
            tag, payload = self._conn.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError) as e:
            alive = self._child.is_alive() if self._child else False
            self.unload()
            raise RuntimeError(f"[segment] annotator worker died mid-request on {image_path} "
                               f"(alive={alive})") from e
        if tag != "ok":
            raise RuntimeError(f"[segment] annotator worker error on {image_path}: {payload}")
        return payload


def annotate_image(seg, image_path, cfg: dict, cls_display: str) -> dict:
    fn = getattr(seg, "annotate", None)
    if callable(fn):
        return fn(image_path, cfg, cls_display)
    return _annotate_in_process(seg, image_path, cfg, cls_display)
