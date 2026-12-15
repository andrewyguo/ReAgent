"""GroundingDINO, the detection annotator.

One GroundingDINO pass on the full image; if it finds nothing, the four 60% corner tiles (tile
recovery); if still nothing, the image rotated 90 degrees both ways (rotation recovery). Boxes are
then filtered by area and capped in number. The text query is `annotator.text` or "<class name>.";
phrases after the first ("helicopter . airplane") are negatives: a box whose matched phrase names
only a negative is dropped. An image with no box gets no label and is not trained on.

GroundingDINO runs in a worker process by default, so its GPU memory is returned when it is
unloaded between generation and training.
"""
from __future__ import annotations

import gc

from PIL import Image

from ...models import pretrained

TILE_FRAC = 0.6
NMS_IOU = 0.5
MAX_SPAWNS = 5


class _InProcessDetector:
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
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[detect] loading {self.repo_id} on {self._device} ...", flush=True)
        source, kw = pretrained(self.repo_id, self.revision)
        self._proc = AutoProcessor.from_pretrained(source, **kw)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            source, **kw).to(self._device).eval()

    def unload(self):
        if self._model is None:
            return
        import torch
        self._model = None
        self._proc = None
        gc.collect()
        torch.cuda.empty_cache()

    def run(self, image: Image.Image, text: str, box_thr: float, text_thr: float):
        """One forward pass: (boxes xyxy px, scores, matched phrases)."""
        self.ensure_loaded()
        import torch
        W, H = image.size
        inputs = self._proc(images=image, text=text, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        det = self._proc.post_process_grounded_object_detection(
            outputs, inputs["input_ids"], threshold=box_thr, text_threshold=text_thr,
            target_sizes=[(H, W)])[0]
        labels = det.get("text_labels") or det.get("labels") or [""] * len(det["boxes"])
        return det["boxes"].tolist(), det["scores"].tolist(), list(labels)


def _norm_words(s: str) -> set:
    return {w for w in "".join(c if c.isalnum() or c.isspace() else " " for c in s.lower()).split()}


def _keep_target(boxes, scores, labels, target_words, neg_word_sets):
    """Drop a box only when its matched phrase contains a negative word and no target word."""
    kept = []
    for box, sc, lab in zip(boxes, scores, labels):
        if not neg_word_sets:
            kept.append((box, sc))
            continue
        lw = _norm_words(lab or "")
        if len(lw & target_words) > 0 or max((len(lw & nw) for nw in neg_word_sets), default=0) == 0:
            kept.append((box, sc))
    return kept


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua > 0 else 0.0


def _nms(cands, iou_thr=NMS_IOU):
    """[(x0, y0, x1, y1, score)] -> greedy NMS, highest score first."""
    out = []
    for c in sorted(cands, key=lambda t: -t[4]):
        if all(_iou(c[:4], s[:4]) < iou_thr for s in out):
            out.append(c)
    return out


def rotate_box_from_ccw(box, orig_w: int, orig_h: int):
    """A box found in the 90-degree counter-clockwise frame, in the original frame."""
    a0, b0, a1, b1 = box
    return (orig_w - b1, a0, orig_w - b0, a1)


def rotate_box_from_cw(box, orig_w: int, orig_h: int):
    """A box found in the 90-degree clockwise frame, in the original frame."""
    a0, b0, a1, b1 = box
    return (b0, orig_h - a1, b1, orig_h - a0)


def _annotate_in_process(det, image_path, cfg: dict, cls_display: str) -> dict:
    """Annotate one image: {"boxes": [{"xyxy", "score"}], "recovery": None|"tile"|"rotation",
    "reject_reason": None|str}."""
    text = (cfg.get("text") or f"{cls_display}.").lower()
    phrases = [p.strip() for p in text.split(".") if p.strip()]
    target_words = _norm_words(phrases[0]) if phrases else set()
    neg_word_sets = [_norm_words(p) for p in phrases[1:]]
    box_thr, text_thr = cfg["box_thr"], cfg["text_thr"]
    image = Image.open(image_path).convert("RGB")
    W, H = image.size
    boxes, scores, labels = det.run(image, text, box_thr, text_thr)
    kept = [(b[0], b[1], b[2], b[3], s)
            for b, s in _keep_target(boxes, scores, labels, target_words, neg_word_sets)]
    recovery = None
    if not kept and cfg.get("tile_recovery"):
        tw, th = int(W * TILE_FRAC), int(H * TILE_FRAC)
        cands = []
        for ox, oy in [(0, 0), (W - tw, 0), (0, H - th), (W - tw, H - th)]:
            tile = image.crop((ox, oy, ox + tw, oy + th))
            tb, ts, tl = det.run(tile, text, box_thr, text_thr)
            for b, s in _keep_target(tb, ts, tl, target_words, neg_word_sets):
                cands.append((b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy, s))
        kept = _nms(cands)
        if kept:
            recovery = "tile"
    if not kept and cfg.get("rotation_recovery"):
        cands = []
        for op, mapper in [(Image.ROTATE_90, rotate_box_from_ccw),
                           (Image.ROTATE_270, rotate_box_from_cw)]:
            rot = image.transpose(op)
            rb, rs, rl = det.run(rot, text, box_thr, text_thr)
            for b, s in _keep_target(rb, rs, rl, target_words, neg_word_sets):
                x0, y0, x1, y1 = mapper(b, W, H)
                cands.append((x0, y0, x1, y1, s))
        kept = _nms(cands)
        if kept:
            recovery = "rotation"
    out = []
    for x0, y0, x1, y1, s in kept:
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(W), x1), min(float(H), y1)
        af = max(0.0, (x1 - x0) * (y1 - y0)) / max(1.0, W * H)
        if cfg["min_area"] <= af <= cfg["max_area"]:
            out.append({"xyxy": [round(v, 1) for v in (x0, y0, x1, y1)], "score": round(s, 3)})
    out = sorted(out, key=lambda b: -b["score"])[: cfg["max_boxes"]]
    if not out:
        reason = "no_detection" if not kept else "all_boxes_filtered(area)"
        return {"boxes": [], "recovery": recovery, "reject_reason": reason}
    return {"boxes": out, "recovery": recovery, "reject_reason": None}


def _worker_main(conn, repo_id: str, revision: str | None) -> None:
    """The worker process: loads GroundingDINO once in its own CUDA context, then serves requests.
    Every reply is tagged, so a crash cannot look like a clean "no boxes" result."""
    det = None
    try:
        det = _InProcessDetector(repo_id, revision)
        det.ensure_loaded()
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
            conn.send(("ok", _annotate_in_process(det, image_path, cfg, cls_display)))
        except BaseException as e:  # noqa: BLE001
            conn.send(("err", f"{type(e).__name__}: {e}"))
    if det is not None:
        det.unload()


class Detector:
    """GroundingDINO in a worker process (or in this process with `in_process=True`). `unload()`
    ends the worker, which frees its GPU memory. A worker problem raises; it never turns into an
    empty box list."""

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
                self._local = _InProcessDetector(self.repo_id, self.revision)
            self._local.ensure_loaded()
            return
        if self._child is not None and self._child.is_alive():
            return
        if self._spawns >= MAX_SPAWNS:
            raise RuntimeError(f"[detect] annotator worker (re)spawned {self._spawns} times in one "
                               f"iteration; it keeps dying, stopping")
        self._spawns += 1
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        self._child = ctx.Process(target=_worker_main, args=(child_conn, self.repo_id, self.revision),
                                  name="gd-annotator", daemon=True)
        try:
            self._child.start()
        except Exception as e:
            parent_conn.close()
            child_conn.close()
            self._child = None
            raise RuntimeError(f"[detect] could not start the annotator worker: {e!r}") from e
        child_conn.close()
        self._conn = parent_conn
        try:
            tag, payload = self._conn.recv()
        except EOFError as e:
            code = self._child.exitcode
            self.unload()
            raise RuntimeError(f"[detect] annotator worker died before it was ready "
                               f"(exitcode={code})") from e
        if tag != "ready":
            self.unload()
            raise RuntimeError(f"[detect] annotator worker failed to load: {payload}")
        print(f"[detect] annotator worker pid={self._child.pid} ready", flush=True)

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
            raise RuntimeError(f"[detect] annotator worker died mid-request on {image_path} "
                               f"(alive={alive})") from e
        if tag != "ok":
            raise RuntimeError(f"[detect] annotator worker error on {image_path}: {payload}")
        return payload


def annotate_image(det, image_path, cfg: dict, cls_display: str) -> dict:
    fn = getattr(det, "annotate", None)
    if callable(fn):
        return fn(image_path, cfg, cls_display)
    return _annotate_in_process(det, image_path, cfg, cls_display)
