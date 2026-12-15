"""The teacher, classification's annotator: a frozen DINOv3-B and a linear probe trained on the fold's
real val images (`analysis/fold_<NNNN>/teacher_probe.pt`: {W, b, classes}).

An image is resized so its short side is 288 px and center-cropped to 256 px, DINOv3-B (bf16) gives
its CLS feature (the pooler output), and the probe (fp32) gives one score per class; their softmax
is the teacher's belief. The teacher's top class IS the training label: a generated image whose top
class is not the prompted one is kept under the teacher's class. classification/__init__.py decides
when an image gets no label (the prompted class outside the teacher's top 5, or a top score below
`annotator.min_conf`).

The teacher runs in a worker process by default, so its GPU memory is returned when it is unloaded
between generation and training, and a worker failure raises rather than becoming a label.
"""
from __future__ import annotations

import gc

from ...models import pretrained

MAX_SPAWNS = 5
CROP, RESIZE = 256, 288


class _InProcessTeacher:
    def __init__(self, repo_id: str, revision: str | None, classes: list, probe_path: str):
        self.repo_id = repo_id
        self.revision = revision
        self.classes = list(classes)
        self.probe_path = str(probe_path)
        self._model = None
        self._proc = None
        self._probe = None
        self._device = None

    def ensure_loaded(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoProcessor
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[teacher] loading {self.repo_id} + probe {self.probe_path} on {self._device} "
              f"({len(self.classes)} classes) ...", flush=True)
        source, kw = pretrained(self.repo_id, self.revision)
        self._model = AutoModel.from_pretrained(source, dtype=torch.bfloat16,
                                                **kw).to(self._device).eval()
        proc = AutoProcessor.from_pretrained(source, **kw)
        self._proc = getattr(proc, "image_processor", proc)
        p = torch.load(self.probe_path, map_location="cpu")
        if list(p["classes"]) != list(self.classes):
            raise RuntimeError(f"[teacher] the probe {self.probe_path} was trained on another class "
                               f"list than this dataset's classes.json")
        head = torch.nn.Linear(p["W"].shape[1], p["W"].shape[0])
        head.weight.data, head.bias.data = p["W"], p["b"]
        self._probe = head.to(self._device).eval()
        self._crop, self._resize = int(p.get("crop", CROP)), int(p.get("resize", RESIZE))

    def unload(self):
        if self._model is None:
            return
        import torch
        self._model = self._proc = self._probe = None
        gc.collect()
        torch.cuda.empty_cache()

    def run(self, image_paths: list) -> list:
        """[(top class index, its probability, the top-5 class indices)] per image."""
        self.ensure_loaded()
        import torch
        import torchvision.transforms.functional as TF
        from PIL import Image
        proc_ims = []
        for p in image_paths:
            im = Image.open(p).convert("RGB")
            w, h = im.size
            s = self._resize / min(w, h)
            im = im.resize((round(w * s), round(h * s)))
            proc_ims.append(TF.center_crop(im, self._crop))
        with torch.no_grad():
            ii = self._proc(images=proc_ims, return_tensors="pt", do_resize=False,
                            do_center_crop=False).to(self._device)
            pv = ii["pixel_values"].to(torch.bfloat16)
            if hasattr(self._model, "get_image_features"):
                g = self._model.get_image_features(pixel_values=pv)
                g = g if hasattr(g, "norm") else g.pooler_output
            else:
                out = self._model(pixel_values=pv)
                g = out.pooler_output if getattr(out, "pooler_output", None) is not None \
                    else out.last_hidden_state[:, 0]
            probs = torch.softmax(self._probe(g.float()), dim=-1).cpu()
        return [(int(p.argmax()), float(p.max()),
                 [int(j) for j in torch.topk(p, min(5, p.numel())).indices]) for p in probs]


def _annotate_in_process(tch, image_paths: list, prompted_classes: list) -> list:
    """One dict per image: {label_idx, label_name, conf, top5, prompted_class, agrees_with_prompt,
    prompted_in_top5}."""
    out = []
    cls_idx = {c: i for i, c in enumerate(tch.classes)}
    for (idx, conf, top5), prompted in zip(tch.run(image_paths), prompted_classes):
        name = tch.classes[idx]
        pi = cls_idx.get(prompted) if prompted else None
        out.append({"label_idx": idx, "label_name": name, "conf": round(conf, 4), "top5": top5,
                    "prompted_class": prompted,
                    "agrees_with_prompt": (name == prompted) if prompted else None,
                    "prompted_in_top5": (pi in top5) if pi is not None else None})
    return out


def _worker_main(conn, repo_id: str, revision: str | None, classes: list, probe_path: str) -> None:
    """The worker process: loads the teacher once in its own CUDA context, then serves requests.
    Every reply is tagged, so a crash cannot look like a label."""
    tch = None
    try:
        tch = _InProcessTeacher(repo_id, revision, classes, probe_path)
        tch.ensure_loaded()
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
        image_paths, prompted_classes = msg
        try:
            conn.send(("ok", _annotate_in_process(tch, image_paths, prompted_classes)))
        except BaseException as e:  # noqa: BLE001
            conn.send(("err", f"{type(e).__name__}: {e}"))
    if tch is not None:
        tch.unload()


class Teacher:
    """The teacher in a worker process (or in this process with `in_process=True`). `unload()` ends
    the worker, which frees its GPU memory."""

    def __init__(self, repo_id: str, revision: str | None, classes: list, probe_path,
                 in_process: bool = False):
        self.repo_id, self.revision = repo_id, revision
        self.classes, self.probe_path = list(classes), str(probe_path)
        self._child = self._conn = self._local = None
        self._subproc = not in_process
        self._spawns = 0

    def ensure_loaded(self):
        if not self._subproc:
            if self._local is None:
                self._local = _InProcessTeacher(self.repo_id, self.revision, self.classes,
                                                self.probe_path)
            self._local.ensure_loaded()
            return
        if self._child is not None and self._child.is_alive():
            return
        if self._spawns >= MAX_SPAWNS:
            raise RuntimeError(f"[teacher] worker (re)spawned {self._spawns} times in one "
                               f"iteration; it keeps dying, stopping")
        self._spawns += 1
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        self._child = ctx.Process(target=_worker_main,
                                  args=(child_conn, self.repo_id, self.revision, self.classes,
                                        self.probe_path),
                                  name="teacher", daemon=True)
        try:
            self._child.start()
        except Exception as e:
            parent_conn.close()
            child_conn.close()
            self._child = None
            raise RuntimeError(f"[teacher] could not start the worker: {e!r}") from e
        child_conn.close()
        self._conn = parent_conn
        try:
            tag, payload = self._conn.recv()
        except EOFError as e:
            code = self._child.exitcode
            self.unload()
            raise RuntimeError(f"[teacher] worker died before it was ready (exitcode={code})") from e
        if tag != "ready":
            self.unload()
            raise RuntimeError(f"[teacher] worker failed to load: {payload}")
        print(f"[teacher] worker pid={self._child.pid} ready", flush=True)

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
        self._child = self._conn = None
        self._spawns = 0

    def annotate_images(self, image_paths: list, prompted_classes: list) -> list:
        if not self._subproc:
            self.ensure_loaded()
            return _annotate_in_process(self._local, [str(p) for p in image_paths], prompted_classes)
        for _ in range(MAX_SPAWNS):
            self.ensure_loaded()
            try:
                self._conn.send(([str(p) for p in image_paths], list(prompted_classes)))
                tag, payload = self._conn.recv()
            except (EOFError, BrokenPipeError, OSError) as e:
                print(f"[teacher] worker lost ({e!r}); respawning", flush=True)
                self.unload()
                continue
            if tag == "ok":
                return payload
            raise RuntimeError(f"[teacher] worker error: {payload}")
        raise RuntimeError("[teacher] worker kept dying; stopping")
