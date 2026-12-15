"""Task 3 (GENERATE): plan rows -> FLUX -> annotate -> measure -> record, until `n_images`
candidates are annotated or the plan's rows run out.

`n_images` counts ANNOTATED images: a candidate the annotator rejects (no label) consumes its row
like a FLUX failure does, and the next weighted row replaces it. A task whose paper harness counted
generated candidates instead (classification: `counts_generated`) stops at `n_images` candidates. FLUX requests run
`flux.max_parallel` at a time; measurement (the task adapter's `measure`: the VLM instrument on
every box, or on the image) runs concurrently on its own executor, so the instrument's time hides
behind generation. A candidate's record.yaml is
written last, once it is fully measured: that is what a resume reads as "done", and an interrupted
candidate is regenerated from the same (prompt, seed) row.
"""
from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from . import records as recmod
from .flux import wait_flux_healthy
from .records import OUTCOME_ANNOTATED, OUTCOME_UNANNOTATABLE, ImageRecord

RAW_QUALITY = 95


def save_raw(src_path, dest: Path) -> Path:
    """The generated image as JPEG q95 (the pixels the annotator sees are the pixels trained on)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        im.convert("RGB").save(dest, quality=RAW_QUALITY)
    Path(src_path).unlink(missing_ok=True)
    return dest


def _reap(pending: list) -> list:
    """Drop finished measurement tasks, re-raising the first failure."""
    for t in [t for t in pending if t.done()]:
        t.result()
    return [t for t in pending if not t.done()]


async def generate_and_measure(run, it: int, plan, annotator, vlm_engine, flux_client, loop,
                               done: dict) -> tuple[dict, dict]:
    """({cand_id: ImageRecord}, stats), including the records already on disk (`done`)."""
    cfg = run.cfg
    task = run.task
    run.cand_dir(it).mkdir(parents=True, exist_ok=True)
    run.crops_dir(it).mkdir(parents=True, exist_ok=True)
    records = dict(done)
    inflight = deque()
    vlm_slots = max(1, int(getattr(vlm_engine, "max_parallel", 1)))
    vlm_exec = ThreadPoolExecutor(max_workers=vlm_slots,
                                  thread_name_prefix="vlm") if vlm_slots > 1 else None
    pending = []
    overflow_rows, failures = [], 0
    n_ok = sum(1 for r in done.values() if r.data.get("outcome") == OUTCOME_ANNOTATED)

    def _submit(row: dict):
        return loop.run_in_executor(
            None, lambda: flux_client.generate(row["prompt"], seed=row["seed"],
                                               width=row["width"], height=row["height"],
                                               steps=cfg["flux"]["steps"],
                                               guidance=cfg["flux"]["guidance"]))

    def _count() -> int:
        return len(records) if task.counts_generated else n_ok

    async def _measure_and_save(rec, row, raw_path, ann, cdir):
        analysis, n_vlm = await loop.run_in_executor(
            vlm_exec, lambda: task.measure(run, vlm_engine, it, row["cand_id"], str(raw_path), ann))
        rec.set("analysis", analysis)
        if n_vlm is not None:
            rec.set("vlm_calls", n_vlm)
        task.write_label(cdir, raw_path, ann, analysis)
        rec.set("outcome", OUTCOME_ANNOTATED)
        rec.save()                          # last: its presence marks the candidate complete

    next_idx = 0
    try:
        while _count() < plan.n_images and next_idx < plan.max_rows:
            pending = _reap(pending)
            while len(pending) > 4 * vlm_slots:
                await pending[0]
                pending = _reap(pending)
            while (len(inflight) < cfg["flux"]["max_parallel"]
                   and next_idx < plan.max_rows
                   and _count() + len(inflight) < plan.n_images):
                row = plan.row(next_idx)
                next_idx += 1
                if row["cand_id"] in records:
                    continue                # measured on a previous invocation
                if row["overflow"]:
                    overflow_rows.append(row)
                inflight.append((row, _submit(row)))
            if not inflight:
                print(f"[genloop] iter {it}: plan exhausted at {n_ok}/{plan.n_images} annotated "
                      f"({len(records)} attempted) — stopping.", flush=True)
                break
            row, fut = inflight.popleft()
            try:
                result = await fut
            except Exception as e:  # noqa: BLE001 - a failed request consumes its row
                failures += 1
                print(f"[genloop] generate failed for {row['cand_id']}: {e}", flush=True)
                if not await wait_flux_healthy(flux_client, cfg["flux"]["health_wait_minutes"]):
                    print("[genloop] FLUX did not recover; stopping generation.", flush=True)
                    break
                continue
            cdir = run.candidate_dir(it, row["cand_id"])
            raw_path = save_raw(result.image_path, cdir / recmod.RAW_NAME)

            rec = ImageRecord(row["cand_id"], it, row, dir=cdir).add_image("raw", raw_path)
            rec.write_prompt()
            ann = await loop.run_in_executor(None, lambda: task.annotate(annotator, raw_path, run, row))
            rec.set("annotation", task.annotation_record(ann))
            if task.accepted(ann):
                n_ok += 1
                args = (rec, row, raw_path, ann, cdir)
                if vlm_exec is None:
                    await _measure_and_save(*args)
                else:
                    pending.append(asyncio.create_task(_measure_and_save(*args)))
            else:
                if task.measures_rejected:
                    analysis, n_vlm = await loop.run_in_executor(
                        None, lambda: task.measure(run, vlm_engine, it, row["cand_id"], str(raw_path), ann))
                    rec.set("analysis", analysis)
                    if n_vlm is not None:
                        rec.set("vlm_calls", n_vlm)
                rec.set("outcome", OUTCOME_UNANNOTATABLE)
                rec.set("outcome_reason", f"annotation: {ann['reject_reason']}")
                rec.save()
            records[row["cand_id"]] = rec
            if len(records) % 50 == 0:
                print(f"[genloop] iter {it}: {n_ok}/{plan.n_images} annotated "
                      f"({len(records)} attempted, {failures} generation failures, "
                      f"{len(pending)} measurements in flight)", flush=True)
        for _, fut in inflight:
            fut.cancel()
        pending = _reap(pending)
        if pending:
            await asyncio.gather(*pending)
    finally:
        for _, fut in inflight:
            fut.cancel()
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if vlm_exec is not None:
            vlm_exec.shutdown(wait=False, cancel_futures=True)
    return records, {"generation_failures": failures, "rows_consumed": next_idx,
                     "overflow_rows": overflow_rows}
