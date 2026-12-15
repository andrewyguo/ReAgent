"""Per-class allocation for a task with several classes (classification): how many of the
iteration's images each class gets, and which class each prompt slot is written for. A task with
one class (detection, segmentation) never comes here.

    iteration 1, or ModelFeedback off   an even split, no call
    later iterations                    one Qwen call (`allocation.*`), shown each class's previous
                                        val recall, the images of it the pool has kept and last
                                        iteration's teacher agreement, plus the diagnosis feedback;
                                        its answer is normalized to sum exactly to the images, every
                                        class above a floor. Unparseable answers fall back to the
                                        even split. Every call is on disk, both directions:
                                        1_prompts/allocation.{prompt.md, params.yaml,
                                        [attemptK.]response.txt, result.yaml}

Then the scene writer's prompt slots are split over the classes in proportion (at least one each),
shuffled with the run's seed, and handed to the batches in order. A batch's answers are matched to
its slots by each answer's own `class:` (slot_entries); after the batches each class's weights are
rescaled to its share of the images, and assert_class_balance stops the run if a class ends far
from its allocation.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import yaml


def normalize_allocation(classes: list[str], raw: dict, n_images: int, floor: int) -> dict:
    """A raw per-class allocation integerized to sum exactly to `n_images`, every class at least
    `floor` (largest remainder); an all-zero allocation becomes the even split."""
    n = len(classes)
    if n == 0 or n_images < n * floor:
        raise ValueError(f"[allocation] n_images={n_images} cannot give {n} classes a floor of "
                         f"{floor} images each")
    vals = {c: max(0.0, float(raw.get(c, 0.0))) for c in classes}
    if sum(vals.values()) <= 0:
        vals = {c: 1.0 for c in classes}
    rest = n_images - n * floor
    exact = {c: vals[c] / sum(vals.values()) * rest for c in classes}
    counts = {c: floor + int(exact[c]) for c in classes}
    for c in sorted(classes, key=lambda c: -(exact[c] - int(exact[c])))[:n_images - sum(counts.values())]:
        counts[c] += 1
    return counts


def even_allocation(classes: list[str], n_images: int) -> dict:
    return normalize_allocation(classes, {c: 1.0 for c in classes}, n_images, floor=1)


def parse_allocation_reply(raw_text: str, classes: list[str]):
    """(reasoning, {class: images} | None, notes) from one answer. Tolerates a code fence and prose
    before `reasoning:`; unknown classes are ignored and non-numeric values count as missing."""
    notes = []
    txt = (raw_text or "").strip()
    m = re.search(r"```(?:ya?ml)?\s*(.*?)```", txt, re.DOTALL)
    if m:
        txt = m.group(1).strip()
    if "reasoning:" in txt:
        txt = txt[txt.index("reasoning:"):]
    from_alloc = txt[txt.index("allocation:"):] if "allocation:" in txt else txt
    for candidate in (txt, txt.rsplit("\n", 1)[0], from_alloc, from_alloc.rsplit("\n", 1)[0]):
        try:
            d = yaml.safe_load(candidate)
        except yaml.YAMLError:
            continue
        if not isinstance(d, dict) or not isinstance(d.get("allocation"), dict):
            continue
        alloc, extra = {}, []
        for k, v in d["allocation"].items():
            k = str(k).strip()
            if k not in classes:
                extra.append(k)
                continue
            try:
                alloc[k] = int(round(float(v)))
            except (TypeError, ValueError):
                notes.append(f"non-integer value for {k!r}: {v!r} — treated as missing")
        if extra:
            notes.append(f"unknown classes ignored: {extra}")
        if alloc:
            missing = [c for c in classes if c not in alloc]
            if missing:
                notes.append(f"classes missing from the reply (given the even share): {missing}")
            return (d.get("reasoning") or "").strip(), alloc, notes
    return None, None, notes


def allocation_sections(classes: list[str], n_images: int, prev_recall: dict, cum_kept: dict,
                        prev_agreement: dict, feedback: str, prev_iter: int) -> list[tuple[str, str]]:
    """The allocation call's payload sections (rendered like a scene-writer batch)."""
    rows = "\n".join(
        f"  {c}: prev_val_recall={prev_recall[c]:.2f}, cumulative_kept_images={cum_kept.get(c, 0)}, "
        f"teacher_agreement_last_iter="
        + (f"{prev_agreement[c]:.2f}" if c in prev_agreement else "n/a (no prompted images)")
        for c in classes)
    return [
        ("YOUR ROLE",
         "You are the image-allocation step of a synthetic-data loop that trains a fine-grained "
         "image classifier. Before any prompts are written this iteration, you decide how many "
         "of the iteration's training images each class receives."),
        ("THE DECISION",
         f"This iteration will generate {n_images} training images in total, split across the "
         f"{len(classes)} classes listed below. Decide each class's integer share. Default is an "
         f"even split — deviate only where the evidence says a class needs more or can yield "
         f"some. Every class must get at least a few images."),
        ("PER-CLASS EVIDENCE",
         f"For every class: its validation recall after iteration {prev_iter}, how many of its "
         f"images the training pool has kept so far (all past iterations), and the fraction of "
         f"last iteration's images prompted for it that the labelling teacher agreed were it.\n\n"
         + rows),
        ("DIAGNOSIS FEEDBACK FROM LAST ITERATION",
         feedback.strip() if feedback and feedback.strip() else
         "(the diagnosis agent left no feedback)"),
        ("OUTPUT FORMAT",
         "Respond with STRICT YAML and nothing else — no prose before or after, no code fence. "
         "Exactly this shape:\n\n"
         "reasoning: |\n"
         "  <2-5 sentences: why this split, tied to the evidence above>\n"
         "allocation:\n"
         + "\n".join(f"  {c}: <integer images>" for c in classes[:2])
         + "\n  <one line per class — every class in the list above, exact names>\n\n"
         f"The values should sum to {n_images}; they will be normalized if they do not. "
         "Begin your answer with `reasoning: |`."),
    ]


def _even(classes, n_images, source) -> dict:
    return {"allocation": even_allocation(classes, n_images), "source": source, "reasoning": "",
            "prev_recall": {}, "cum_kept": {}, "prev_agreement": {}, "floor": 1, "attempts": []}


def decide(run, it: int, client, classes: list[str], n_images: int, feedback: str,
           task_dir: Path, seed_base, call_seed, render_task) -> dict:
    """This iteration's per-class image counts: {allocation, source, reasoning, prev_recall,
    cum_kept, prev_agreement, floor, attempts}."""
    if it == 1:
        print("[allocation] iter 1: even split, no LLM call (no evidence yet)", flush=True)
        return _even(classes, n_images, "even_iter1")
    if not run.feedback_model:
        # the call's evidence includes per-class val recall, i.e. ModelFeedback
        print(f"[allocation] iter {it}: even split, no LLM call (ModelFeedback off)", flush=True)
        return _even(classes, n_images, "even_distonly")
    acfg = run.cfg["allocation"]
    n = len(classes)
    floor = max(1, n_images // (int(acfg["min_share_divisor"]) * n))
    prev_eval = run.read_json(run.eval_path(it - 1))
    if not prev_eval or not prev_eval.get("per_class"):
        raise RuntimeError(f"[allocation] iter {it}: no per_class block in {run.eval_path(it - 1)} "
                           f"— cannot build the allocation prompt")
    prev_recall = {}
    for c in classes:
        if c not in prev_eval["per_class"] or "recall" not in prev_eval["per_class"][c]:
            raise KeyError(f"[allocation] class {c!r} missing from the previous eval.json per_class")
        prev_recall[c] = float(prev_eval["per_class"][c]["recall"])
    cum_kept = {c: 0 for c in classes}
    for pi in [i for i in run.pool_iters(it) if i < it]:
        bm = run.read_json(run.batch_metrics_path(pi))
        if bm is None:
            raise RuntimeError(f"[allocation] iter {it}: pool iteration {pi} has no readable "
                               f"{run.batch_metrics_path(pi)} — cannot count kept images")
        for c, k in (bm.get("teacher_label_counts") or {}).items():
            if c in cum_kept:
                cum_kept[c] += int(k)
    bm_prev = run.read_json(run.batch_metrics_path(it - 1))
    if bm_prev is None:
        raise RuntimeError(f"[allocation] iter {it}: no readable {run.batch_metrics_path(it - 1)} "
                           f"— cannot report teacher agreement")
    prev_agreement = {c: float(v["agreement"])
                      for c, v in ((bm_prev.get("fidelity") or {}).get("per_class") or {}).items()
                      if c in classes and v.get("agreement") is not None}

    sections = allocation_sections(classes, n_images, prev_recall, cum_kept, prev_agreement,
                                   feedback, prev_iter=it - 1)
    task = render_task(sections)
    (task_dir / "allocation.prompt.md").write_text(task)
    (task_dir / "allocation.params.yaml").write_text(yaml.safe_dump({
        "iter": it, "call": "allocation", "n_images": n_images, "n_classes": n, "floor": floor,
        "endpoint": f"{run.llm_url.rstrip('/')}/v1/chat/completions",
        "model": run.llm_model,
        "temperature": float(acfg["temperature"]), "max_tokens": int(acfg["max_tokens"]),
        "seed": call_seed(seed_base, it, 0, 1), "seed_base": seed_base,
        "chat_template_kwargs": {"enable_thinking": False}, "system": None,
        "prompt_file": "allocation.prompt.md", "prompt_chars": len(task),
        "sections": [{"heading": hd, "chars": len(bd.strip())}
                     for hd, bd in sections if bd and bd.strip()],
    }, sort_keys=False, width=100, allow_unicode=True))

    reasoning, alloc, attempts_log = "", None, []
    for attempt in range(int(acfg["attempts"])):
        suffix = "" if attempt == 0 else f".attempt{attempt + 1}"
        seed = call_seed(seed_base, it, 0, attempt + 1)      # batch slot 0 is this call's
        try:
            res = client.chat(task, max_tokens=int(acfg["max_tokens"]),
                              temperature=float(acfg["temperature"]), seed=seed)
        except Exception as e:  # noqa: BLE001 - a failed call is an attempt
            print(f"[allocation] iter {it} attempt {attempt + 1}: request failed ({e})", flush=True)
            attempts_log.append({"attempt": attempt + 1, "seed": seed,
                                 "error": repr(e)[:300], "parsed": False})
            continue
        (task_dir / f"allocation{suffix}.response.txt").write_text(res["text"] or "")
        r, a, notes = parse_allocation_reply(res["text"], classes)
        attempts_log.append({
            "attempt": attempt + 1, "seed": seed, "finish_reason": res["finish_reason"],
            "usage": res.get("usage", {}), "response_chars": len(res["text"] or ""),
            "response_file": f"allocation{suffix}.response.txt",
            "parsed": a is not None, "notes": notes})
        for note in notes:
            print(f"[allocation] iter {it} attempt {attempt + 1}: {note}", flush=True)
        if a is not None:
            even_share = n_images / n
            raw = {c: float(a.get(c, even_share)) for c in classes}
            reasoning, alloc = (r or ""), normalize_allocation(classes, raw, n_images, floor)
            break
        print(f"[allocation] iter {it} attempt {attempt + 1}: unparseable "
              f"(finish={res['finish_reason']}, {len(res['text'] or '')} chars)", flush=True)

    source = "agent"
    if alloc is None:
        source = "allocation_fallback"
        alloc = even_allocation(classes, n_images)
        print(f"[allocation] iter {it}: every attempt failed — even split fallback", flush=True)
    (task_dir / "allocation.result.yaml").write_text(yaml.safe_dump({
        "iter": it, "call": "allocation", "source": source, "floor": floor,
        "n_images": n_images, "allocation": alloc,
        "reasoning": reasoning, "ok": source == "agent", "attempts": attempts_log,
    }, sort_keys=False, width=100, allow_unicode=True))
    return {"allocation": alloc, "source": source, "reasoning": reasoning,
            "prev_recall": prev_recall, "cum_kept": cum_kept,
            "prev_agreement": prev_agreement, "floor": floor, "attempts": attempts_log}


def allocate_slots(classes: list[str], budgets: dict, n_slots: int) -> dict:
    """Prompt slots per class, proportional to its images, at least one each, summing to `n_slots`."""
    if n_slots < len(classes):
        raise ValueError(f"[allocation] {n_slots} prompts < {len(classes)} classes: every class "
                         f"needs at least one prompt slot")
    total = sum(budgets.values())
    rest = n_slots - len(classes)
    exact = {c: budgets[c] / total * rest for c in classes}
    slots = {c: 1 + int(exact[c]) for c in classes}
    for c in sorted(classes, key=lambda c: -(exact[c] - int(exact[c])))[:n_slots - sum(slots.values())]:
        slots[c] += 1
    return slots


def class_assignment(classes: list[str], slots: dict, seed_base, it: int) -> list[str]:
    """Each class `slots[c]` times, shuffled with the run's seed so batches see a mix."""
    out = [c for c in classes for _ in range(slots[c])]
    random.Random(f"assign|{seed_base}|{it}").shuffle(out)
    return out


def _norm_cls(name) -> str:
    """Case-, underscore- and hyphen-insensitive class key."""
    return " ".join(str(name or "").replace("_", " ").replace("-", " ").split()).casefold()


def slot_entries(entries: list, assigned: list) -> tuple[list, str, list]:
    """One batch's answers paired with its slots: ([(slot class, entry)], mode, entry indices).

    `by_class` (any answer names a class): each slot, in order, takes the first unused answer whose
    own `class:` names the slot's class, so answers in another order, or two per class, still land
    on the class they describe; a slot nobody wrote for stays unfilled, unmatched answers are
    dropped. `positional` (no answer names a class): answer j fills slot j.

    The paper's runs paired by position only; when Qwen wrote two prompts for one class the rest
    shifted onto the wrong classes. Fixed on 2026-11-16, after the paper's runs; the release ships
    the fix."""
    want = len(assigned)
    if not any(isinstance(e, dict) and _norm_cls(e.get("class")) for e in entries):
        return ([(assigned[j], e) for j, e in enumerate(entries[:want])], "positional",
                list(range(min(want, len(entries)))))
    used, pairs, used_idx = set(), [], []
    for c in assigned:
        k = _norm_cls(c)
        j = next((i for i, e in enumerate(entries) if i not in used and isinstance(e, dict)
                  and _norm_cls(e.get("class")) == k), None)
        if j is not None:
            used.add(j)
            pairs.append((c, entries[j]))
            used_idx.append(j)
    return pairs, "by_class", used_idx


def rescale_to_budgets(written: list, budgets: dict) -> None:
    """Each class's scene weights rescaled to that class's share of the images, in place."""
    per_cls_total = {}
    for e in written:
        if e.get("cls"):
            per_cls_total[e["cls"]] = per_cls_total.get(e["cls"], 0) + max(1, int(e.get("weight", 1)))
    if not per_cls_total:
        return
    budget_written = sum(budgets[c] for c in per_cls_total)
    for e in written:
        if e.get("cls"):
            share = budgets[e["cls"]] / budget_written
            e["weight"] = share * max(1, int(e.get("weight", 1))) / per_cls_total[e["cls"]]


def assert_class_balance(entries: list, budgets: dict, n_images: int, it: int,
                         weight_sum_raw: int | None = None, lo_frac: float = 0.5,
                         hi_frac: float = 1.5) -> dict:
    """The realized images per class (after normalization), checked against the allocation: an
    image with no class, or a class outside [lo, hi] x its allocation, stops the run. The pool is
    cumulative, so a batch on the wrong classes would stay in it."""
    realized, n_prompts, orphan = {}, {}, 0
    for e in entries:
        c = e.get("cls")
        if c:
            realized[c] = realized.get(c, 0) + int(e["weight"])
            n_prompts[c] = n_prompts.get(c, 0) + 1
        else:
            orphan += int(e["weight"])
    if orphan:
        raise RuntimeError(f"[plan] iter {it}: {orphan} of {n_images} images belong to prompts with "
                           f"no class, so the batch's class balance is undefined "
                           f"(weight_sum_raw={weight_sum_raw})")
    for c in sorted(realized):
        n, want = realized[c], budgets.get(c)
        if not want:
            raise RuntimeError(f"[plan] iter {it}: class {c} got {n} images but is absent from "
                               f"the allocation")
        if want <= n_prompts[c]:
            continue
        lo, hi = lo_frac * want, hi_frac * want
        if not (lo <= n <= hi):
            raise RuntimeError(f"[plan] iter {it}: class {c} realized {n} images vs allocated "
                               f"{want} (allowed {lo:.0f}-{hi:.0f}); weight_sum_raw="
                               f"{weight_sum_raw}, realized={realized}")
    return realized
