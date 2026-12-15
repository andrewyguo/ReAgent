"""WriteScenes: the scene writer (generate_stage task 1, `1_prompts/`).

The previous iteration's feedback F_{t-1} becomes an action only here. The local Qwen server
authors `prompts.n_scenes` scenes in batches of `prompts.batch_size`, each batch one call built from
ordered sections (role, this batch, the image agent's scene feedback, the feedback, the writing
guide, class-specific instructions, a rotating slice of exemplars, the output format). Every call is
on disk byte for byte, both directions:

    batch_NN.prompt.md      the payload sent
    batch_NN.params.yaml    endpoint, model, sampling, the section index, the exemplars shown
    batch_NN[.attemptK].response.txt   each completion
    batch_NN.result.yaml    finish_reason, usage and what parsed, per attempt

A batch that does not parse is resent, then skipped. Python owns only the arithmetic: the model's
weights are normalized to the image quota (PromptSet.normalize_weights). With factorized prompts
the scenes are then mixed with this iteration's capture styles (prompts/styles.py); the result is
`prompts.yaml`, the texts FLUX is sent. `scenes.yaml` keeps the scenes as authored, for the
diagnosis agent.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from ..backends.qwen import LLMClient
from ..rundir import now_utc
from .diversity import write_prompt_diversity
from . import allocation
from .prompt_set import PromptSet
from .styles import generate_styles, mix_styles, style_context_block

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "prompt"


def task_assets(task: str) -> Path:
    """A task's writing guides, `exemplars/` and `additional_instructions/`
    (assets/prompt/<task>/); the style examples are shared (assets/prompt/style_examples.yaml)."""
    return ASSETS / task

_PLACEHOLDER = re.compile(r"`?\[TARGET\]`?")

COLD_START = (
    "This is iteration 1. There is no trained model to diagnose yet, so there is no feedback to "
    "act on. Follow the prompt-writing guidelines below and aim for broad, realistic coverage of "
    "the scenes and placements this class actually appears in."
)
FEEDBACK_HEADING = "HIGH-LEVEL GUIDANCE FOR THIS ITERATION"


def _substitute(path: Path, cls_display: str) -> str:
    """A guide file with `<!-- ... -->` notes stripped and every `[TARGET]` replaced by the class
    name (the model never sees the placeholder, so it cannot copy it into a prompt)."""
    text = re.sub(r"<!--.*?-->", "", path.read_text(), flags=re.S)
    out = _PLACEHOLDER.sub(cls_display, text.strip())
    if re.search(r"\[\s*targets?\s*\]", out, re.I):
        raise RuntimeError(
            f"[plan] {path} still contains an unsubstituted [TARGET]-style placeholder after "
            f"substitution — spell it exactly `[TARGET]` so it is replaced, or the literal token "
            f"reaches FLUX in the prompt text")
    return out


def load_guidelines(cls_display: str, filename: str, task: str = "detection",
                    classes: list | None = None) -> str:
    """The writing guide `assets/prompt/<task>/<filename>` (class-agnostic). A multi-class task's
    guide names its classes with `[CLASS_LIST]`, replaced by the class names."""
    if Path(filename).name != filename:
        raise ValueError(f"[plan] prompts.guide must be a file name in assets/prompt/{task}/: "
                         f"{filename!r}")
    path = task_assets(task) / filename
    if not path.exists():
        raise FileNotFoundError(f"[plan] no writing guide at {path}")
    out = _substitute(path, cls_display)
    if classes is not None and "[CLASS_LIST]" in out:
        out = out.replace("[CLASS_LIST]", ", ".join(c.replace("_", " ") for c in classes))
    return out


def load_additional_instructions(cls_display: str, filename: str | None,
                                 task: str = "detection") -> str:
    """Class-specific rules (`assets/prompt/<task>/additional_instructions/<filename>`), e.g. a
    class's look-alikes; "" when the class has none, which drops the section."""
    if not filename:
        return ""
    path = task_assets(task) / "additional_instructions" / filename
    if not path.exists():
        return ""
    return _substitute(path, cls_display)


def load_prompt_exemplars(cls_display: str, filename: str | None,
                          task: str = "detection") -> list[str]:
    """The `- ` items under `## Exemplars` in `assets/prompt/<task>/exemplars/<filename>`: whole
    prompts from earlier runs whose images were good, with their capture style stripped. Everything
    above the heading is notes for people and never sent. Each batch is shown a rotating slice."""
    if not filename:
        return []
    exemplars_file = task_assets(task) / "exemplars" / filename
    if not exemplars_file.exists():
        return []
    txt = re.sub(r"<!--.*?-->", "", exemplars_file.read_text(), flags=re.S)
    m = re.search(r"^##\s+Exemplars\s*$", txt, re.M)
    if not m:
        return []
    out, cur = [], None
    for line in txt[m.end():].splitlines():
        if re.match(r"^-\s+\S", line):                       # new entry
            if cur:
                out.append(" ".join(cur.split()))
            cur = line.lstrip("- ").strip()
        elif cur is not None and line.strip() and line.startswith((" ", "\t")):
            cur += " " + line.strip()                        # indented continuation
        elif cur is not None and not line.strip():
            out.append(" ".join(cur.split()))                # blank line closes an entry
            cur = None
    if cur:
        out.append(" ".join(cur.split()))
    return [_PLACEHOLDER.sub(cls_display, e) for e in out if e]


def render_task(sections: list[tuple[str, str]]) -> str:
    """[(heading, body)] -> the payload: both what is sent and what is written to disk. A section
    with an empty body is left out, heading and all."""
    return "\n\n".join(f"# {h}\n\n{b.strip()}" for h, b in sections if b and b.strip()) + "\n"


def batch_sections(cls_display: str, n_images: int, k: int, feedback: str, guidelines: str,
                   batch_i: int, n_batches: int, exemplars: list[str] | None = None,
                   image_feedback: str = "", additional_instructions: str = "",
                   style_context: str = "", plain_format: bool = False) -> list[tuple[str, str]]:
    """The ordered sections of one batch's request. `style_context` is non-empty only with unified
    prompts: the writer then also writes each scene's capture style. `plain_format`
    (`prompts.plain_output_format`, the No FB minimal arm) leaves the writing rules out of the
    output format's text slot (word count, named clutter, the target last), keeping only the YAML
    contract."""
    ex_body = ""
    if exemplars:
        listed = "\n".join(f"  - {e}" for e in exemplars)
        reuse = "Do NOT reuse their locations — every one is already spent. "
        shape = (f"Match their STRUCTURE and their register: a scene named first, its clutter "
                 f"enumerated, and the {cls_display} last in a clause that actively demotes it — "
                 f"where it sits, what covers part of it, how little of the frame it takes.\n")
        style_line = (
            f"ALSO write in ONE capture-style description — camera, light level and colour, sensor "
            f"and compression artifacts, focus — informed by the capture-style guidance below. Vary "
            f"it scene to scene rather than repeating the same look.\n" if style_context else
            f"Do NOT add camera, grain, resolution or photo-quality wording: their capture-style "
            f"prefix was removed on purpose and is re-applied in a later step.\n")
        ex_body = (
            f"Real prompts from earlier runs, hand-picked because the images they generated were "
            f"the kind this loop needs. {shape}"
            f"Write MORE named clutter than they do.\n"
            f"{reuse}{style_line}\n{listed}")
    style_ask = (" naming a capture style (camera, light, sensor artifacts) informed by the "
                 "guidance above," if style_context else "")
    text_slot = (f"<one complete self-contained text-to-image prompt for an image containing the "
                 f"{cls_display}{',' + style_ask.rstrip(',') if style_context else ''}>" if plain_format else
                 f"<one complete self-contained prompt, 70-120 WORDS, naming 8-14 non-target objects "
                 f"each with a state or spatial relation:{style_ask} the scene and its named clutter "
                 f"first, the {cls_display}'s placement last as one short clause>")
    return [
        ("YOUR ROLE",
         f"You are the prompt-creation stage of a synthetic-data loop that trains a "
         f"'{cls_display}' detector. Every prompt you write is sent to a text-to-image model, and "
         f"the images it returns are annotated and used as training data."),
        ("THIS BATCH",
         f"This iteration will generate {n_images} training images in total. You are writing "
         f"BATCH {batch_i} OF {n_batches}: author exactly {k} prompts in this batch."),
        ("WHAT THE DETECTOR ACTUALLY FAILED ON LAST ITERATION", image_feedback),
        (FEEDBACK_HEADING,
         feedback.strip() if feedback and feedback.strip() else COLD_START),
        ("CAPTURE STYLE FOR THIS ITERATION", style_context),
        ("PROMPT-WRITING GUIDELINES", guidelines),
        ("ADDITIONAL INSTRUCTIONS FOR THIS CLASS", additional_instructions),
        ("PROMPTS FROM EARLIER RUNS THAT PRODUCED GOOD TRAINING IMAGES", ex_body),
        ("OUTPUT FORMAT",
         f"Respond with STRICT YAML and nothing else — no prose before or after, no code fence. "
         f"Exactly this shape:\n\n"
         f"reasoning: |\n"
         f"  <2-5 sentences: how you allocated weight across this batch and which part of the "
         f"guidance each push answers>\n"
         f"prompts:\n"
         f"  - weight: <integer, relative number of images to draw from this prompt>\n"
         f"    text: >-\n"
         f"      {text_slot}\n"
         f"  - weight: <integer>\n"
         f"    text: >-\n"
         f"      <...>\n\n"
         f"Write exactly {k} entries. Do not add an `id` field — ids are assigned downstream. "
         f"Begin your answer with `reasoning: |`."),
    ]


def _extract_yaml(raw: str):
    """(reasoning, [{weight, text}]) from the model's answer. Tolerates a ```yaml fence, trailing
    prose, a dangling last line and an unindented `reasoning:` body; (None, []) if nothing usable."""
    txt = (raw or "").strip()
    m = re.search(r"```(?:ya?ml)?\s*(.*?)```", txt, re.DOTALL)
    if m:
        txt = m.group(1).strip()
    if "reasoning:" in txt:
        txt = txt[txt.index("reasoning:"):]
    from_prompts = txt[txt.index("prompts:"):] if "prompts:" in txt else txt
    for candidate in (txt, txt.rsplit("\n", 1)[0],          # 2nd: drop a dangling last line
                      from_prompts, from_prompts.rsplit("\n", 1)[0]):
        try:
            d = yaml.safe_load(candidate)
        except yaml.YAMLError:
            continue
        if not isinstance(d, dict):
            continue
        out = []
        for e in (d.get("prompts") or []):
            if isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"].strip():
                out.append({"weight": e.get("weight", 1), "text": " ".join(e["text"].split()),
                            **({"class": str(e["class"]).strip()} if e.get("class") else {})})
        if out:
            return (d.get("reasoning") or "").strip(), out
    return None, []


def write_feedback_in(run, it: int, feedback: str) -> None:
    """Archive the feedback this iteration was given into `generate_stage/inputs/feedback_in.md`.
    The scene writer takes the same string from memory; the diagnosis agent can read this file."""
    src = (f"iter_{it - 1}/diagnosis_stage/outputs/diagnosis.json['feedback']" if it > 1
           else "(none — iteration 1)")
    body = feedback.strip() if feedback and feedback.strip() else COLD_START
    run.feedback_in_path(it).write_text(
        f"<!-- ARCHIVAL COPY of what iter_{it} prompt authoring was given; source: {src}. The "
        f"authoring calls took the same string from memory, not from this file. -->\n\n"
        f"# Feedback into iteration {it}\n\n{body}\n")


def write_scenes(run, it: int, ps: PromptSet) -> None:
    """`scenes.yaml`: the authored scenes, before the style mix multiplies them."""
    out = run.scenes_path(it)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(
        {"iter": it, "quota": ps.quota, "n_scenes": len(ps.entries), "reasoning": ps.reasoning,
         "scenes": ps.entries},
        sort_keys=False, width=100, allow_unicode=True, default_flow_style=False))


def _call_seed(base: int | None, it: int, batch: int, attempt: int) -> int | None:
    """The sampler seed of one call (base + iter*1000 + batch*10 + attempt), or None = unseeded."""
    if base is None:
        return None
    return int(base) + it * 1000 + batch * 10 + attempt


def construct_prompts(run, it: int, feedback: str, n_images: int) -> PromptSet:
    """ConstructPrompts for iteration `it`: write (or resume) `1_prompts/prompts.yaml`."""
    path = run.prompt_set_path(it)
    write_feedback_in(run, it, feedback)
    if path.exists():
        ps = PromptSet.load(path)
        print(f"[plan] iter {it}: prompts.yaml exists ({len(ps)} prompts) -> reuse", flush=True)
        return ps

    pcfg = run.cfg["prompts"]
    task_dir = run.gen_task_dir(it, 1)
    task_dir.mkdir(parents=True, exist_ok=True)
    client = LLMClient(run.llm_url, run.llm_model, timeout=pcfg["timeout_s"],
                       usage_tag="prompt_authoring")
    h = client.health()
    if h.get("status") != "ok":
        raise RuntimeError(f"[plan] local LLM server unreachable at {run.llm_url}: {h}")
    print(f"[plan] iter {it}: LLM server ok — {h['models']} (max_model_len={h['max_model_len']})",
          flush=True)

    multi = run.task.multi_class
    classes = run.classes if multi else None
    gfile = pcfg["guide"]
    guidelines = load_guidelines(run.display, gfile, run.task.name, classes=classes)
    efile = pcfg.get("exemplars")
    caps = load_prompt_exemplars(run.display, efile, run.task.name)
    n_ex = int(pcfg.get("exemplars_per_batch", 4))
    afile = pcfg.get("additional_instructions")
    additional_instructions = load_additional_instructions(run.display, afile, run.task.name)
    print(f"[plan] iter {it}: guide {gfile} ({len(guidelines)} chars), {len(caps)} exemplars, "
          f"additional instructions {afile or 'none'}", flush=True)
    n_target, k = int(pcfg["n_scenes"]), int(pcfg["batch_size"])
    n_batches = max(1, -(-n_target // k))
    seed_base = pcfg.get("seed")        # None = unseeded, as in the paper

    image_feedback = ""
    if run.feedback_image and it > 1:
        prev_img = run.read_json(run.image_diagnosis_path(it - 1), {}) or {}
        image_feedback = (prev_img.get("scene_feedback") or "").strip()

    if multi:
        adec = allocation.decide(run, it, client, classes, n_images, feedback, task_dir, seed_base,
                                 _call_seed, render_task)
        budgets, prev_recalls = adec["allocation"], adec["prev_recall"]
        slots = allocation.allocate_slots(classes, budgets, n_target)
        print("[allocation] iter %d: source=%s floor=%d | %s" % (
            it, adec["source"], adec["floor"],
            ", ".join(f"{c}={budgets[c]}img/{slots[c]}slot"
                      + (f"(r={prev_recalls[c]:.2f})" if c in prev_recalls else "")
                      for c in classes)), flush=True)
        assignment = allocation.class_assignment(classes, slots, seed_base, it)

    style_context = ""
    if not run.factorized_prompts:
        try:
            prev_style = run.read_json(run.style_diagnosis_path(it - 1), {}) if it > 1 else None
            style_image_feedback = ""
            if run.feedback_image and it > 1:
                style_image_feedback = ((run.read_json(run.image_diagnosis_path(it - 1), {}) or {})
                                        .get("style_feedback") or "").strip()
            style_context = style_context_block(run, it, prev_style, style_image_feedback)
        except Exception as e:  # noqa: BLE001 - author without a style steer rather than stop
            print(f"[plan] iter {it}: style context raised {e!r} — authoring without a capture-"
                  f"style steer this iteration.", flush=True)

    written, reasonings, batch_log = [], [], []
    for bi in range(1, n_batches + 1):
        want = min(k, n_target - len(written))
        if want <= 0:
            break
        start = ((it - 1) * n_batches + (bi - 1)) * n_ex
        ex = ([caps[(start + j) % len(caps)] for j in range(min(n_ex, len(caps)))]
              if caps else [])
        if multi:
            assigned = assignment[len(written):len(written) + want]
            sections = run.task.text.scene_sections(
                run.display, n_images, want, feedback, guidelines, bi, n_batches, exemplars=ex,
                image_feedback=image_feedback, style_context=style_context,
                plain_format=bool(pcfg.get("plain_output_format", False)),
                assigned_classes=assigned, class_budgets=budgets)
        else:
            sections = batch_sections(run.display, n_images, want, feedback, guidelines, bi,
                                      n_batches, exemplars=ex, image_feedback=image_feedback,
                                      additional_instructions=additional_instructions,
                                      style_context=style_context,
                                      plain_format=bool(pcfg.get("plain_output_format", False)))
        task = render_task(sections)

        stem = f"batch_{bi:02d}"
        (task_dir / f"{stem}.prompt.md").write_text(task)
        (task_dir / f"{stem}.params.yaml").write_text(yaml.safe_dump({
            "iter": it, "batch": bi, "of": n_batches, "prompts_requested": want,
            "guidelines_file": gfile,
            "exemplars_file": efile,
            "additional_instructions_file": afile,
            "endpoint": f"{run.llm_url.rstrip('/')}/v1/chat/completions",
            "model": run.llm_model,
            "temperature": float(pcfg["temperature"]), "top_p": float(pcfg["top_p"]),
            "max_tokens": int(pcfg["max_tokens"]),
            "seed": _call_seed(seed_base, it, bi, 1), "seed_base": seed_base,
            "chat_template_kwargs": {"enable_thinking": False},
            "system": None,
            "prompt_file": f"{stem}.prompt.md", "prompt_chars": len(task),
            "sections": [{"heading": hd, "chars": len(bd.strip())}
                         for hd, bd in sections if bd and bd.strip()],
            "exemplars_shown": ex,
        }, sort_keys=False, width=100, allow_unicode=True))

        got, got_cls, attempts_log = [], [], []
        best = None          # multi-class: (slots filled, pairs, reasoning) of the best attempt
        for attempt in range(1 + int(pcfg["max_retries"])):
            suffix = "" if attempt == 0 else f".attempt{attempt + 1}"
            seed = _call_seed(seed_base, it, bi, attempt + 1)
            try:
                res = client.chat(task, max_tokens=int(pcfg["max_tokens"]),
                                  temperature=float(pcfg["temperature"]),
                                  top_p=float(pcfg["top_p"]), seed=seed)
            except Exception as e:  # noqa: BLE001 - a failed call is an attempt, then a retry
                print(f"[plan] iter {it} batch {bi} attempt {attempt + 1}: request failed ({e})",
                      flush=True)
                attempts_log.append({"attempt": attempt + 1, "seed": seed,
                                     "error": repr(e)[:300], "parsed": 0})
                continue
            (task_dir / f"{stem}{suffix}.response.txt").write_text(res["text"] or "")
            reasoning, entries = _extract_yaml(res["text"])
            attempts_log.append({
                "attempt": attempt + 1, "seed": seed, "finish_reason": res["finish_reason"],
                "usage": res.get("usage", {}), "response_chars": len(res["text"] or ""),
                "response_file": f"{stem}{suffix}.response.txt",
                "parsed": len(entries),
                "reasoning_recovered": bool(reasoning)})
            if entries:
                if res["finish_reason"] == "length":         # the last entry is cut off
                    entries = entries[:-1]
                    attempts_log[-1]["dropped_trailing_entry"] = True
                    print(f"[plan] iter {it} batch {bi}: hit max_tokens, dropped trailing entry",
                          flush=True)
                if not multi:
                    got = entries
                    if reasoning:
                        reasonings.append(f"[batch {bi}] {reasoning}")
                    break
                # multi-class: each answer to the slot of the class it names; a batch that leaves
                # slots unfilled is resent with the next seed, and the best-filled attempt is kept
                pairs, mode, used_idx = allocation.slot_entries(entries, assigned)
                attempts_log[-1].update({"slot_mode": mode, "slots_filled": len(pairs)})
                if len(entries) != want or used_idx != list(range(len(pairs))) or len(pairs) < want:
                    print(f"[plan] iter {it} batch {bi} attempt {attempt + 1}: model returned "
                          f"{len(entries)} entries for {want} slots — {len(pairs)} slots filled "
                          f"({mode}), {len(entries) - len(pairs)} entries dropped", flush=True)
                    attempts_log[-1]["dropped_overflow"] = len(entries) - len(pairs)
                if best is None or len(pairs) > best[0]:
                    best = (len(pairs), pairs, reasoning)
                if len(pairs) >= want or attempt == int(pcfg["max_retries"]):
                    break
                print(f"[plan] iter {it} batch {bi} attempt {attempt + 1}: {want - len(pairs)} "
                      f"slot(s) unfilled — retrying with the next seed", flush=True)
                continue
            print(f"[plan] iter {it} batch {bi} attempt {attempt + 1}: unparseable "
                  f"(finish={res['finish_reason']}, {len(res['text'])} chars)", flush=True)

        if multi and best is not None:
            _, pairs, reasoning = best
            got, got_cls = [e for _, e in pairs], [c for c, _ in pairs]
            if reasoning:
                reasonings.append(f"[batch {bi}] {reasoning}")
            rest = list(assigned)               # unfilled slots roll into the next batch
            for c in got_cls:
                rest.remove(c)
            assignment[len(written):len(written) + want] = got_cls + rest

        ids = []
        for j, e in enumerate(got):
            e["id"] = f"p{len(written) + 1:03d}"
            if multi:
                e["cls"] = got_cls[j] if j < len(got_cls) else None
                try:
                    e["weight"] = max(1, int(round(float(e.get("weight", 1)))))
                except (TypeError, ValueError):
                    e["weight"] = 1
            e.pop("class", None)
            ids.append(e["id"])
            written.append(e)
        (task_dir / f"{stem}.result.yaml").write_text(yaml.safe_dump({
            "iter": it, "batch": bi, "of": n_batches,
            "prompts_requested": want, "prompts_accepted": len(got),
            "scene_ids": ids, "ok": bool(got), "attempts": attempts_log,
        }, sort_keys=False, width=100, allow_unicode=True))
        batch_log.append({"batch": bi, "requested": want, "accepted": len(got),
                          "attempts": len(attempts_log), "ok": bool(got)})
        if not got:
            print(f"[plan] iter {it} batch {bi}: FAILED after retries — skipping this batch",
                  flush=True)
            continue
        print(f"[plan] iter {it}: batch {bi}/{n_batches} -> {len(got)} prompts "
              f"({len(written)}/{n_target} total)", flush=True)

    if not written:
        raise RuntimeError(f"[plan] iter {it}: every batch failed — no prompts authored")

    if multi:
        allocation.rescale_to_budgets(written, budgets)
        ps = PromptSet([{"id": e["id"], "weight": e["weight"], "text": e["text"], "cls": e.get("cls")}
                        for e in written],
                       reasoning="\n\n".join(reasonings), iter=it, quota=n_images)
        norm = ps.normalize_weights(n_images)
        allocation.assert_class_balance(ps.entries, budgets, n_images, it,
                                        weight_sum_raw=norm["before"])
    else:
        ps = PromptSet([{"id": e["id"], "weight": e["weight"], "text": e["text"]} for e in written],
                       reasoning="\n\n".join(reasonings), iter=it, quota=n_images)
        norm = ps.normalize_weights(n_images)
        write_scenes(run, it, ps)
    if not run.factorized_prompts:
        sty = {"n_scenes": len(ps.entries), "n_prompts": len(ps.entries),
               "n_skipped": 0, "n_images": n_images,
               "styles_per_scene": {}, "distribution": {}, "source": "unified_prompt_generation"}
    else:
        gen_styles = None
        try:
            prev_style = run.read_json(run.style_diagnosis_path(it - 1)) if it > 1 else None
            prev_achieved = ((run.read_yaml(run.gen_task_dir(it - 1, 1) / "planning.yaml", {})
                              or {}).get("style_distribution") or {}) if it > 1 else {}
            gen_styles = generate_styles(run, it, prev_style, prev_achieved)
        except Exception as e:  # noqa: BLE001 - fall back to the hand-maintained styles
            print(f"[style] iter {it}: style writing raised {e!r} — using the "
                  f"hand-maintained style file.", flush=True)
        ps.entries, sty = mix_styles(ps.entries, seed=f"{run.seed_key}|iter{it}", styles=gen_styles)
        sty["source"] = "generated" if gen_styles else "style_examples.yaml"
    ps.planner = {"written_at": now_utc(), "model": run.llm_model,
                  "n_batches_ok": sum(1 for b in batch_log if b["ok"]), "n_batches": n_batches,
                  "weight_sum_raw": norm["before"], "weight_sum_normalized": norm["after"],
                  "n_exemplars": len(caps), "styles": sty}
    ps.save(path)

    planning = {"iter": it, "written_at": now_utc(), "model": run.llm_model,
                "n_images_requested": n_images}
    if multi:
        per_class = {}
        for e in written:
            if e.get("cls"):
                per_class[e["cls"]] = per_class.get(e["cls"], 0) + 1
        planning["allocation"] = {
            "source": adec["source"], "floor": adec["floor"], "reasoning": adec["reasoning"],
            "n_attempts": len(adec["attempts"]),
            "per_class": {c: {"prev_recall": prev_recalls.get(c), "images": budgets[c],
                              "slots": slots[c], "scenes_authored": per_class.get(c, 0),
                              "cum_kept": adec["cum_kept"].get(c),
                              "prev_agreement": adec["prev_agreement"].get(c)}
                          for c in classes}}
    (task_dir / "planning.yaml").write_text(yaml.safe_dump({
        **planning,
        "scenes_requested": n_target, "scenes_authored": len(written),
        "batches": batch_log,
        "weight_sum_raw": norm["before"], "weight_sum_normalized": norm["after"],
        "styles_applied": True,
        "styles_source": sty.get("source", "style_examples.yaml"),
        "n_prompts_after_styles": len(ps), "n_scenes": ps.n_scenes,
        "style_distribution": sty.get("distribution", {}),
        "styles_per_scene": sty.get("styles_per_scene", {}),
        "exemplars_available": len(caps), "exemplars_per_batch": n_ex,
        "show_written_gists": False,
        "image_feedback_chars": len(image_feedback),
        "temperature": float(pcfg["temperature"]),
    }, sort_keys=False, width=100, allow_unicode=True))

    try:
        write_prompt_diversity(task_dir)
    except Exception as e:  # noqa: BLE001 - descriptive statistics only
        print(f"[plan] iter {it}: diversity stats skipped ({e!r})", flush=True)

    print(f"[plan] iter {it}: wrote {len(ps)} prompts from {sty['n_scenes']} scenes -> {path} "
          f"(weights {norm['before']} -> {norm['after']} = {n_images}; "
          f"{len(sty['distribution'])} styles over {sty['n_images']} images, "
          f"{(sty['styles_per_scene'] or {}).get('mean')} per scene)", flush=True)
    return ps
