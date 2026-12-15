"""Diagnose (Algorithm 1): the diagnosis stage of one iteration, after training and its evaluation.

    1. the task's `evidence.strata_eval` has measured eval.json (ModelFeedback's evidence) before this stage runs
    2. the diagnosis agent (V_D): its task (sections.py) on Claude (backends/claude.py), Qwen
       (qwen_loop.py) or Codex (backends/codex.py); it must call submit_diagnosis, whose `feedback`
       is the next iteration's F_t. One retry with a reminder; if it still has not submitted, the
       previous iteration's feedback is carried forward and the file says so (`fallback: true`).
    3. the style agent: the task's metric by capture-style cell -> the cells the next style writer
       targets. On Claude (styles.backend: claude, the paper's classification runs) or Qwen (one
       guided-JSON call, the paper's detection and segmentation runs)
    4. the image agent (ImageFeedback): the worst real images (detection, segmentation; on Qwen: a
       vision pass per image, then one synthesis call) or the confusion-pair collages
       (classification; on Claude, which opens them with Read) -> scene and style feedback
The evidence of steps 1, 3 and 4 and the task-specific wording of every agent's task come from the
task package (reagent/tasks/<task>/evidence.py, text.py) and the standing prompts from
reagent/assets/diagnosis/.
Steps 3 and 4 run after the diagnosis agent and are shown its feedback; a failure in either is
printed and the iteration goes on without that channel. With `diagnosis.enabled: false` (the No FB
baseline) no agent runs and diagnosis.json records that.

`diagnosis.json` is the stage's resume marker; on a resume the style and image agents run if their
own files are missing.
"""
from __future__ import annotations

import asyncio
import json

from ..backends import codex as codex_backend
from ..backends.claude import MAX_TURNS, run_stage
from ..prompts.scenes import render_task
from . import agents as roster
from . import sections
from .evidence import examples_for, write_style_eval
from .qwen_loop import run_qwen_diagnosis_loop
from .tools import artifacts, bind
from .tools.image import submit_image_diagnosis_core
from .tools.style import MAX_PRIORITIES, submit_style_diagnosis_core

# Appended to a system prompt sent to Qwen's guided-JSON endpoint instead of a tool loop.
_QWEN_JSON_SUFFIX = (
    "\n\n## OUTPUT FORMAT (Qwen backend override)\n"
    "You are NOT calling a tool. Respond with ONLY the JSON object described above, matching the "
    "schema you were given, and nothing else -- no prose before or after it."
)


def skip_diagnosis_stage(run, it: int) -> dict:
    """The No FB baseline: eval.json is on disk, no agent runs; diagnosis.json says so."""
    if run.diagnosis_path(it).exists():
        return json.load(open(run.diagnosis_path(it)))
    run.diag_out_dir(it).mkdir(parents=True, exist_ok=True)
    stub = {"iter": it, "written_at": None, "feedback": "", "skipped": True,
            "memory_entry": {"addressed": "(diagnosis disabled)", "outcome": "(diagnosis disabled)",
                             "verdict": "no_effect", "strengths": "(diagnosis disabled)",
                             "next_focus": "(diagnosis disabled)"},
            "why": "SKIPPED: enable_diagnosis_agent=false (no-harness ablation) -- no diagnosis "
                   "agent ran this iteration."}
    run.diagnosis_path(it).write_text(json.dumps(stub, indent=2))
    return stub


# ---------------------------------------------------------------- the diagnosis agent
async def run_diagnosis_stage(run, it: int, eval_result: dict, val_ref: dict,
                              val_ap: float | None, heldout_ap: float | None,
                              history_rows: list) -> dict:
    bind(run)
    run.current_iter = it
    if run.diagnosis_path(it).exists():
        d = json.load(open(run.diagnosis_path(it)))
        if not run.style_diagnosis_path(it).exists():
            await run_style_stage(run, it, eval_result, d.get("feedback", ""))
        if run.feedback_image and not run.image_diagnosis_path(it).exists():
            await run_image_stage(run, it, eval_result, val_ref, d.get("feedback", ""))
        return d

    in_dir, out_dir = run.diag_in_dir(it), run.diag_out_dir(it)
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts.reset_reads(run)

    pool = run.load_pool_state()
    pool_metrics = run.read_json(run.pool_metrics_path(it), {}) or {}
    batch_metrics = run.read_json(run.batch_metrics_path(it), {}) or {}
    prompt_stats = run.read_json(run.gen_out_dir(it) / "prompt_stats.json", {}) or {}
    prev_eval = run.read_json(run.eval_path(it - 1)) if it > 1 else None
    prev = run.read_json(run.diagnosis_path(it - 1)) if it > 1 else None
    prev_feedback = (prev or {}).get("feedback", "")
    mem = (run.diagnosis_memory_path().read_text()
           if run.diagnosis_memory_path().exists() else "(empty — first iteration)")

    sections.link_read_surface(run, in_dir, it)
    (in_dir / "history.json").write_text(json.dumps({
        "iterations": history_rows, "pool_history": pool["history"],
        "accepted_iters": pool["accepted_iters"],
        f"accepted_val_{run.task.text.METRIC_KEY}": pool[f"accepted_val_{run.task.text.METRIC_KEY}"]},
        indent=2, default=str))

    secs = sections.build_sections(run, it, eval_result, val_ref, val_ap, heldout_ap, history_rows,
                                   pool, pool_metrics, batch_metrics, prompt_stats, prev_eval,
                                   prev_feedback, mem)
    task = render_task(secs)
    dcfg = run.cfg["diagnosis"]
    diag_prompt = roster.load_diagnosis_prompt(run.required_read, run.task.name,
                                               run.task.text.DIAGNOSIS_PROMPT_NEWLINE)
    sections.write_agent_inputs(run, in_dir, it, task, secs, diag_prompt)

    model, max_turns = dcfg.get("model"), int(dcfg.get("max_turns") or MAX_TURNS)
    backend = str(dcfg.get("backend") or "claude").lower()

    async def attempt(task_text: str, tag: str) -> dict:
        if backend == "qwen":
            return await run_qwen_diagnosis_loop(
                run, it, task_text, diag_prompt, dcfg, out_dir / f"qwen_transcript{tag}.json")
        if backend == "codex":
            return await codex_backend.run_codex_stage(
                run, it, "diagnosis_agent", task_text, system_prompt=diag_prompt,
                tools=roster.tool_objects("diagnosis_agent", run.task.artifact_catalogue),
                model=dcfg["codex_model"],
                effort=dcfg.get("codex_reasoning_effort"), max_turns=max_turns,
                server_name=roster.SERVER_NAME,
                events_path=out_dir / f"codex_events{tag}.jsonl",
                catalog_copy=out_dir / "codex_catalog.json")
        return await run_stage(run, it, "diagnosis_agent", task_text, max_turns=max_turns,
                               model=model, truncate_at=None, system_prompt=diag_prompt)

    res = await attempt(task, "")
    if not run.diagnosis_path(it).exists():
        # one retry, with its own payload file: inputs/ shows exactly what produced the diagnosis
        retry_task = task + "\n\n# REMINDER\n\nYou MUST call submit_diagnosis exactly once."
        (in_dir / "diagnosis_agent_data.retry.md").write_text(retry_task)
        res = await attempt(retry_task, ".retry")
    if backend == "claude" and model and res.get("model") and model not in str(res["model"]):
        print(f"[diagnosis] WARNING iter {it}: pinned model {model!r} but {res['model']!r} "
              f"answered.", flush=True)
    sections.write_read_log(run, out_dir, it)

    (out_dir / "agent_response.md").write_text(
        f"# diagnosis_agent — iteration {it}\n\n"
        f"backend: {backend} | model: {res.get('model')} | turns: {res.get('num_turns')} | "
        f"cost_usd: {res.get('total_cost_usd')} | duration_ms: {res.get('duration_ms')}"
        + (f" | sdk_error: {res['sdk_error']}" if res.get("sdk_error") else "")
        + (f"\n\ntokens: {json.dumps(res['usage'])} | codex: {res.get('codex_version')} | "
           f"attempts: {res.get('attempts')}" if backend == "codex" else "")
        + f"\n\n## FINAL TEXT\n\n{res.get('final_text') or '(none)'}\n\n"
        f"## TOOL CALLS\n\n```json\n"
        f"{json.dumps(res.get('tool_calls') or [], indent=2, default=str)}\n```\n")

    if not run.diagnosis_path(it).exists():
        # no feedback this iteration: carry the previous one forward, and say so
        print(f"[diagnosis] iter {it}: agent never submitted — the next iteration will re-use "
              f"iteration {it - 1}'s feedback. THIS IS NOT A DIAGNOSIS.", flush=True)
        carried = prev_feedback or ""
        fallback = {"iter": it, "written_at": None, "feedback": carried,
                    "memory_entry": {"addressed": "(agent failed to submit)",
                                     "outcome": "(agent failed to submit)",
                                     "verdict": "no_effect",
                                     "strengths": "(agent failed to submit)",
                                     "next_focus": "(agent failed to submit)"},
                    "why": "FALLBACK: the diagnosis agent did not submit after two attempts. "
                           "The feedback below is iteration N-1's, carried forward unchanged.",
                    "fallback": True}
        run.diagnosis_path(it).write_text(json.dumps(fallback, indent=2))
        run.feedback_out_path(it).write_text(
            f"<!-- FALLBACK: iter_{it}'s diagnosis agent did not submit. This is iteration "
            f"{it - 1}'s feedback, carried forward unchanged. -->\n\n"
            f"# Feedback out of iteration {it} (CARRIED FORWARD, not written this iteration)\n\n"
            f"{carried or '(none)'}\n")

    result = json.load(open(run.diagnosis_path(it)))
    try:
        await run_style_stage(run, it, eval_result, result.get("feedback", ""))
    except Exception as e:  # noqa: BLE001 - this channel steers one knob; the iteration goes on
        print(f"[style] iter {it}: style analysis raised {e!r} — continuing. The next "
              f"iteration falls back to the hand-maintained style file.", flush=True)
    if run.feedback_image:
        try:
            await run_image_stage(run, it, eval_result, val_ref, result.get("feedback", ""))
        except Exception as e:  # noqa: BLE001
            print(f"[image] iter {it}: image-level diagnosis raised {e!r} — continuing. The next "
                  f"iteration gets no image-level feedback.", flush=True)
    return result


def _fmt_style_composition(dist: dict, n_images: int) -> str:
    lines = []
    for facet, bins in dist.items():
        parts = [f"{b} {n} ({n / n_images:.0%})" for b, n in bins.items()]
        lines.append(f"{facet:<16} " + "  ".join(parts))
    return "\n".join(lines) or "(none)"


def _fmt_style_examples(examples: dict, none_text: str) -> str:
    if not examples:
        return none_text
    out = []
    for cell, phrases in examples.items():
        out.append(cell)
        out += [f"    - {p}" for p in phrases] or ["    (no descriptions recorded)"]
    return "\n".join(out)


def _fmt_prev_styles(run, it: int) -> str:
    """What the last iteration asked for, beside what it generated."""
    if it <= 1:
        return "(none — this is the first iteration)"
    asked = run.read_yaml(run.style_set_path(it - 1), {}) or {}
    plan = run.read_yaml(run.gen_task_dir(it - 1, 1) / "planning.yaml", {}) or {}
    if not asked:
        return (f"(iteration {it - 1} used the hand-maintained style file, not a generated one — "
                f"either the feature was off or its style call failed and fell back)")
    lines = ["REQUESTED (phrase -> weight, and the cells it was aimed at):"]
    for e in (asked.get("styles") or []):
        tgt = e.get("targets") or []
        lines.append(f"    {e.get('weight')!s:>4}  {e.get('phrase')}"
                     + (f"   [aimed at: {', '.join(tgt)}]" if tgt else ""))
    achieved = (plan or {}).get("style_distribution") or {}
    lines.append("\nACHIEVED (phrase -> images that actually drew it):")
    for k, v in sorted(achieved.items(), key=lambda kv: -kv[1]):
        lines.append(f"    {v:>4}  {k}")
    return "\n".join(lines)


def build_style_sections(run, it: int, eval_result: dict, style_ev: dict, dist: dict,
                         n_ref_images: int, main_feedback: str, prev_style: dict | None) -> list:
    from ..properties.reference import MULTI
    t = run.task.text
    overall = t.overall(eval_result)
    return [
        ("WHAT YOU ARE ANALYSING",
         f"Iteration {it}. Class: '{run.display}'. The capture style of the real validation "
         f"split was measured once by {style_ev['reference'].get('model')} using instrument "
         f"{style_ev['reference'].get('instrument')}; "
         f"{style_ev['n_joined']} of its images joined this evaluation."),
        ("HEADLINE",
         t.style_headline(eval_result)),
        (t.STYLE_STRATA_HEADING,
         t.fmt_style_strata(style_ev["strata"], MULTI, overall)),
        ("WHAT THE REAL VAL SPLIT LOOKS LIKE BY STYLE",
         f"(image counts over the {n_ref_images} measured val images — a style that is a small "
         f"share of this is a small share of what the detector is judged on)\n\n"
         + _fmt_style_composition(dist, max(1, n_ref_images))),
        ("THE CELLS WORTH TARGETING, AND REAL DESCRIPTIONS OF IMAGES IN THEM",
         t.STYLE_CELLS_NOTE
         + _fmt_style_examples(style_ev.get("cell_examples") or {}, t.NO_STYLE_CELLS)),
        ("WHAT YOU ASKED FOR LAST ITERATION, AND WHAT WAS GENERATED",
         _fmt_prev_styles(run, it) if run.delivery_audit else
         "(withheld this run: enable_delivery_audit is false — you cannot check whether last "
         "iteration's phrases were generated; judge the cells on this iteration's evidence)"),
        ("WHAT THE SCENE-LEVEL DIAGNOSIS SAID THIS ITERATION",
         "(a different agent, same iteration, steering what is IN the images. Do not duplicate or "
         "contradict it.)\n\n" + (main_feedback or "(none)")),
        ("YOUR PREVIOUS STYLE ANALYSIS",
         json.dumps(prev_style, indent=2) if prev_style else "(none — first iteration)"),
    ]


def _qwen_style_schema(known_facets: list, max_priorities: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "analysis": {"type": "string"},
            "priorities": {
                "type": "array",
                "minItems": 1,
                "maxItems": max_priorities,
                "items": {
                    "type": "object",
                    "properties": {
                        "facet": {"type": "string", "enum": known_facets},
                        "bin": {"type": "string"},
                        "why": {"type": "string"},
                    },
                    "required": ["facet", "bin", "why"],
                },
            },
            "why": {"type": "string"},
        },
        "required": ["analysis", "priorities", "why"],
    }


async def _run_qwen_style_stage(run, it: int, task: str, known_facets: list, scfg: dict) -> dict | None:
    """The style agent on Qwen: the same system prompt and task, answered as one guided-JSON call
    and checked by the same submit code as the tool."""
    from ..backends.qwen import AsyncLLMClient
    model = scfg.get("qwen_model") or run.llm_model
    client = AsyncLLMClient(scfg.get("qwen_url") or run.llm_url, model, max_parallel=1,
                            usage_tag="style_agent")
    try:
        completion = await client.chat_json(
            task, _qwen_style_schema(known_facets, MAX_PRIORITIES),
            system=roster.STYLE_AGENT_PROMPT + _QWEN_JSON_SUFFIX, schema_name="style_diagnosis",
            max_tokens=int(scfg.get("qwen_max_tokens", 1500)), temperature=0.3)
    finally:
        await client.aclose()

    res = submit_style_diagnosis_core(run, it, completion["obj"])
    out_dir = run.style_diagnosis_path(it).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "style_agent_response.md").write_text(
        f"# style_agent — iteration {it} (backend: qwen, model: {model})\n\n"
        f"## RAW COMPLETION\n\n```json\n{completion['raw']}\n```\n")

    if not run.style_diagnosis_path(it).exists():
        reason = json.loads(res["content"][0]["text"]).get("error", res)
        print(f"[style] iter {it}: qwen submission rejected ({reason}) — next iteration falls "
              f"back to the hand-maintained style file.", flush=True)
        return None
    return json.load(open(run.style_diagnosis_path(it)))


async def run_style_stage(run, it: int, eval_result: dict, main_feedback: str) -> dict | None:
    """The style agent. Returns its submission, or None (the next iteration then uses the
    hand-maintained style file); never raises out of a missing input."""
    from ..properties.reference import style_distribution

    if run.style_diagnosis_path(it).exists():
        return json.load(open(run.style_diagnosis_path(it)))
    ev, t = run.task.evidence, run.task.text
    try:
        ref = ev.load_style_join(run)
        detail = ev.load_detail(run.eval_detail_path(it))
    except Exception as e:  # noqa: BLE001
        print(f"[style] iter {it}: SKIPPED — {e!r}. The iteration continues on the "
              f"hand-maintained style file.", flush=True)
        return None

    strata = ev.style_strata(detail, ref)
    overall = t.overall(eval_result)
    scfg = run.cfg["styles"]
    cells = ev.weakest_cells(strata, overall,
                             min_n=int(scfg.get("min_cell_boxes", 15)),
                             band=float(scfg.get("deficit_band", 0.05)),
                             limit=int(scfg.get("max_cells", 8)))
    examples = examples_for(cells, ref, k=int(scfg.get("examples_per_cell", 4)))
    style_ev = write_style_eval(run.style_eval_path(it), it, strata, overall, ref, cells,
                                examples, t.STYLE_OVERALL_KEY)
    print(f"[style] iter {it}: {len(strata)} facets over {ref['n_joined']} joined images; "
          f"{len(cells)} cells below overall {t.OVERALL_WORD} {overall}", flush=True)

    prev_style = run.read_json(run.style_diagnosis_path(it - 1)) if it > 1 else None
    secs = build_style_sections(run, it, eval_result, style_ev, style_distribution(ref),
                                ref["n_images"], main_feedback, prev_style)
    task = render_task(secs)
    in_dir = run.diag_in_dir(it)
    (in_dir / "style_agent_data.md").write_text(task)
    (in_dir / "style_agent_instructions.md").write_text(roster.STYLE_AGENT_PROMPT)

    backend = str(scfg.get("backend") or "claude").lower()
    if backend == "qwen":
        return await _run_qwen_style_stage(run, it, task, list(style_ev["strata"].keys()), scfg)
    return await _run_claude_style_stage(run, it, task, scfg)


async def _run_claude_style_stage(run, it: int, task: str, scfg: dict) -> dict | None:
    """The style agent on Claude: the standing prompt and the task, one call that must end in
    submit_style_diagnosis."""
    model = scfg.get("model") or run.cfg["diagnosis"].get("model")
    res = await run_stage(run, it, "style_agent", task, max_turns=int(scfg.get("max_turns", 8)),
                          model=model, truncate_at=None, system_prompt=roster.STYLE_AGENT_PROMPT)
    out_dir = run.style_diagnosis_path(it).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "style_agent_response.md").write_text(_claude_response_md("style_agent", it, res))
    if not run.style_diagnosis_path(it).exists():
        print(f"[style] iter {it}: agent never submitted — next iteration falls back to the "
              f"hand-maintained style file.", flush=True)
        return None
    return json.load(open(run.style_diagnosis_path(it)))


def _claude_response_md(agent: str, it: int, res: dict) -> str:
    """<agent>_response.md of a style or image agent on Claude: what it said and every tool call
    in full (the image agent's Read results carry the collages, base64, as the paper kept them)."""
    return (f"# {agent} — iteration {it}\n\n"
            f"model: {res.get('model')} | turns: {res.get('num_turns')} | "
            f"cost_usd: {res.get('total_cost_usd')}\n\n## FINAL TEXT\n\n"
            f"{res.get('final_text') or '(none)'}\n\n## TOOL CALLS\n\n```json\n"
            f"{json.dumps(res.get('tool_calls') or [], indent=2, default=str)}\n```\n")


def _case_facts(text, i: int, d: dict) -> str:
    """The dossier's measured facts (the task's `fmt_dossier`), without the READ THIS lines (the
    VLM has the pixels)."""
    return "\n".join(line for line in text.fmt_dossier(i, d).split("\n") if "READ THIS" not in line)


def _qwen_image_schema(file_names: list) -> dict:
    return {
        "type": "object",
        "properties": {
            "scene_feedback": {"type": "string"},
            "style_feedback": {"type": "string"},
            "cases": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "file_name": {"type": "string", "enum": file_names},
                        "takeaway": {"type": "string"},
                    },
                    "required": ["file_name", "takeaway"],
                },
            },
            "why": {"type": "string"},
        },
        "required": ["scene_feedback", "style_feedback", "cases", "why"],
    }


def _build_qwen_image_prompt(run, it: int, eval_result: dict, doc: dict, main_feedback: str,
                             prev: dict | None, observations: list) -> str:
    t = run.task.text
    lines = t.image_prompt_head(run.display, it, eval_result, doc)
    for i, (d, obs) in enumerate(zip(doc["worst"], observations), 1):
        lines.append(f"{_case_facts(t, i, d)}\n    VISUAL OBSERVATION: {obs}\n")
    lines += [
        "## WHAT THE AGGREGATE DIAGNOSIS SAID THIS ITERATION",
        "(a different pass, same iteration, reading strata rather than individual images. Your job "
        "is the detail it cannot see — do not simply restate it.)\n",
        main_feedback or "(none)",
        "",
        "## YOUR PREVIOUS IMAGE-LEVEL FEEDBACK",
        (json.dumps({k: prev.get(k) for k in ("scene_feedback", "style_feedback", "cases")},
                    indent=2) if prev else "(none — first iteration)"),
        "",
        "## WHAT TO SUBMIT",
        "Look for what RECURS across cases: one case is an anecdote, three sharing a situation is a "
        "gap in the training data worth an iteration; say plainly when the worst cases share "
        "nothing.\n"
        "`scene_feedback` (>= 150 chars) is inserted verbatim into next iteration's prompt-authoring "
        "calls: describe SCENES to generate — place, target position, occlusion, viewing distance/"
        "angle. Never cameras, lighting quality, noise or focus.\n"
        "`style_feedback` (>= 150 chars) is inserted verbatim into next iteration's capture-style "
        "phrases: only how photographs are captured/rendered (light, sharpness, noise, camera). No "
        "scenes, no objects.\n"
        "`cases`: one {file_name, takeaway} per case your feedback actually rests on, file_name "
        "exactly as shown above.\n"
        "`why`: your reasoning.",
    ]
    return "\n".join(lines)


async def _run_qwen_image_stage(run, it: int, eval_result: dict, doc: dict, main_feedback: str,
                                prev: dict | None, icfg: dict) -> dict | None:
    from ..backends.qwen import AsyncLLMClient
    from ..properties.vlm import make_vlm_engine

    engine = make_vlm_engine(run.cfg, usage_tag="image_agent_observation")
    sem = asyncio.Semaphore(max(1, int(getattr(engine, "max_parallel", 1))))

    async def _observe(i, d):
        paths = [d["image_path"]] + ([d["crop_path"]] if d.get("crop_path") else [])
        text = run.task.text.QWEN_CASE_PROMPT_TMPL.format(facts=_case_facts(run.task.text, i, d))
        async with sem:
            return await asyncio.to_thread(engine.ask, paths, text, max_new_tokens=300)

    observations = await asyncio.gather(
        *[_observe(i, d) for i, d in enumerate(doc["worst"], 1)])

    prompt = _build_qwen_image_prompt(run, it, eval_result, doc, main_feedback, prev, observations)
    schema = _qwen_image_schema([d["file_name"] for d in doc["worst"]])
    model = icfg.get("qwen_model") or run.llm_model
    client = AsyncLLMClient(icfg.get("qwen_url") or run.llm_url, model, max_parallel=1,
                            usage_tag="image_agent")
    try:
        completion = await client.chat_json(
            prompt, schema, schema_name="image_diagnosis",
            max_tokens=int(icfg.get("qwen_max_tokens", 2000)), temperature=0.2)
    finally:
        await client.aclose()

    res = submit_image_diagnosis_core(run, it, completion["obj"])
    out_dir = run.image_diagnosis_path(it).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "image_agent_response.md").write_text(
        f"# image_agent — iteration {it} (backend: qwen, model: {model})\n\n"
        f"## PER-CASE VISUAL OBSERVATIONS\n\n"
        + "\n\n".join(f"{i}. {d['file_name']}: {obs}"
                      for i, (d, obs) in enumerate(zip(doc["worst"], observations), 1))
        + f"\n\n## SYNTHESIS PROMPT\n\n```\n{prompt}\n```\n\n## RAW COMPLETION\n\n```json\n"
        f"{completion['raw']}\n```\n")

    if not run.image_diagnosis_path(it).exists():
        reason = json.loads(res["content"][0]["text"]).get("error", res)
        print(f"[image] iter {it}: qwen synthesis rejected by submit_image_diagnosis's own "
              f"validation ({reason}) — next iteration gets no image-level feedback.", flush=True)
        return None
    return json.load(open(run.image_diagnosis_path(it)))


async def run_image_stage(run, it: int, eval_result: dict, val_ref: dict,
                          main_feedback: str) -> dict | None:
    """The image agent (ImageFeedback). Returns its submission, or None."""
    if run.image_diagnosis_path(it).exists():
        return json.load(open(run.image_diagnosis_path(it)))
    doc = run.task.evidence.stage_worst_images(run, it, val_ref)
    if doc is None:
        return None
    prev = run.read_json(run.image_diagnosis_path(it - 1)) if it > 1 else None
    icfg = run.cfg["image_feedback"]
    backend = str(icfg.get("backend") or "claude").lower()
    if backend == "qwen":
        return await _run_qwen_image_stage(run, it, eval_result, doc, main_feedback, prev, icfg)
    return await _run_claude_image_stage(run, it, eval_result, doc, main_feedback, prev, icfg)


async def _run_claude_image_stage(run, it: int, eval_result: dict, doc: dict, main_feedback: str,
                                  prev: dict | None, icfg: dict) -> dict | None:
    """The image agent on Claude (classification): it opens the collages with Read and submits
    submit_image_diagnosis. Without DistributionFeedback it is shown only the CONFUSED collages;
    without the delivery audit, not its previous feedback."""
    t = run.task.text
    task = render_task(t.image_sections(run.display, it, eval_result, doc, main_feedback, prev,
                                        run.feedback_distribution, run.delivery_audit))
    prompt = roster.load_image_prompt(run.task.name)
    (run.diag_in_dir(it) / "image_agent_data.md").write_text(task)
    (run.diag_in_dir(it) / "image_agent_instructions.md").write_text(prompt)
    model = icfg.get("model") or run.cfg["diagnosis"].get("model")
    # three Reads per pair (confused, reference, synthetic), and room to think and submit
    turns = int(icfg.get("max_turns") or (3 * len(doc["worst"]) + 10))
    res = await run_stage(run, it, "image_agent", task, max_turns=turns, model=model,
                          truncate_at=None, system_prompt=prompt)
    (run.diag_out_dir(it) / "image_agent_response.md").write_text(
        _claude_response_md("image_agent", it, res))
    if not run.image_diagnosis_path(it).exists():
        print(f"[image] iter {it}: agent never submitted — next iteration gets no image-level "
              f"feedback.", flush=True)
        return None
    return json.load(open(run.image_diagnosis_path(it)))
