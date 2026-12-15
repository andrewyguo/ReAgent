"""Classification's wording: the scene writer's batch sections (each prompt written for an assigned
class), the lines of the agents' tasks that name its metric (balanced accuracy for the pool verdict;
top-1 accuracy per stratum and per class for ModelFeedback) and its unit (images), the image agent's
task (confusion-pair collages), and the run's reports. Verbatim from the paper's classification
harness, whose agents kept some of detection's words ("detector", "recall"); they read them.
"""
from __future__ import annotations

import json

METRIC = "BAL"                      # the verdict's metric, as printed and in RUN.md
METRIC_KEY = "BAL"                  # pool_state.json and the history: accepted_val_BAL, val_BAL
SUMMARY_KEY = "BAL"                 # the evaluation summary's key holding the metric
OVERALL_WORD = "recall"             # console lines only
# the pool verdict's reason and the POOL VERDICT section
VERDICT_METRIC = "val balanced accuracy"
VERDICT_SCORE = "score"
VERDICT_UNAVAILABLE = "val balanced accuracy unavailable"
BAR_METRIC = "val balanced accuracy"
# whether the diagnosis agent's standing prompt ends with a newline (as the paper's harness sent it)
DIAGNOSIS_PROMPT_NEWLINE = False
# the diagnosis agent's strata section
STRATA_HEADING = "STRATIFIED ACCURACY ON THE REAL VAL SPLIT"
STRATA_NOTE = ("(the `class` axis is per-class recall — the primary fine-grained signal; the other "
               "axes are the geometric image axes joined against the val reference)\n\n")
# the style agent's task
STYLE_OVERALL_KEY = "overall_recall"
STYLE_STRATA_HEADING = "ACCURACY BY CAPTURE STYLE"
STYLE_CELLS_NOTE = ("(cells at least 0.05 below the overall recall with n>=15, worst first. The phrases are "
                    "real capture descriptions of real val images in that cell — the style-writing step will "
                    "work from these.)\n\n")
NO_STYLE_CELLS = "(no cell is far enough below the overall recall to be worth targeting)"

COLD_START = (
    "This is iteration 1. There is no trained model to diagnose yet, so there is no feedback to "
    "act on. Follow the prompt-writing guidelines below and aim for broad, realistic coverage of "
    "the scenes and placements this class actually appears in."
)


def scene_sections(cls_display: str, n_images: int, k: int, feedback: str, guidelines: str,
                   batch_i: int, n_batches: int, exemplars: list[str] | None = None,
                   image_feedback: str = "", style_context: str = "", plain_format: bool = False,
                   assigned_classes: list[str] | None = None,
                   class_budgets: dict | None = None) -> list[tuple[str, str]]:
    """The ordered sections of one batch's request: the classes assigned to its slots, in order,
    and this iteration's image count per class. `plain_format` keeps only the YAML contract and the
    slot list (no writing advice)."""
    ex_body = ""
    if exemplars:
        listed = "\n".join(f"  - {e}" for e in exemplars)
        style_line = (
            f"ALSO write in ONE capture-style description — camera, light level and colour, sensor "
            f"and compression artifacts, focus — informed by the capture-style guidance below. Vary "
            f"it scene to scene rather than repeating the same look.\n" if style_context else
            f"Do NOT add camera, grain, resolution or photo-quality wording: their capture-style "
            f"prefix was removed on purpose and is re-applied in a later step.\n")
        ex_body = (
            f"Real prompts hand-written for this loop, picked because the images they generate "
            f"are the kind a fine-grained classifier needs. Match their STRUCTURE and their "
            f"register: the exact class named as the clear single subject, its diagnostic "
            f"features visible, the setting and pose varied around it.\n"
            f"Do NOT reuse their settings — every one is already spent. "
            f"{style_line}\n{listed}")
    style_ask = (" naming a capture style (camera, light, sensor artifacts) informed by the "
                 "guidance above," if style_context else "")
    text_slot = (
        f"<one complete self-contained text-to-image prompt for an image of the class assigned "
        f"to this slot{',' + style_ask.rstrip(',') if style_context else ''}>" if plain_format else
        f"<one complete self-contained prompt, 40-90 WORDS, naming EXACTLY ONE class from the "
        f"class list by its exact name as the clear single subject, with its diagnostic "
        f"features visible,{style_ask} plus a concrete setting, pose and lighting>")
    assign_head = (
        "Each prompt below is assigned ONE class. Prompt N must be for the class assigned to "
        "slot N, in the same order.\n\n" if plain_format else
        "Each prompt below is assigned ONE class. Prompt N MUST feature the class assigned to "
        "slot N as its clear single subject — same order, one prompt per slot, no swaps, no "
        "substitutions. The scene, pose, setting and lighting are yours to invent (steer them "
        "with the guidance above); the CLASS is not.\n\n")
    return [
        ("YOUR ROLE",
         f"You are the prompt-creation stage of a synthetic-data loop that trains a fine-grained "
         f"'{cls_display}' image classifier. Every prompt you write is sent to a text-to-image "
         f"model, and the images it returns are labelled by a zero-shot teacher and used as "
         f"training data."),
        ("THIS BATCH",
         f"This iteration will generate {n_images} training images in total. You are writing "
         f"BATCH {batch_i} OF {n_batches}: author exactly {k} prompts in this batch."),
        ("MANDATORY CLASS ASSIGNMENT FOR THIS BATCH",
         (assign_head
          + "\n".join(f"  prompt {j + 1}: {c}" for j, c in enumerate(assigned_classes))
          + ("\n\nALLOCATION — this iteration's fixed image count per class (for the classes in "
             "this batch):\n"
             + "\n".join(f"  {c}: {class_budgets[c]} images"
                         for c in dict.fromkeys(assigned_classes) if c in class_budgets)
             if class_budgets else ""))
         if assigned_classes else ""),
        ("WHAT THE DETECTOR ACTUALLY FAILED ON LAST ITERATION", image_feedback),
        ("HIGH-LEVEL GUIDANCE FOR THIS ITERATION",
         feedback.strip() if feedback and feedback.strip() else COLD_START),
        ("CAPTURE STYLE FOR THIS ITERATION", style_context),
        ("PROMPT-WRITING GUIDELINES", guidelines),
        ("PROMPTS FROM EARLIER RUNS THAT PRODUCED GOOD TRAINING IMAGES", ex_body),
        ("OUTPUT FORMAT",
         f"Respond with STRICT YAML and nothing else — no prose before or after, no code fence. "
         f"Exactly this shape:\n\n"
         f"reasoning: |\n"
         f"  <2-5 sentences: how the scenes below answer the guidance and how you weighted them>\n"
         f"prompts:\n"
         f"  - class: <the class assigned to this slot, copied EXACTLY>\n"
         f"    weight: <integer, relative number of images to draw from this prompt>\n"
         f"    text: >-\n"
         f"      {text_slot}\n"
         f"  - class: <...>\n"
         f"    weight: <integer>\n"
         f"    text: >-\n"
         f"      <...>\n\n"
         f"Your weight splits your class's image allocation across your own scenes; the class "
         f"totals are fixed by the ALLOCATION table above, so weights compare only against other "
         f"prompts of the SAME class and cannot shift images between classes.\n\n"
         f"Write exactly {k} entries. Do not add an `id` field — ids are assigned downstream. "
         f"Begin your answer with `reasoning: |`."),
    ]


# ---- the diagnosis agent's task (reagent/feedback/sections.py)
def overall(eval_result: dict):
    """What the strata and the style cells are compared with: top-1 accuracy (eval.json's
    `recall`)."""
    return eval_result.get("recall")


def headline(val_bal, heldout_bal, eval_result: dict) -> str:
    """The diagnosis agent's HEADLINE, before init_from and the history."""
    return (f"val balanced accuracy={val_bal}  heldout balanced accuracy={heldout_bal}\n"
            f"val top-1 accuracy={eval_result.get('accuracy')}  "
            f"worst-class recall={eval_result.get('worst_class_recall')}  "
            f"({eval_result['TP']} correct / {eval_result['FP']} wrong of "
            f"{eval_result['n_gt_boxes']} images)")


def working_note(eval_result: dict) -> str:
    return f"(strata at or above the overall accuracy {eval_result['recall']}, with n>=10)\n\n"


def fmt_strata(strata: dict) -> str:
    lines = []
    for ax, bins in strata.items():
        parts = [f"{b}: recall={v['recall']} (n={v['n']} imgs)"
                 for b, v in bins.items() if v["n"]]
        if parts:
            lines.append(f"- {ax}: " + " | ".join(parts))
    return "\n".join(lines)


def fmt_deltas(cur: dict, prev: dict | None, band: float) -> str:
    """Per-stratum change against the previous iteration, worst regression first."""
    if not prev:
        return "(no previous iteration to compare against)"
    rows = []
    for ax, bins in cur.items():
        for b, v in bins.items():
            p = (prev.get(ax) or {}).get(b) or {}
            if v.get("recall") is None or p.get("recall") is None or not v.get("n"):
                continue
            d = v["recall"] - p["recall"]
            tag = ("n<10, not a signal" if v["n"] < 10 else
                   "REGRESSED" if d <= -band else "IMPROVED" if d >= band else "flat")
            rows.append((d, f"  {ax}/{b}: {p['recall']} -> {v['recall']} "
                            f"{d:+.3f}  {tag}  n={v['n']}"))
    if not rows:
        return "(no stratum measurable in both iterations)"
    return "\n".join(line for _, line in sorted(rows, key=lambda t: t[0]))


def fmt_strengths(strata: dict, overall: float | None, min_n: int = 10) -> str:
    """The strata at or above the model's own overall accuracy: what is working."""
    if overall is None:
        return "(no overall recall to compare against)"
    rows = [(v["recall"], f"  {ax}/{b}: recall={v['recall']} (n={v['n']})")
            for ax, bins in strata.items() for b, v in bins.items()
            if v.get("recall") is not None and v["n"] >= min_n and v["recall"] >= overall]
    if not rows:
        return f"(no stratum with n>={min_n} is at or above the overall recall {overall})"
    return "\n".join(line for _, line in sorted(rows, key=lambda t: -t[0])[:12])


def fmt_confusions(pairs: list, per_class: dict, limit: int = 15) -> str:
    """The most frequent confusions, true -> predicted."""
    if not pairs:
        return "(no confusions — every val image was classified correctly)"
    lines = []
    for true_name, pred_name, n in pairs[:limit]:
        tr = (per_class.get(true_name) or {})
        lines.append(f"  {true_name} -> misread as {pred_name}: {n} image(s) "
                     f"(true class recall {tr.get('recall')}, n={tr.get('n')})")
    return "\n".join(lines)


def extra_sections(eval_result: dict) -> list:
    """The ModelFeedback sections after the strata: the top confusion pairs."""
    return [("TOP CONFUSION PAIRS",
             "(which classes get mixed up — steer prompts toward the DISTINGUISHING features of "
             "these pairs)\n\n"
             + fmt_confusions(eval_result.get("confusions") or [],
                              eval_result.get("per_class") or {}))]


def fmt_generation(batch_metrics: dict, prompt_stats: dict) -> str:
    """GENERATION REPORT: did generation deliver, how often the teacher agreed with the prompt
    (per class, worst first), and which scenes the teacher could not label."""
    if not batch_metrics:
        return "(no generation report)"
    fid = batch_metrics.get("fidelity") or {}
    lines = [
        f"- asked for {batch_metrics.get('n_planned')} images, generated "
        f"{batch_metrics.get('n_generated')}"
        + (f", {(batch_metrics.get('last_invocation') or {}).get('generation_failures')} "
           f"generation failures on the last pass"
           if (batch_metrics.get("last_invocation") or {}).get("generation_failures") else ""),
        f"- {batch_metrics.get('n_annotated')} were teacher-labelled and became training data "
        f"(annotation rate {batch_metrics.get('annotation_rate')}); "
        f"{batch_metrics.get('n_unannotatable')} fell below the teacher's confidence threshold "
        f"and were dropped",
        f"- teacher/prompt AGREEMENT {fid.get('agreement_rate')} over "
        f"{fid.get('n_with_prompted_class')} images whose prompt named a recognizable class. "
        f"A relabel is not waste — the image trains under the teacher's label — but a class "
        f"with LOW agreement is one the generator is not rendering faithfully.",
        f"- authored from {batch_metrics.get('n_scenes')} scenes / "
        f"{batch_metrics.get('n_prompts')} (scene, capture-style) prompts",
    ]
    worst_agree = sorted(((v.get("agreement"), c, v) for c, v in
                          (fid.get("per_class") or {}).items()
                          if v.get("n", 0) >= 3), key=lambda x: x[0] or 0)[:8]
    if worst_agree:
        lines.append("- classes the teacher most often DISAGREED with the prompt on "
                     "(generation-fidelity risk, worst first):")
        for a, c, v in worst_agree:
            lines.append(f"    {c}: agreement {a} over {v.get('n')} images")
    worst = sorted(((v.get("unannotatable", 0), k, v) for k, v in (prompt_stats or {}).items()
                    if v.get("unannotatable", 0) >= 2), reverse=True)[:10]
    if worst:
        lines.append("- scenes whose images the teacher most often could NOT label "
                     "(these prompts are wasting generation):")
        for n_bad, pid, v in worst:
            lines.append(f"    {v.get('scene_id', pid)} [{v.get('style', '')}]: "
                         f"{n_bad}/{v.get('generated')} unlabellable — "
                         f"\"{(v.get('text') or '')[:110]}\"")
    return "\n".join(lines)


# ---- the style agent's task (reagent/feedback/diagnose.py)
def style_headline(eval_result: dict) -> str:
    return (f"val top-1 accuracy={overall(eval_result)}  balanced accuracy="
            f"{eval_result.get('balanced_accuracy')}  "
            f"({eval_result['TP']} correct / {eval_result['FP']} wrong of "
            f"{eval_result['n_gt_boxes']} images)")


def fmt_style_strata(strata: dict, multi: tuple, overall: float | None) -> str:
    lines = []
    for facet, bins in strata.items():
        note = "  [MULTI-SELECT: an image can be in several bins; these do not sum]" \
               if facet in multi else ""
        lines.append(f"{facet}{note}")
        rows = sorted(bins.items(), key=lambda kv: (kv[1]["recall"] is None, kv[1]["recall"]))
        for b, s in rows:
            r = "n/a" if s["recall"] is None else f"{s['recall']:.3f}"
            delta = ("" if s["recall"] is None or overall is None
                     else f"  ({s['recall'] - overall:+.3f} vs overall)")
            lines.append(f"    {b:<16} n={s['n']:<5} n_img={s['n_img']:<5} recall={r}{delta}")
    return "\n".join(lines) or "(no style strata)"


# ---- the image agent's task (Claude; reagent/feedback/diagnose.py)
def fmt_pair(i: int, d: dict, show_real_vs_synth: bool = True) -> str:
    """One confusion pair: the collages to open, then what is known about the pair. Without
    DistributionFeedback only the CONFUSED collage is shown (the other two are the real-vs-synthetic
    comparison)."""
    lines = [f"### {i}. true={d['true']} -> predicted={d['pred']}   "
             f"({d['count']} val image(s) confused this direction)",
             f"    READ THE CONFUSED COLLAGE:   {d['confused_path']}",
             f"      ({d['n_confused_tiles']} tiles: the val images of '{d['true']}' the model "
             f"called '{d['pred']}', most confidently wrong first)"]
    if d.get("n_padded"):
        lines.append(f"      only {d['n_direct']} direct case(s) existed — the collage is padded "
                     f"with {d['n_padded']} image(s) of the REVERSE direction "
                     f"(true={d['pred']} predicted={d['true']}); see caption.txt beside it")
    if show_real_vs_synth:
        lines.append(f"    READ THE REFERENCE COLLAGE:  {d['reference_path']}")
        lines.append(f"      (REAL images for comparison: TOP half = '{d['true']}' "
                     f"({d['n_ref_true']} tiles), BOTTOM half = '{d['pred']}' "
                     f"({d['n_ref_pred']} tiles), drawn from the val split excluding the confused "
                     f"images)")
        lines.append(f"    READ THE SYNTHETIC COLLAGE:  {d['synthetic_path']}")
        lines.append(f"      (what the student TRAINED ON: generated images of the same pair, "
                     f"TOP half = '{d['true']}' ({d['n_syn_true']} tiles), BOTTOM half = "
                     f"'{d['pred']}' ({d['n_syn_pred']} tiles), from the current pool)")
    return "\n".join(lines)


def image_sections(cls_display: str, it: int, eval_result: dict, doc: dict, main_feedback: str,
                   prev: dict | None, show_real_vs_synth: bool, delivery_audit: bool) -> list:
    """The image agent's task. `show_real_vs_synth` is DistributionFeedback; `delivery_audit` is
    RealizationFeedback (classification's delivery audit: the previous feedback is withheld)."""
    pairs = "\n\n".join(fmt_pair(i, d, show_real_vs_synth) for i, d in enumerate(doc["worst"], 1))
    n_avail = doc["n_pairs_available"]
    if show_real_vs_synth:
        collage_task = (
            "Open BOTH collages of every pair below with Read before you conclude anything. For "
            "EACH pair, answer three questions:\n"
            "  (1) what do the CONFUSED images have in common — pose, framing, lighting, coat "
            "state, life stage, anything the eye actually sees;\n"
            "  (2) what visibly separates the true class from the predicted class in the "
            "REFERENCE collage that the confused images LACK or OBSCURE;\n"
            "  (3) what concrete SCENES should the planner generate so a classifier learns "
            "exactly this boundary — buildable image-generation instructions, not abstractions.\n\n")
    else:
        collage_task = (
            "Open the CONFUSED collage of every pair below with Read before you conclude "
            "anything. For EACH pair, answer three questions:\n"
            "  (1) what do the CONFUSED images have in common — pose, framing, lighting, coat "
            "state, life stage, anything the eye actually sees;\n"
            "  (2) which visual features of the true class are missing or obscured in them, "
            "judging from the images themselves and from what you know the two classes look "
            "like;\n"
            "  (3) what concrete SCENES should the planner generate so a classifier learns "
            "exactly this boundary — buildable image-generation instructions, not abstractions."
            "\n\n")
    return [
        ("WHAT YOU ARE ANALYSING",
         f"Iteration {it}. Dataset: '{cls_display}'. The {len(doc['worst'])} most-confused "
         f"ordered class pairs (true -> predicted, by confusion count) of this iteration's "
         f"classifier on the real validation split"
         + (f" — only {n_avail} nonzero confusion direction(s) existed this iteration, so you "
            f"see all of them." if n_avail <= len(doc["worst"]) else
            f", out of {n_avail} nonzero confusion directions in total.")),
        ("HEADLINE",
         f"val top-1 accuracy={eval_result.get('accuracy')}  balanced accuracy="
         f"{eval_result.get('balanced_accuracy')}  "
         f"({eval_result['TP']} correct / {eval_result['FP']} wrong of "
         f"{eval_result['n_gt_boxes']} images)"),
        ("THE CONFUSION PAIRS, MOST CONFUSED FIRST", collage_task + pairs),
        ("WHAT THE AGGREGATE DIAGNOSIS SAID THIS ITERATION",
         "(a different agent, same iteration, reading the strata rather than the pictures. "
         "Your job is the detail it cannot see — do not simply restate it.)\n\n"
         + (main_feedback or "(none)")),
        ("YOUR PREVIOUS IMAGE-LEVEL FEEDBACK",
         (json.dumps({k: prev.get(k) for k in ("scene_feedback", "style_feedback", "cases")},
                     indent=2) if prev else "(none — first iteration)")
         if delivery_audit else
         "(withheld this run: enable_delivery_audit is false)"),
    ]


# ---- the run's reports (reagent/loop.py)
def outcome(val: dict, held: dict) -> dict:
    """The journal's iteration outcome: balanced accuracy and top-1, val and held-out."""
    return {"val_BAL": val["BAL"], "val_ACC": val.get("ACC"),
            "heldout_BAL": held["BAL"], "heldout_ACC": held.get("ACC")}


def weakest(strata: dict) -> list:
    """iteration.md's weakest strata: the five lowest accuracies with n >= 10."""
    return sorted(
        ((ax, b, v) for ax, bins in strata.items()
         for b, v in bins.items() if v["n"] >= 10 and v["recall"] is not None),
        key=lambda t: t[2]["recall"])[:5]


def generation_md(bm: dict, aug_line: str) -> str:
    """iteration.md's Generation section."""
    fid = bm.get("fidelity") or {}
    return (f"asked for {bm.get('n_planned')}, generated {bm.get('n_generated')}, "
            f"teacher-labelled {bm.get('n_annotated')} "
            f"(rate {bm.get('annotation_rate')}), "
            f"{bm.get('n_unannotatable')} below the confidence threshold, "
            f"{(bm.get('last_invocation') or {}).get('generation_failures')} "
            f"generation failures\n"
            f"teacher/prompt agreement: {fid.get('agreement_rate')} "
            f"(over {fid.get('n_with_prompted_class')} with a recognizable "
            f"prompted class)\n"
            f"furthest from val: " + "; ".join(
                f"{r['axis']}/{r['bin']} {r['delta']:+.3f}"
                for r in (bm.get("batch_vs_val") or [])[:6])
            + aug_line)


def evaluation_md(val: dict, held: dict, verdict: dict, worst: list, eval_result: dict) -> str:
    """iteration.md's Evaluation section."""
    top_conf = "; ".join(f"{t}->{p} x{n}" for t, p, n in
                         (eval_result.get("confusions") or [])[:5])
    return (f"val_BAL={val['BAL']} (top-1 {val.get('ACC')}, worst-class recall "
            f"{val.get('worst_class_recall')}) heldout_BAL={held['BAL']} "
            f"(top-1 {held.get('ACC')})\n"
            f"POOL {verdict['decision'].upper()}: {verdict['reason']}\n"
            f"next iteration inherits iters {verdict['next_pool_iters'] or '(none)'}"
            f"\nweakest strata (n>=10): "
            + "; ".join(f"{ax}/{b} acc={v['recall']} (n={v['n']})"
                        for ax, b, v in worst)
            + f"\ntop confusions: {top_conf or '(none)'}")
