"""Segmentation's wording: the lines of the agents' tasks and the run's reports that name its metric
(pooled foreground IoU, for the pool verdict and ModelFeedback alike) and its unit (images and
pixels). Verbatim from the paper's segmentation harness, which kept some of detection's words where
it changed the numbers under them (the sections "STRATIFIED RECALL ON THE REAL VAL SPLIT" and
"RECALL CHANGE", "bar to beat (last accepted pool's val AP)", "None boxes" in the composition
lines): the agents read that text. Detection's counterpart is reagent/tasks/detection/text.py.
"""
from __future__ import annotations

METRIC = "IoU"                      # the verdict's metric, as printed and in RUN.md
METRIC_KEY = "iou"                  # pool_state.json and the history: accepted_val_iou, val_iou
SUMMARY_KEY = "AP"                 # the evaluation summary's key holding the metric
STYLE_OVERALL_KEY = "overall_iou"
STYLE_STRATA_HEADING = "IoU BY CAPTURE STYLE"
STYLE_CELLS_NOTE = ("(cells at least 0.05 below the overall IoU with n_img>=15, worst first. The phrases are "
                    "real capture descriptions of real val images in that cell — the style-writing step will "
                    "work from these.)\n\n")
NO_STYLE_CELLS = "(no cell is far enough below the overall IoU to be worth targeting)"
OVERALL_WORD = "IoU"                # console lines only
# the pool verdict's reason and the POOL VERDICT section
VERDICT_METRIC = "val AP"
VERDICT_SCORE = "AP"
VERDICT_UNAVAILABLE = "val_iou unavailable"
BAR_METRIC = "val AP"
# whether the diagnosis agent's standing prompt ends with a newline (as the paper's harness sent it)
DIAGNOSIS_PROMPT_NEWLINE = True
# the diagnosis agent's strata section
STRATA_HEADING = "STRATIFIED RECALL ON THE REAL VAL SPLIT"
STRATA_NOTE = ""


def overall(eval_result: dict):
    """What the strata and the style cells are compared with: the pooled IoU over the positives."""
    return eval_result.get("iou_positives_only")


def headline(val_ap, heldout_ap, eval_result: dict) -> str:
    """The diagnosis agent's HEADLINE, before init_from and the history."""
    return (f"val_IoU={val_ap}  heldout_IoU={heldout_ap}\n"
            f"stratified val IoU={eval_result['iou']}  "
            f"pixel_precision={eval_result['pixel_precision']}  "
            f"pixel_recall={eval_result['pixel_recall']}  "
            f"(TP={eval_result['tp_px']}px FP={eval_result['fp_px']}px "
            f"FN={eval_result['fn_px']}px)")


def working_note(eval_result: dict) -> str:
    return (f"(strata at or above the overall IoU "
            f"{eval_result['iou_positives_only']}, with n_img>=10)\n\n")


def fmt_strata(strata: dict) -> str:
    lines = []
    for ax, bins in strata.items():
        parts = [f"{b}: IoU={v['iou']} (n={v['n_img']} imgs, "
                 f"{v['gt_px']} gt px)"
                 for b, v in bins.items() if v["n_img"]]
        if parts:
            lines.append(f"- {ax}: " + " | ".join(parts))
    return "\n".join(lines)


def fmt_deltas(cur: dict, prev: dict | None, band: float) -> str:
    if not prev:
        return "(no previous iteration to compare against)"
    rows = []
    for ax, bins in cur.items():
        for b, v in bins.items():
            p = (prev.get(ax) or {}).get(b) or {}
            if v.get("iou") is None or p.get("iou") is None or not v.get("n_img"):
                continue
            d = v["iou"] - p["iou"]
            tag = ("n<10, not a signal" if v["n_img"] < 10 else
                   "REGRESSED" if d <= -band else "IMPROVED" if d >= band else "flat")
            rows.append((d, f"  {ax}/{b}: {p['iou']} -> {v['iou']} "
                            f"{d:+.3f}  {tag}  n_img={v['n_img']}"))
    if not rows:
        return "(no stratum measurable in both iterations)"
    return "\n".join(line for _, line in sorted(rows, key=lambda t: t[0]))


def fmt_strengths(strata: dict, overall: float | None, min_n: int = 10) -> str:
    if overall is None:
        return "(no overall IoU to compare against)"
    rows = [(v["iou"], f"  {ax}/{b}: IoU={v['iou']} (n_img={v['n_img']})")
            for ax, bins in strata.items() for b, v in bins.items()
            if v.get("iou") is not None and v["n_img"] >= min_n and v["iou"] >= overall]
    if not rows:
        return f"(no stratum with n>={min_n} is at or above the overall IoU {overall})"
    return "\n".join(line for _, line in sorted(rows, key=lambda t: -t[0])[:12])


def extra_sections(eval_result: dict) -> list:
    """ModelFeedback sections after the strata: none."""
    return []


def style_headline(eval_result: dict) -> str:
    """The style agent's HEADLINE."""
    return (f"val IoU={overall(eval_result)}  pixel_precision={eval_result.get('pixel_precision')}  "
            f"pixel_recall={eval_result.get('pixel_recall')}  "
            f"(TP={eval_result['tp_px']}px FP={eval_result['fp_px']}px "
            f"FN={eval_result['fn_px']}px over {eval_result['n_positive']} positive images)")


def fmt_style_strata(strata: dict, multi: tuple, overall: float | None) -> str:
    lines = []
    for facet, bins in strata.items():
        note = "  [MULTI-SELECT: an image can be in several bins; these do not sum]" \
               if facet in multi else ""
        lines.append(f"{facet}{note}")
        rows = sorted(bins.items(), key=lambda kv: (kv[1]["iou"] is None, kv[1]["iou"]))
        for b, s in rows:
            r = "n/a" if s["iou"] is None else f"{s['iou']:.3f}"
            delta = ("" if s["iou"] is None or overall is None
                     else f"  ({s['iou'] - overall:+.3f} vs overall)")
            lines.append(f"    {b:<16} n_img={s['n_img']:<5} gt_px={s['gt_px']:<9} IoU={r}{delta}")
    return "\n".join(lines) or "(no style strata)"


def fmt_dossier(i: int, d: dict) -> str:
    seg = d["segmentation"]
    lines = [f"### {i}. {d['file_name']}"
             f"   (fixing this image alone would raise val IoU by "
             f"{d['repair_gain']:+.4f}"
             + (f"; this image contains NO {d.get('label') or 'target'}"
                if d.get("label") == "negative" else "") + ")",
             f"    READ THIS PHOTOGRAPH:  {d['image_path']}",
             *([f"    READ THIS OUTLINE (same frame, the target's ground-truth boundary traced in "
                f"magenta -- there is no crop, this fork has no per-instance unit to crop to):  "
                f"{d['crop_path']}"]
               if d.get("crop_path") else []),
             f"    target: {seg['gt_px']} px present, {seg['inter_px']} px found "
             f"({(seg.get('coverage') if seg.get('coverage') is not None else 0.0):.0%} of it), "
             f"IoU {seg.get('iou')}",
             f"    the model also painted {seg['fp_px']} px that are NOT the target "
             f"({seg['pred_px']} px predicted in total)"]
    if d.get("axes"):
        lines.append("    measured: " + ", ".join(f"{k}={v}" for k, v in d["axes"].items()))
    if d.get("style"):
        s = d["style"]
        lines.append(f"    captured as: {s.get('style_prompt', '(not recorded)')}")
        if s.get("style_notes"):
            lines.append(f"      {s['style_notes']}")
        facets = {k: v for k, v in s.items() if k not in ("style_prompt", "style_notes")}
        if facets:
            lines.append("      " + "  ".join(f"{k}={v}" for k, v in facets.items()))
    return "\n".join(lines)


QWEN_CASE_PROMPT_TMPL = (
    "You are looking at a real photograph (first image) and, if present, the SAME frame with the "
    "target's ground-truth boundary traced in magenta (second image — this segmentation fork has "
    "no per-instance crop; a case with NO second image contains no target at all and is listed "
    "because the model painted pixels that are not the target). Measured facts about this case:\n\n"
    "{facts}\n\n"
    "In 2-4 sentences, describe what you actually SEE about how the target sits in this scene — "
    "placement, occlusion, distance, lighting, clutter — or, for a no-target case, what the model "
    "most plausibly mistook for one; anything a table of numbers could not tell you. Then say "
    "plainly whether this looks like a genuinely hard case (the target is barely visible even to "
    "you, or the look-alike genuinely confusable) or a plainly visible one the model should have "
    "got. Be concrete to THIS picture, not generic advice. Reply with prose only, no JSON."
)



def image_prompt_head(cls_display: str, it: int, eval_result: dict, doc: dict) -> list[str]:
    """The image agent's synthesis prompt, up to its cases."""
    return [
        f"Class: '{cls_display}'. Iteration {it}.",
        f"val IoU={eval_result.get('iou')}  pixel_precision={eval_result.get('pixel_precision')}  "
        f"pixel_recall={eval_result.get('pixel_recall')}  (TP={eval_result['tp_px']}px "
        f"FP={eval_result['fp_px']}px FN={eval_result['fn_px']}px over "
        f"{eval_result['n_positive']} positive images)",
        "",
        "You are the image-level analyst of a synthetic-data segmentation loop. A separate vision "
        "pass already looked at each of the worst-performing real validation images below — you did "
        "not see the pixels yourself, so treat each VISUAL OBSERVATION as a trustworthy report of "
        "what that picture actually shows.",
        "",
        "An image can be listed for either of two opposite reasons, and the numbers on each case "
        "tell you which: the model MISSED the target (low coverage), or it found the target and "
        "also painted large areas that are NOT the target (high coverage, many fp_px). Some cases "
        "contain no target at all and are here purely for the second reason — they are marked. "
        "Those need opposite responses from you, so read the numbers before generalising.",
        "",
        f"## THE {len(doc['worst'])} WORST CASES (largest repair_gain first, out of "
        f"{doc['n_images_with_misses']} imperfect images)",
    ]


# ---- the run's reports (reagent/loop.py)
def outcome(val: dict, held: dict) -> dict:
    """The metric fields of an iteration's outcome in the journal."""
    return {"val_iou": val["AP"], "val_pixel_accuracy": val.get("pixel_accuracy"),
            "heldout_iou": held["AP"], "heldout_pixel_accuracy": held.get("pixel_accuracy")}


def weakest(strata: dict) -> list:
    """iteration.md's weakest strata: the five lowest IoUs over >= 10 images."""
    return sorted(
        ((ax, b, v) for ax, bins in strata.items()
         for b, v in bins.items() if v["n_img"] >= 10 and v["iou"] is not None),
        key=lambda t: t[2]["iou"])[:5]


def evaluation_md(val: dict, held: dict, verdict: dict, worst: list, eval_result: dict) -> str:
    """iteration.md's Evaluation section."""
    return (f"val_IoU={val['AP']} (pixacc={val.get('pixel_accuracy')}) "
            f"heldout_IoU={held['AP']} "
            f"(pixacc={held.get('pixel_accuracy')})\n"
            f"POOL {verdict['decision'].upper()}: {verdict['reason']}\n"
            f"next iteration inherits iters {verdict['next_pool_iters'] or '(none)'}"
            f"\nweakest strata (n>=10): "
            + "; ".join(f"{ax}/{b} IoU={v['iou']} (n_img={v['n_img']})"
                        for ax, b, v in worst))
