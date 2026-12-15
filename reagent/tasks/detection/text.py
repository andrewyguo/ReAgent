"""Detection's wording: the lines of the agents' tasks and the run's reports that name its metric
(COCO AP for the pool verdict; recall per GT box at confidence 0.25 for ModelFeedback) and its unit
(boxes). Verbatim from the paper's detection harness. Segmentation's counterpart is
reagent/tasks/segmentation/text.py; the shared lines are in reagent/feedback/.
"""
from __future__ import annotations

from .evidence import CONF

METRIC = "AP"                       # the verdict's metric, as printed and in RUN.md
METRIC_KEY = "AP"                   # pool_state.json and the history: accepted_val_AP, val_AP
SUMMARY_KEY = "AP"                 # the evaluation summary's key holding the metric
STYLE_OVERALL_KEY = "overall_recall"
STYLE_STRATA_HEADING = "RECALL BY CAPTURE STYLE"
STYLE_CELLS_NOTE = ("(cells at least 0.05 below the overall recall with n>=15, worst first. The phrases are "
                    "real capture descriptions of real val images in that cell — the style-writing step will "
                    "work from these.)\n\n")
NO_STYLE_CELLS = "(no cell is far enough below the overall recall to be worth targeting)"
OVERALL_WORD = "recall"             # console lines only
# the pool verdict's reason and the POOL VERDICT section
VERDICT_METRIC = "val AP"
VERDICT_SCORE = "AP"
VERDICT_UNAVAILABLE = "val_AP unavailable"
BAR_METRIC = "val AP"
# whether the diagnosis agent's standing prompt ends with a newline (as the paper's harness sent it)
DIAGNOSIS_PROMPT_NEWLINE = True
# the diagnosis agent's strata section
STRATA_HEADING = "STRATIFIED RECALL ON THE REAL VAL SPLIT"
STRATA_NOTE = ""


def overall(eval_result: dict):
    """What the strata and the style cells are compared with: the overall recall."""
    return eval_result.get("recall")


def headline(val_ap, heldout_ap, eval_result: dict) -> str:
    """The diagnosis agent's HEADLINE, before init_from and the history."""
    return (f"val_AP={val_ap}  heldout_AP={heldout_ap}\n"
            f"val recall@{CONF}={eval_result['recall']}  precision={eval_result['precision']}  "
            f"F1={eval_result.get('f1')}  "
            f"(TP={eval_result['TP']} FP={eval_result['FP']} n_gt={eval_result['n_gt_boxes']})")


def working_note(eval_result: dict) -> str:
    return f"(strata at or above the overall recall {eval_result['recall']}, with n>=10)\n\n"


def fmt_strata(strata: dict) -> str:
    lines = []
    for ax, bins in strata.items():
        parts = [f"{b}: recall={v['recall']} (n={v['n']} boxes"
                 + (f"/{v['n_img']} imgs" if v.get("n_img") is not None else "") + ")"
                 for b, v in bins.items() if v["n"]]
        if parts:
            lines.append(f"- {ax}: " + " | ".join(parts))
    return "\n".join(lines)


def fmt_deltas(cur: dict, prev: dict | None, band: float) -> str:
    """Per-stratum recall change against the previous iteration, worst regression first."""
    if not prev:
        return "(no previous iteration to compare against)"
    rows = []
    for ax, bins in cur.items():
        for b, v in bins.items():
            p = (prev.get(ax) or {}).get(b) or {}
            if v.get("recall") is None or p.get("recall") is None or not v.get("n"):
                continue
            d = v["recall"] - p["recall"]
            # every row is kept, but one of fewer than 10 boxes may not claim a direction
            tag = ("n<10, not a signal" if v["n"] < 10 else
                   "REGRESSED" if d <= -band else "IMPROVED" if d >= band else "flat")
            rows.append((d, f"  {ax}/{b}: {p['recall']} -> {v['recall']} "
                            f"{d:+.3f}  {tag}  n={v['n']}"))
    if not rows:
        return "(no stratum measurable in both iterations)"
    return "\n".join(line for _, line in sorted(rows, key=lambda t: t[0]))


def fmt_strengths(strata: dict, overall: float | None, min_n: int = 10) -> str:
    """The strata at or above the model's own overall recall: what is working."""
    if overall is None:
        return "(no overall recall to compare against)"
    rows = [(v["recall"], f"  {ax}/{b}: recall={v['recall']} (n={v['n']})")
            for ax, bins in strata.items() for b, v in bins.items()
            if v.get("recall") is not None and v["n"] >= min_n and v["recall"] >= overall]
    if not rows:
        return f"(no stratum with n>={min_n} is at or above the overall recall {overall})"
    return "\n".join(line for _, line in sorted(rows, key=lambda t: -t[0])[:12])


def extra_sections(eval_result: dict) -> list:
    """ModelFeedback sections after the strata: none."""
    return []


def style_headline(eval_result: dict) -> str:
    """The style agent's HEADLINE."""
    return (f"val recall@{CONF}={overall(eval_result)}  precision={eval_result.get('precision')}  "
            f"F1={eval_result.get('f1')}  (TP={eval_result['TP']} FP={eval_result['FP']} "
            f"n_gt={eval_result['n_gt_boxes']})")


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


def fmt_dossier(i: int, d: dict) -> str:
    """One case: the two paths to open, then what is already measured about the image."""
    det = d["detection"]
    lines = [f"### {i}. {d['file_name']}   (missed area {d['severity']:.4f} of the frame)",
             f"    READ THIS PHOTOGRAPH:  {d['image_path']}",
             *([f"    READ THIS CROP of the largest missed target:  {d['crop_path']}"]
               if d.get("crop_path") else []),
             f"    targets: {det['n_gt']} present, {det['n_hit']} found, {det['n_missed']} MISSED",
             f"    detector also fired {det['n_fp']} time(s) elsewhere in this image "
             f"({det['n_pred']} predictions, best confidence {det['max_conf']})"]
    for j, m in enumerate(d["missed"], 1):
        lines.append(f"    missed target {j}: "
                     + ", ".join(f"{k}={v}" for k, v in m.items()))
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
    "You are looking at a real photograph (first image) and a zoomed crop centred on a target an "
    "object detector MISSED (second image, if present). Measured facts about this case:\n\n"
    "{facts}\n\n"
    "In 2-4 sentences, describe what you actually SEE about how the missed target sits in this "
    "scene — placement, occlusion, distance, lighting, clutter — anything a table of numbers could "
    "not tell you. Then say plainly whether this looks like a genuinely hard case (the target is "
    "barely visible even to you) or a plainly visible target the detector should have caught. Be "
    "concrete to THIS picture, not generic advice. Reply with prose only, no JSON."
)


def image_prompt_head(cls_display: str, it: int, eval_result: dict, doc: dict) -> list[str]:
    """The image agent's synthesis prompt, up to its cases."""
    return [
        f"Class: '{cls_display}'. Iteration {it}.",
        f"val recall@{CONF}={eval_result.get('recall')}  precision={eval_result.get('precision')}  "
        f"F1={eval_result.get('f1')}  (TP={eval_result['TP']} FP={eval_result['FP']} "
        f"n_gt={eval_result['n_gt_boxes']})",
        "",
        "You are the image-level analyst of a synthetic-data detection loop. A separate vision pass "
        "already looked at each of the worst-performing real validation images below — you did not "
        "see the pixels yourself, so treat each VISUAL OBSERVATION as a trustworthy report of what "
        "that picture actually shows.",
        "",
        f"## THE {len(doc['worst'])} WORST CASES (worst missed-area first, out of "
        f"{doc['n_images_with_misses']} images with any missed target)",
    ]


# ---- the run's reports (reagent/loop.py)
def outcome(val: dict, held: dict) -> dict:
    """The metric fields of an iteration's outcome in the journal."""
    return {"val_AP": val["AP"], "val_AP50": val.get("AP50"),
            "heldout_AP": held["AP"], "heldout_AP50": held.get("AP50")}


def weakest(strata: dict) -> list:
    """iteration.md's weakest strata: the five lowest recalls with n >= 10."""
    return sorted(
        ((ax, b, v) for ax, bins in strata.items()
         for b, v in bins.items() if v["n"] >= 10 and v["recall"] is not None),
        key=lambda t: t[2]["recall"])[:5]


def evaluation_md(val: dict, held: dict, verdict: dict, worst: list, eval_result: dict) -> str:
    """iteration.md's Evaluation section."""
    return (f"val_AP={val['AP']} (AP50={val.get('AP50')}) "
            f"heldout_AP={held['AP']}\n"
            f"POOL {verdict['decision'].upper()}: {verdict['reason']}\n"
            f"next iteration inherits iters {verdict['next_pool_iters'] or '(none)'}"
            f"\nweakest strata (n>=10): "
            + "; ".join(f"{ax}/{b} recall={v['recall']} (n={v['n']})"
                        for ax, b, v in worst))
