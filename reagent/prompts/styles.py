"""WriteStyles: the capture styles of one iteration, and the exact per-image style mix.

With factorized prompts (the paper's method) the scene writer never sees a capture style. A
separate call on the same Qwen server turns last iteration's style analysis (the style agent's
`style_diagnosis.json`) into a weighted list of capture-style phrases ("Grainy phone photo of"), and
`mix_styles` deals those phrases out one per IMAGE: each scene's images take the next slots of a
shuffled exact multiset, so images per scene and images per style both land exactly. Every failure
path of the style writer falls back to the hand-maintained `assets/prompt/style_examples.yaml`,
which is also what iteration 1 uses (there is no analysis yet).

With unified prompts (`prompts.factorized: false`) the same analysis is instead folded into the
scene-writing call (`style_context_block`) and no mix happens.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

import yaml

from ..backends.qwen import LLMClient

STYLE_FILE = Path(__file__).resolve().parent.parent / "assets" / "prompt" / "style_examples.yaml"
_CONNECTIVES = ("of", "in", "inside", "from", "through", "at", "down", "across",
                "showing", "depicting", "featuring", "capturing", "into", "onto", "along")
_WARNED: set[str] = set()

MIN_STYLES, MAX_STYLES = 8, 30
MAX_PHRASE_WORDS = 24


# ---------------------------------------------------------------- the hand-maintained styles + mix
def load_styles(path=None) -> list[dict]:
    """[{phrase, weight}] from style_examples.yaml, skipping blanks and non-positive weights; a
    repeated phrase has its weights summed into its first occurrence."""
    p = Path(path) if path else STYLE_FILE
    if not p.exists():
        return []
    d = yaml.safe_load(p.read_text()) or {}
    out: list[dict] = []
    seen: dict[str, dict] = {}
    for e in (d.get("styles") or []):
        phrase = str((e or {}).get("phrase") or "").strip()
        weight = float((e or {}).get("weight") or 0)
        if not phrase or weight <= 0:
            continue
        if phrase in seen:
            print(f"[styles] '{phrase}' appears twice in {p.name} — summing its weights", flush=True)
            seen[phrase]["weight"] += weight
            continue
        seen[phrase] = {"phrase": phrase, "weight": weight}
        out.append(seen[phrase])
    return out


def join(phrase: str, text: str) -> str:
    """`phrase` + scene text as one sentence: a phrase not ending in a connective gets " of", and
    the scene's leading article is lowercased."""
    phrase = phrase.strip().rstrip(",")
    if phrase.split()[-1].lower() not in _CONNECTIVES:
        if phrase not in _WARNED:
            print(f"[styles] '{phrase}' has no trailing connective — joining with ' of'", flush=True)
            _WARNED.add(phrase)
        phrase += " of"
    text = text.strip()
    first = text.split(" ", 1)[0]
    if first.lower() in ("a", "an", "the"):          # only the article — never a proper noun
        text = text[0].lower() + text[1:]
    return f"{phrase} {text}"


def image_slots(total: int, styles: list[dict], rng) -> list[str]:
    """`total` phrases, one per image, in shuffled order, each style holding exactly its weighted
    share (largest remainder)."""
    if total <= 0 or not styles:
        return []
    weights = [s["weight"] for s in styles]
    share = [w / sum(weights) * total for w in weights]
    counts = [int(s) for s in share]
    rest = total - sum(counts)
    for i in sorted(range(len(styles)), key=lambda i: -(share[i] - counts[i]))[:rest]:
        counts[i] += 1
    slots = [s["phrase"] for s, c in zip(styles, counts) for _ in range(c)]
    rng.shuffle(slots)
    return slots


def mix_styles(entries: list, seed, styles: list | None = None) -> tuple[list, dict]:
    """Expand each scene (weights already normalized to the quota) into one entry per style its
    images drew: id `p003s07` = scene p003 with style 7 of the list, keeping `scene_id`, `style`
    and `text_unstyled`. Total weight is unchanged. Idempotent on already-styled entries.
    Returns (entries, {n_scenes, n_prompts, n_skipped, n_images, styles_per_scene, distribution})."""
    styles = load_styles() if styles is None else styles
    entries = list(entries or [])
    if not styles or not entries:
        return entries, {"n_scenes": len(entries), "n_prompts": len(entries),
                         "n_skipped": len(entries), "n_images": 0,
                         "styles_per_scene": {}, "distribution": {}}

    def styleable(e) -> bool:
        return not e.get("text_unstyled") and bool((e.get("text") or "").strip())

    def images(e) -> int:
        return max(1, int(e.get("weight") or 1))

    index = {s["phrase"]: i + 1 for i, s in enumerate(styles)}      # list order -> id suffix
    rng = random.Random(f"{seed}|styles")
    slots = image_slots(sum(images(e) for e in entries if styleable(e)), styles, rng)

    out, dist, per_scene, n_skipped, cursor = [], Counter(), [], 0, 0
    for i, e in enumerate(entries):
        if not styleable(e):
            out.append(e)
            n_skipped += 1
            continue
        sid = e.get("id") or f"p{i + 1:03d}"
        drawn = Counter(slots[cursor:cursor + images(e)])
        cursor += images(e)
        for phrase in sorted(drawn, key=lambda p: index[p]):
            out.append({"id": f"{sid}s{index[phrase]:02d}", "scene_id": sid,
                        "weight": drawn[phrase], "text": join(phrase, e["text"]),
                        "style": phrase, "text_unstyled": e["text"],
                        **({"cls": e["cls"]} if e.get("cls") else {})})
            dist[phrase] += drawn[phrase]
        per_scene.append(len(drawn))
    return out, {
        "n_scenes": len(entries), "n_prompts": len(out), "n_skipped": n_skipped,
        "n_images": cursor,
        "styles_per_scene": ({"mean": round(sum(per_scene) / len(per_scene), 2),
                              "min": min(per_scene), "max": max(per_scene)} if per_scene else {}),
        "distribution": dict(sorted(dist.items(), key=lambda kv: -kv[1]))}


# ---------------------------------------------------------------- the style writer
def _cells_block(prio: list) -> str:
    if not prio:
        return "(none named — spread the weight across the styles the val split actually contains)"
    return "\n".join(
        f"- {p['facet']}={p['bin']}  (recall {p.get('recall')} over n={p.get('n')} boxes in "
        f"{p.get('n_img')} images)\n    why: {p.get('why', '')}" for p in prio)


def _examples_block(examples: dict) -> str:
    if not examples:
        return "(none)"
    out = []
    for cell, phrases in examples.items():
        out.append(f"{cell}:")
        out += [f"    - {p}" for p in phrases]
    return "\n".join(out)


def build_prompt(cls_display: str, analysis: str, priorities: list, examples: dict,
                 n_styles: int, prev_achieved: dict, image_feedback: str = "") -> str:
    """The whole payload, written byte for byte to `styles.prompt.md`."""
    return f"""# YOUR ROLE

You write the CAPTURE-STYLE list for one iteration of a synthetic-data loop. Each phrase you write
is prefixed onto image-generation prompts describing scenes containing a {cls_display}, like this:

    "Grainy phone photo of" + "a boiler room: ..."  ->  "Grainy phone photo of a boiler room: ..."

You do NOT describe scenes, rooms, objects or the {cls_display} itself. You describe only how the
photograph was CAPTURED and RENDERED: the camera, the light level and colour, the sensor and
compression artifacts, the focus.

# WHY THIS ITERATION NEEDS PARTICULAR STYLES

A detector trained on the last iteration's images was evaluated on a real validation split whose
every image has been described along the same capture-style facets. This is the analysis of where it
is failing:

{analysis}

{("# WHAT THE WORST INDIVIDUAL IMAGES LOOKED LIKE" + chr(10) + chr(10) +
   "An agent looked at the specific real photographs the detector failed worst on, and wrote this "
   "about how they were captured:" + chr(10) + chr(10) + image_feedback + chr(10))
  if image_feedback else ""}
# THE CELLS TO TARGET

{_cells_block(priorities)}

# REAL CAPTURE DESCRIPTIONS OF REAL IMAGES IN THOSE CELLS

These are descriptions of actual validation photographs the detector is losing boxes on. Your
phrases should read like these — they are the register and the level of concrete optical detail to
aim for. Do not copy them verbatim; write phrases that would produce this kind of image.

{_examples_block(examples)}

# WHAT THE LAST ITERATION ACTUALLY GENERATED

(phrase -> number of images that drew it)

{json.dumps(prev_achieved, indent=2) if prev_achieved else "(nothing — first iteration)"}

# RULES

1. Write {n_styles} phrases. Every one must END IN A CONNECTIVE WORD -- "of", "in", "inside",
   "showing" -- because the scene text is appended directly to it.
2. 4 to {MAX_PHRASE_WORDS} words each. Name concrete, visible optical and sensor traits and the
   light level. No scene nouns, no mood words, no "beautiful"/"atmospheric"/"striking".
3. `weight` is an integer and is that phrase's SHARE OF THE ITERATION'S IMAGES. They need not sum to
   anything; they are normalised. Put the weight where the deficits are, but DO NOT put it all
   there: a pool made entirely of one capture style will lose the styles it already handles. Keep a
   spread that still resembles the real split.
4. Cover the targeted cells, but also keep phrases for the ordinary, clean, well-lit cases -- those
   are most of the real split.
5. `targets` names the cells a phrase is aimed at, as "facet=bin" strings, or [] for a general one.

# OUTPUT FORMAT

Strict YAML, nothing before or after it:

```yaml
styles:
  - phrase: Dim high-ISO phone photo, crushed shadows and smeared detail, inside
    weight: 8
    targets: [lighting_render=low_light, degradation=smearing]
  - phrase: Clean evenly lit interior photo, neutral balance, sharp throughout, of
    weight: 12
    targets: []
```
"""


def _parse(raw: str) -> list | None:
    """The `styles:` list out of a reply, tolerating a fence. None if nothing usable."""
    txt = raw.strip()
    m = re.search(r"```(?:yaml)?\s*(.*?)```", txt, re.DOTALL)
    if m:
        txt = m.group(1)
    try:
        doc = yaml.safe_load(txt)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(doc, dict):
        doc = doc.get("styles")
    return doc if isinstance(doc, list) else None


def validate(entries: list) -> tuple[list, list]:
    """(kept, complaints). Unusable entries are dropped, not repaired: no trailing connective, a
    non-positive weight, too many words. Duplicate phrases are summed."""
    kept, bad = [], []
    for i, e in enumerate(entries or []):
        if not isinstance(e, dict):
            bad.append(f"[{i}] not a mapping")
            continue
        phrase = str(e.get("phrase") or "").strip().rstrip(",")
        try:
            weight = float(e.get("weight"))
        except (TypeError, ValueError):
            bad.append(f"[{i}] weight={e.get('weight')!r} is not a number")
            continue
        if not phrase:
            bad.append(f"[{i}] empty phrase")
            continue
        if weight <= 0:
            bad.append(f"[{i}] weight {weight} <= 0: {phrase!r}")
            continue
        words = phrase.split()
        if words[-1].lower() not in _CONNECTIVES:
            bad.append(f"[{i}] no trailing connective: {phrase!r}")
            continue
        if len(words) > MAX_PHRASE_WORDS + 4:
            bad.append(f"[{i}] {len(words)} words (max ~{MAX_PHRASE_WORDS}): {phrase!r}")
            continue
        tgt = e.get("targets") or []
        kept.append({"phrase": phrase, "weight": weight,
                     "targets": [str(t) for t in tgt] if isinstance(tgt, list) else []})
    seen = {}
    for e in kept:
        if e["phrase"] in seen:
            seen[e["phrase"]]["weight"] += e["weight"]
            bad.append(f"duplicate phrase summed: {e['phrase']!r}")
        else:
            seen[e["phrase"]] = e
    return list(seen.values()), bad


def write_styles(path: Path, it: int, entries: list, source: str, model: str | None,
                 complaints: list, prompt_chars: int | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(
        {"iter": it, "source": source, "model": model, "n_styles": len(entries),
         "rejected": complaints, "prompt_chars": prompt_chars,
         "styles": entries}, sort_keys=False, width=100, allow_unicode=True))


def write_style_in(run, it: int, prev_style: dict | None) -> None:
    """Archive the style direction this iteration was given into `generate_stage/inputs/
    style_in.md` (nothing reads it back). Written every iteration, including those without an
    analysis."""
    src = (f"iter_{it - 1}/diagnosis_stage/outputs/style_diagnosis.json" if it > 1
           else "(none — iteration 1)")
    head = (f"<!-- ARCHIVAL COPY of the capture-style direction into iter_{it}; source: {src}. The "
            f"style writer took the same values from memory, not from this file. The full payload it "
            f"was sent is intermediate/1_prompts/styles.prompt.md. -->\n\n"
            f"# Capture-style direction into iteration {it}\n\n")

    analysis = ((prev_style or {}).get("analysis") or "").strip()
    if not analysis:
        reason = ("Iteration 1 has no previous iteration to analyse — the style analysis lags one "
                  "iteration by construction." if it == 1 else
                  f"No usable style analysis arrived from iteration {it - 1}.")
        run.style_in_path(it).write_text(
            f"{head}NO GENERATED STYLES THIS ITERATION.\n\n{reason} The capture styles came from the "
            f"hand-maintained `reagent/assets/prompt/style_examples.yaml` instead.\n")
        return

    prio = (prev_style or {}).get("priorities") or []
    cells = "\n".join(
        f"- **{p.get('facet')}={p.get('bin')}** — recall {p.get('recall')} over n={p.get('n')} "
        f"boxes in {p.get('n_img')} images\n    {p.get('why', '')}" for p in prio) or "(none named)"
    why = ((prev_style or {}).get("why") or "").strip()
    run.style_in_path(it).write_text(
        f"{head}## The analysis this iteration's styles were written from\n\n{analysis}\n\n"
        f"## The cells it was told to target\n\n{cells}\n"
        + (f"\n## How the style agent chose those cells\n\n{why}\n" if why else "")
        + f"\nThe styles actually produced from this: "
          f"`intermediate/1_prompts/styles.yaml`.\n")


def style_context_block(run, it: int, prev_style: dict | None, image_feedback: str = "") -> str:
    """Unified prompts: the capture-style direction folded into the scene-writing call instead of
    a separate style writer. Without an analysis (iteration 1) the hand-maintained phrases are
    offered as inspiration."""
    analysis = ((prev_style or {}).get("analysis") or "").strip()
    if not analysis:
        phrases = load_styles()
        if not phrases:
            return ""
        listed = "\n".join(f"  - {p['phrase']}" for p in phrases)
        return (
            "No trained-model style analysis exists yet (iteration 1, or none survived last "
            "iteration). Vary the capture style across your scenes using phrases like these as "
            "inspiration, rather than defaulting to one clean studio look for all of them:\n\n"
            f"{listed}")
    prio = (prev_style or {}).get("priorities") or []
    examples = (run.read_json(run.style_eval_path(it - 1), {}) or {}).get("cell_examples") or {}
    parts = [
        "A detector trained on last iteration's images was evaluated on a real validation split "
        "whose every image has been described along capture-style facets. This is the analysis of "
        f"where it is failing:\n\n{analysis}",
        f"\nThe cells to target:\n\n{_cells_block(prio)}",
        "\nReal capture descriptions of real images in those cells — write in this register, this "
        "level of concrete optical detail, for the scene(s) you assign to these cells. Do not copy "
        f"them verbatim:\n\n{_examples_block(examples)}",
    ]
    if image_feedback:
        parts.append("\nWhat the worst individual real images looked like, from an agent that "
                     f"looked at them directly:\n\n{image_feedback}")
    return "\n".join(parts)


def generate_styles(run, it: int, prev_style: dict | None, prev_achieved: dict) -> list | None:
    """This iteration's weighted styles, or None to fall back to the hand-maintained file (no
    analysis to work from, an unreachable server, an unparseable reply, too few usable styles)."""
    scfg = run.cfg["styles"]
    try:
        write_style_in(run, it, prev_style)
    except Exception as e:  # noqa: BLE001 - an archival copy is never load-bearing
        print(f"[style] iter {it}: could not write style_in.md ({e!r}) — continuing.", flush=True)

    if not prev_style or not (prev_style.get("analysis") or "").strip():
        print(f"[style] iter {it}: no previous style analysis — using the hand-maintained "
              f"style file for this iteration.", flush=True)
        return None

    n_styles = int(scfg.get("n_styles", 20))
    img_fb = ""
    if run.feedback_image and it > 1:
        img_fb = ((run.read_json(run.image_diagnosis_path(it - 1), {}) or {})
                  .get("style_feedback") or "").strip()
    prompt = build_prompt(run.display, prev_style["analysis"],
                          prev_style.get("priorities") or [],
                          (run.read_json(run.style_eval_path(it - 1), {}) or {}).get(
                              "cell_examples") or {},
                          n_styles, prev_achieved, image_feedback=img_fb)
    task_dir = run.gen_task_dir(it, 1)
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "styles.prompt.md").write_text(prompt)

    client = LLMClient(run.llm_url, run.llm_model, timeout=float(run.cfg["prompts"]["timeout_s"]),
                       usage_tag="style_writing")
    entries, complaints = [], []
    for attempt in range(1, int(scfg.get("attempts", 2)) + 1):
        try:
            res = client.chat(prompt, max_tokens=int(scfg.get("max_tokens", 2048)),
                              temperature=float(scfg.get("temperature", 0.7)))
        except Exception as e:  # noqa: BLE001
            complaints.append(f"attempt {attempt}: call failed {e!r}")
            continue
        (task_dir / f"styles.response.{attempt}.txt").write_text(res.get("text") or "")
        if res.get("finish_reason") == "length":
            complaints.append(f"attempt {attempt}: truncated at max_tokens")
        parsed = _parse(res.get("text") or "")
        if parsed is None:
            complaints.append(f"attempt {attempt}: no parseable `styles:` list")
            continue
        entries, bad = validate(parsed)
        complaints += [f"attempt {attempt}: {b}" for b in bad]
        if len(entries) >= MIN_STYLES:
            break
        complaints.append(f"attempt {attempt}: only {len(entries)} usable styles "
                          f"(need >= {MIN_STYLES})")
        entries = []

    if len(entries) < MIN_STYLES:
        write_styles(run.style_set_path(it), it, [], "failed", run.llm_model, complaints,
                     len(prompt))
        print(f"[style] iter {it}: style writing FAILED ({len(complaints)} problems) — falling "
              f"back to the hand-maintained style file. See {run.style_set_path(it)}", flush=True)
        return None

    if len(entries) > MAX_STYLES:
        complaints.append(f"kept the {MAX_STYLES} heaviest of {len(entries)} styles")
        entries = sorted(entries, key=lambda e: -e["weight"])[:MAX_STYLES]

    write_styles(run.style_set_path(it), it, entries, "generated", run.llm_model,
                 complaints, len(prompt))
    print(f"[style] iter {it}: wrote {len(entries)} generated capture styles "
          f"(weights {sum(e['weight'] for e in entries):g}) -> {run.style_set_path(it)}", flush=True)
    return entries
