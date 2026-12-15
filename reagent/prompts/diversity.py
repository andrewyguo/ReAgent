"""How diverse one iteration's authored scenes are: `1_prompts/prompt_diversity.yaml`.

A scene's VENUE is its opening phrase up to the first word that starts describing what is in or
around the place, with articles and state adjectives dropped ("a busy hotel lobby at check-in" ->
"hotel lobby"). The file counts distinct venues, how often each was reused, and distinct openings.
Descriptive only: nothing reads it back.
"""
from __future__ import annotations

import glob
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

# Words describing the STATE of a place rather than which place it is.
STATE = set("""busy crowded cluttered chaotic dense dimly lit large small bustling cramped packed
messy congested narrow quiet empty spacious tight dark bright active deep wide dingy worn old new
modern half-empty overcrowded disorganized untidy tidy noisy hectic grimy dusty tiny huge vast
sterile pristine immaculate gleaming bare partially fully brightly poorly badly heavily""".split())

# Where the venue phrase ends: the first word describing what is IN or AROUND the venue.
CUT = set("""at during with in on after before near under over for and that where while as from by
inside outside around through filled lined stacked covered littered strewn holding containing being
having its their of to just right mid""".split())

MAX_WORDS = 4          # cap, so a runaway clause cannot become a venue
TOP_REUSED = 5         # how many of the most-reused venues to name in the file

FILENAME = "prompt_diversity.yaml"


def venue_of(text: str) -> str:
    """The canonical venue of one scene."""
    head = re.split(r"[,:;]", text or "")[0]
    words = [w for w in (re.sub(r"[^a-z0-9-]", "", x.lower()) for x in head.split()) if w]
    if words and words[0] in ("a", "an", "the"):
        words = words[1:]
    while words and words[0] in STATE:
        words = words[1:]
    out = []
    for w in words:
        if w in CUT or w.startswith("mid-") or len(out) >= MAX_WORDS:
            break
        out.append(w)
    return " ".join(out) or "(unparsed)"


def opening_key(text: str) -> str:
    """The first three words after a leading article: a stricter view that moves with surface
    variety rather than with places."""
    words = [w for w in (re.sub(r"[^a-z0-9-]", "", x.lower()) for x in (text or "").split()) if w]
    if words and words[0] in ("a", "an"):
        words = words[1:]
    return " ".join(words[:3])


def scene_texts(prompts_yaml: Path) -> dict[str, str]:
    """scene_id -> unstyled scene text (a capture-style prefix must not become part of a venue)."""
    d = yaml.safe_load(prompts_yaml.read_text()) or {}
    scenes: dict[str, str] = {}
    for e in d.get("prompts") or []:
        sid = e.get("scene_id") or e.get("id")
        if sid is not None:
            scenes.setdefault(str(sid), e.get("text_unstyled") or e.get("text") or "")
    return scenes


def summarize(prompts_dir: Path) -> dict:
    """The diversity block for one iteration's `1_prompts/` folder."""
    prompts_dir = Path(prompts_dir)
    pf = prompts_dir / "prompts.yaml"
    scenes = scene_texts(pf)
    venues = [venue_of(t) for t in scenes.values()]
    counts = Counter(venues)
    hist = Counter(counts.values())              # {times a venue was used: how many venues}

    # None, not 0, when there are no call records: "not looked" differs from "nothing failed".
    result_files = sorted(glob.glob(str(prompts_dir / "batch_*.result.yaml")))
    unparsed = None
    if result_files:
        unparsed = 0
        for f in result_files:
            for a in (yaml.safe_load(Path(f).read_text()) or {}).get("attempts") or []:
                unparsed += 0 if a.get("parsed") else 1

    # The knobs that steer diversity, read off the recorded requests (params.yaml).
    params = [yaml.safe_load(Path(f).read_text()) or {}
              for f in sorted(glob.glob(str(prompts_dir / "batch_*.params.yaml")))]
    temps = sorted({p.get("temperature") for p in params} - {None})
    temperature = temps[0] if len(temps) == 1 else (temps or None)
    gists = sorted({any(str(s.get("heading", "")).startswith("PROMPTS ALREADY WRITTEN")
                        for s in (p.get("sections") or []))
                    for p in params if p.get("sections")})
    show_written_gists = gists[0] if len(gists) == 1 else (gists or None)

    itr = (yaml.safe_load(pf.read_text()) or {}).get("iter")
    return {
        "iter": itr,
        "written_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scenes": len(scenes),
        "venues": len(counts),
        "repeat_scenes": len(venues) - len(counts),
        "venue_use": {"1x": hist.get(1, 0), "2x": hist.get(2, 0), "3x": hist.get(3, 0),
                      "4x_plus": sum(c for times, c in hist.items() if times >= 4)},
        "opening_keys": len({opening_key(t) for t in scenes.values()}),
        "unparsed_attempts": unparsed,
        "temperature": temperature,
        "show_written_gists": show_written_gists,
        "most_reused": [{"venue": v, "scenes": c}
                        for v, c in counts.most_common(TOP_REUSED) if c > 1],
    }


_HEADER = """\
# Prompt diversity for this iteration's authored scenes — reagent/prompts/diversity.py.
#
# venues            distinct places, after stripping state adjectives ("a busy hotel lobby at
#                   check-in" -> "hotel lobby"). HIGHER IS BETTER, but 100 is not the target: some
#                   reuse is fine, and what this catches is CONCENTRATION.
# venue_use         how many venues were used by exactly 1 / 2 / 3 / 4+ scenes. Sums to `venues`.
#                   The 4x_plus count is the one to watch — it is where degeneracy shows first.
# repeat_scenes     scenes set in a venue another scene already used (scenes - venues).
# opening_keys      distinct first-3-words; moves with surface variety rather than with places.
# unparsed_attempts model calls that came back unreadable and had to be resent (null = not recorded).
#
# THE TWO KNOBS THAT STEER THESE NUMBERS, both read off the recorded requests (batch_NN.params.yaml)
# rather than off the config, so this file explains its own numbers years later:
# temperature        the sampler. 0.9 is the earlier default; 1.3 is the diversity arm (the paper's).
# show_written_gists whether each call was shown `# PROMPTS ALREADY WRITTEN IN EARLIER BATCHES`,
#                    detected as that section's presence in the payload's own section index. FALSE
#                    is the DIVERSE setting: the section supplies ~1400 tokens of scene openings
#                    under a negation the model does not obey. A list rather than a scalar for
#                    either field means the batches of one iteration disagreed.
#
# Normal spread on the committed config, run 5x unchanged: 32-62 venues (sd 11.4). One iteration's
# number means little on its own — read the trend. See this module's docstring.
"""


def write_prompt_diversity(prompts_dir: Path) -> Path:
    """Write `prompt_diversity.yaml` into task 1's folder. Returns the path."""
    prompts_dir = Path(prompts_dir)
    out = prompts_dir / FILENAME
    out.write_text(_HEADER + yaml.safe_dump(summarize(prompts_dir), sort_keys=False, width=100,
                                            allow_unicode=True))
    return out
