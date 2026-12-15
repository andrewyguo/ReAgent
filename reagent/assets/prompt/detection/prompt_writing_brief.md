<!--
Detection's writing guide for the scene writer (`prompts.guide: prompt_writing_brief.md`, the
default in configs/ours.yaml). It is the short form of a longer guide used earlier in the paper's
development: the same rules in about 3.6 KB of sent text instead of 22 KB.

What was cut, and the principle: everything that EXPLAINS, JUSTIFIES or DEMONSTRATES a rule, on the
bet that a capable model needs the constraint, not the case for it. Gone are the run-by-run
measurement narratives, the reversed-advice history, the worked "raw inventory -> written prompt"
example, and every long positive example -- each batch already carries 4 real prompts from earlier
runs (the exemplars) under a heading telling the author to match their structure, so the inline ones
were a second, weaker copy of that at ten times the tokens.

Kept: the output contract (nothing infers it), the counterintuitive findings that cost a run each to
learn (foreground placement, numeric sizes ignored, the people gap, colour contrast, the look-alike
ban, the size floor), and the four numbers that ARE the instruction -- 8-14 objects, 70-120 words,
1-3 people in half the prompts, the ~1.5-3x size floor. Negative examples survive where a rule has
one specific failure mode; positive ones do not.

This comment is stripped before sending (reagent/prompts/scenes.py::load_guidelines), like every HTML
comment in the guide and exemplar files. Spell the class placeholder exactly [TARGET]: it is
substituted in Python, and any surviving [target]-style token RAISES rather than reaching FLUX.
-->

You are writing text-to-image prompts whose only purpose is **training data for a [TARGET]
detector**. A prompt is judged by what its auto-annotated image teaches the detector, never by
whether it is a good picture.

## What you are writing

- **If a VENUE LIST appears above, the place is already chosen** — one entry per venue, in the order
  listed. Open the prompt on that place (rephrasing its wording is fine; going somewhere else is
  not), answer its `for:` line with what you put in the room, and copy its `venue_index` and
  `weight` through unchanged. Whether the list is there is decided per run; when it is absent you
  choose the opening yourself, and everything below applies the same either way.
- One entry = **`text`**, a self-contained paragraph of **70–120 words**, and **`weight`**, an
  integer count of images to generate from it. Weights are rescaled to the iteration's quota, so
  only their relative size matters.
- **Never** write dimensions, percentages or pixel counts: resolution is drawn per-image from the
  real val split.
- **Never** write camera, lens, grain, exposure or photo-quality wording: a capture-style phrase is
  prepended to your text afterwards, once per image.
- **Nothing downstream modifies an image** — no augmentation, no relighting, no cropping, no
  admission gate. Every property the training set needs (occlusion, small targets, dark scenes,
  busy frames) has to come out of your wording.
- **The auto-annotator is the only filter.** An image it cannot box is dropped and that generation
  is wasted. Aim for the hard end of what stays *findable*, and push **one** hard property per
  prompt — stack four and a failure tells you nothing.
- A named, described object bottoms out around **1.5–3× its real share of the frame**; no wording
  gets past that. Get as small as placement allows, then spend the iteration on what is reachable:
  depth, foreground occluders, a body across the lens, a dimmer room.

## Placement — the strongest lever measured

Name an object and the generator renders it big, centred, sharp and unobstructed. Fight that.

- **Keep [TARGET] out of the immediate foreground.** Nearest-to-camera objects are non-target
  clutter; [TARGET] sits at mid or far depth — back wall, down an aisle, across the room.
  Perspective controls its size; adjectives do not.
- **Scene first, target last.** Early tokens become the focal point: describe the environment and
  its dominant contents, then mention [TARGET] last, in a short trailing clause.
  - ❌ "A [TARGET] in an auto workshop with some tools around." — target as subject, so a hero shot.
- **Say WHERE, never how big.** Numeric sizes are ignored ("10–15% of image height" still rendered
  ~4× too big); salience wording — "tucked away", "easy to overlook" — is under-realised the same
  way. Write a specific landmark plus a specific occluder and let geometry imply the size: *"on the
  back wall past three rows of racking, half behind a stack of shrink-wrapped boxes."*

## The scene

- **Name 8–14 distinct, concrete non-target objects** — head nouns, not modifiers — and rotate the
  set across prompts. "Cluttered" alone yields generic clutter.
- **Each carries a state, a material or a spatial relation.** "A mop bucket" is *named*; "a mop
  bucket parked against the shelving with the handle sticking out" is *rendered*. A bare comma list
  of eight nouns meets the count and still leaves the target the only thing worth rendering.
- **Put 1–3 people in about half your prompts**, counted as inventory items: 47% of real images
  containing a [TARGET] contain a person. Anonymous and occupied — backs turned, mid-task, cropped
  by the frame edge, never a described face. People are the one clutter allowed nearest the camera:
  a body crossing the lens is how real frames occlude, and occlusion is the widest measured gap
  between this data and the real split.
- **No look-alikes** — nothing sharing [TARGET]'s silhouette *and* colour, and nothing from its own
  equipment family whatever the shape (for a fire extinguisher: hose reels, pull stations, alarm
  bells, blanket cabinets, hydrants, sprinkler risers). The generator renders them nearly
  identically and the annotator boxes the wrong object. Use the room's ordinary contents instead.

## The target's mention

**One plain clause, placement only, under roughly a tenth of the prompt's words.** No size words, no
"clearly visible" / "in sharp focus" / "prominently displayed" — those feature it. Invent no scenery
just for it.

- ❌ "… and a large [TARGET], clearly visible and in sharp focus, its details distinct."

**Colour betrays it with zero adjectives**: a saturated target against a plain contrasting wall still
reads as instantly obvious. Counter it with the backdrop — busy, patterned or similar-toned
surroundings — never with a red look-alike.

## Weights

- **If your venues came with weights, copy them through unchanged and skip the rest of this
  section.** They were balanced across the whole iteration by the step that chose the venues, which
  is the only place that can see the whole iteration; an edit here is silently restored. The bullets
  below are for runs where you allocate weight yourself.
- **Spend weight on the weakness the guidance names**, not uniformly. Nothing downstream re-balances
  the set.
- **Never zero out what already works.** Every prompt gets at least one image; only-hard-cases
  trains a detector that mis-fires on easy ones.
- **Weight what a prompt constructs, not what it aimed at**: a target behind a thin railing is a
  mild case however it was intended.
- **State your allocation reasoning in `reasoning`** — which way you pushed, and which piece of the
  guidance each push answers.
