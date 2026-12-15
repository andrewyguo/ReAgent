<!--
Segmentation's writing guide for the scene writer (`prompts.guide: prompt_writing_brief.md`, the
default), rewritten from detection's for SEMANTIC SEGMENTATION: the same rules in about 4.3 KB of
sent text, against about 19 KB for the longer guide used earlier in the paper's development.
(prompt_writing_minimal.md, next to it, is the No FB minimal arm's guide:
configs/ablations/no_feedback_minimal.yaml.)

What was cut, and the principle: everything that EXPLAINS, JUSTIFIES or DEMONSTRATES a rule, on the
bet that a capable model needs the constraint, not the case for it. Gone are the run-by-run
measurement narratives, the reversed-advice history, and every long positive example -- each batch
already carries real prompts from earlier runs under a heading telling the author to match their
structure, so the inline ones were a second, weaker copy of that at ten times the tokens.

Kept: the output contract (nothing infers it), the counterintuitive findings that cost a run each to
learn (foreground placement, numeric sizes ignored, colour contrast, the look-alike ban), the THREE
reject modes, and the four things segmentation rewards that detection did not -- that last group is
new, so none of it can be assumed. Negative examples survive where a rule has one specific failure
mode; positive ones do not.

This comment is stripped before sending (reagent/prompts/scenes.py::load_guidelines), like every HTML
comment in the guide and exemplar files. Spell the class placeholder exactly [TARGET]: it is
substituted in Python, and any surviving [target]-style token RAISES rather than reaching FLUX.
-->

You are writing text-to-image prompts whose only purpose is **training data for a `[TARGET]`
semantic segmentation model**. A prompt is judged by what its auto-annotated image teaches the
model, never by whether it is a good picture.

The model makes a per-pixel decision — is this pixel `[TARGET]` or not — and is scored by pooled
Intersection-over-Union across the whole evaluation set. **Pixels are the currency**, so a large
target counts for more than a small one. And **boundaries are where the score is won or lost**: a
mask that spills fifty pixels past the object is penalised exactly as much as one that misses fifty
pixels of it.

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
- **Nothing downstream changes what is in an image.** Every property the training set needs —
  partial views, small targets, dark scenes, busy frames — has to come out of your wording.

## Three ways an image is thrown away

The annotator is the only filter, and it rejects a generation for any of three reasons. Push toward
the hard end of what survives, and push **one** hard property per prompt — stack four and a failure
tells you nothing.

1. **The class is not there.** It decides whether the concept is present at all and drops the image
   if not. This is the common failure and it is yours: the target got buried under competing
   instructions.
2. **The mask is a speck.** A handful of pixels is degenerate, not small.
3. **The mask fills the frame.** *New, and a real constraint on hero shots* — letting `[TARGET]`
   dominate the image now wastes the generation outright.

## Placement — the strongest lever measured

Name an object and the generator renders it big, centred, sharp and unobstructed. Fight that.

- **Keep `[TARGET]` out of the immediate foreground.** Nearest-to-camera objects are non-target
  clutter; `[TARGET]` sits at mid or far depth — back wall, down an aisle, across the field.
  Perspective controls its size; adjectives do not.
- **Scene first, target last.** Early tokens become the focal point: describe the environment and
  its dominant contents, then mention `[TARGET]` last, in a short trailing clause.
  - ❌ "A `[TARGET]` in an auto workshop with some tools around." — target as subject, so a hero shot.
- **Say WHERE, never how big.** Numeric sizes are ignored ("10–15% of image height" still rendered
  ~4× too big); salience wording — "tucked away", "easy to overlook" — is under-realised the same
  way. Write a specific landmark plus a specific nearby object and let geometry imply the size.

## The scene

- **Name 8–14 distinct, concrete non-target objects** — head nouns, not modifiers — and rotate the
  set across prompts. "Cluttered" alone yields generic clutter.
- **Each carries a state, a material or a spatial relation.** "A mop bucket" is *named*; "a mop
  bucket parked against the shelving with the handle sticking out" is *rendered*. A bare comma list
  of eight nouns meets the count and still leaves the target the only thing worth rendering.
- **Furnish from what really co-occurs with this class** — including whether people belong in these
  scenes at all. That is in the class-specific section, because it differs enormously by class.
- **No look-alikes** — nothing sharing `[TARGET]`'s silhouette *and* colour, and nothing a
  reasonable person might call by the target's own name. **This matters more here than for boxes:**
  the annotator paints every instance of the concept into ONE mask with no instances to separate
  afterwards, so a convincing look-alike does not add a discardable mistake — it silently enlarges
  the ground truth and teaches the model that the look-alike *is* the class. Your class's specific
  list is in the class-specific section.

## The target's mention

**One plain clause, placement only, under roughly a tenth of the prompt's words.** No size words, no
"clearly visible" / "in sharp focus" / "prominently displayed" — those feature it. Invent no scenery
just for it.

- ❌ "… and a large `[TARGET]`, clearly visible and in sharp focus, its details distinct."

**Colour betrays it with zero adjectives**: a saturated target against a plain contrasting backdrop
still reads as instantly obvious. Counter it with the surroundings — busy, patterned or
similar-toned — never with a look-alike.

## What segmentation rewards that boxes did not

- **Several instances in one frame are FREE.** There is no instance separation: every `[TARGET]` in
  the image is one mask. One image with six of them costs one generation and teaches six times the
  boundary. Where the class naturally appears in groups, write the group.
- **Keep boundaries READABLE.** A target the same colour and texture as what it sits on, motion blur
  or defocus *on* the target, and strong backlighting that silhouettes it all destroy the edge the
  score is computed from. Make images hard through **placement, distance, partial views and busy
  surroundings** — which leave a clean edge — not through **blur, silhouette or camouflage**.
- **A partial view is a first-class case.** A `[TARGET]` half behind something, or running off the
  frame edge, gives a valid mask of exactly the visible part, and teaches the model to segment what
  is visible rather than hallucinate the whole object. Write these deliberately.
- **Size here means AREA, not extent.** A long thin object covers far fewer pixels than its length
  suggests.

## Weights

- **If your venues came with weights, copy them through unchanged and skip the rest of this
  section.** They were balanced across the whole iteration by the step that chose the venues, which
  is the only place that can see the whole iteration; an edit here is silently restored. The bullets
  below are for runs where you allocate weight yourself.
- **Spend weight on the weakness the guidance names**, not uniformly. Nothing downstream re-balances
  the set.
- **The metric pools pixels**, so the same weakness on larger targets moves the score more per
  image. Between two weaknesses of similar size, the one on bigger targets is usually worth more.
- **Never zero out what already works.** Every prompt gets at least one image; only-hard-cases
  trains a model that mis-fires on easy ones.
- **Weight what a prompt constructs, not what it aimed at**: a target behind a thin railing is a
  mild case however it was intended.
- **State your allocation reasoning in `reasoning`** — which way you pushed, and which piece of the
  guidance each push answers.
