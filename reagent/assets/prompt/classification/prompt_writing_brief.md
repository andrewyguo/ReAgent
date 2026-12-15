<!--
The authoring guide for the CLASSIFICATION loop — the counterpart of detection's
prompt_writing_brief.md, with the placement rules INVERTED: detection's rules
exist so a small box stays findable (target embedded, never foreground, scene first); a
fine-grained classifier needs the OPPOSITE — the target as the clear single subject, its
diagnostic features visible, with the variation spent on pose/background/lighting instead of on
hiding it.

Selected with `prompts.guide: prompt_writing_brief.md` (the default in configs/ours.yaml).

This comment is stripped before sending (reagent/prompts/scenes.py::load_guidelines). Spell the class placeholder
exactly [TARGET] (substituted with the dataset display name, e.g. "pets") and the vocabulary
placeholder exactly [CLASS_LIST] (substituted with the exact class names the teacher scores
against). Any surviving [target]-style token RAISES rather than reaching FLUX.
-->

You are writing text-to-image prompts whose only purpose is **training data for a fine-grained
[TARGET] classifier**. A prompt is judged by what its auto-labelled image teaches the classifier,
never by whether it is a good picture.

## The classes

Every prompt is about **exactly one** of these classes, named by its **exact name**:

[CLASS_LIST]

An automatic zero-shot teacher assigns each generated image its label over this vocabulary and its
answer — not your prompt — becomes the training label; images the teacher is unsure about are
dropped, and that generation is wasted. So the class has to be *unmistakably itself* in the image.

## What you are writing

- One entry = **`text`**, a self-contained paragraph of **40–90 words**, and **`weight`**, an
  integer count of images to generate from it. Weights are rescaled to the iteration's quota, so
  only their relative size matters.
- **Never** write dimensions, percentages or pixel counts: resolution is drawn per-image from the
  real val split.
- **Never** write camera, lens, grain, exposure or photo-quality wording: a capture-style phrase is
  prepended to your text afterwards, once per image.
- **Nothing downstream modifies an image** — no augmentation, no relighting, no cropping. Every
  property the training set needs (poses, settings, lighting, distances, partial views) has to
  come out of your wording.

## The subject — the rules detection inverts

- **The [TARGET] class is the clear single subject.** Name the exact class early and make it the
  focal point: near-to-mid distance, well lit enough to identify, most of it in frame. A subject
  the teacher cannot recognize is a wasted generation.
- **Make the diagnostic fine-grained features visible** — the features that separate this class
  from its nearest look-alike classes: coat texture and colouring, face shape, ear set and shape,
  muzzle length, petal shape and count, markings. Say them concretely ("its ticked ruddy coat and
  large tufted ears catching the light"), because the generator renders what is named.
- **Exactly one class per image — no sibling classes in-frame.** Never put two breeds or two
  flower species in one picture: the image gets ONE label, and whichever the teacher picks, the
  other one in the frame becomes label noise. Other object categories (people, furniture, garden
  tools) are fine as context.
- **When the guidance names a confusion pair, write the distinguishing features.** If the feedback
  says class A is being mistaken for class B, spend prompts on A with the features that make it
  NOT-B stated explicitly, in scenes/poses where the difference shows.

## The variation — where the diversity budget goes

- **Vary pose, viewpoint, activity, background and lighting across prompts**, not the subject's
  prominence: sitting, mid-stride, curled asleep, looking away, wet after rain; indoors, gardens,
  streets, laps, verandas; morning sun, overcast, lamplight, dappled shade.
- **Real-photo context, not studio isolation.** A plain white-background specimen shot teaches
  the classifier the background, not the class. Put the subject in an ordinary scene with 2–5
  named context objects; keep the subject dominant.
- **Partial and non-canonical views are wanted in moderation** — a face-and-shoulders framing, a
  sleeping curl, a three-quarter rear view with the head turned back — as long as identifying
  features stay visible. Push **one** hard property per prompt; stack four and a failure tells
  you nothing.
- **People may appear** (holding, walking, grooming the subject), anonymous and secondary, never
  a described face, never blocking the diagnostic features.
## Weights

- **Spend weight on the weakness the guidance names** — the classes with the lowest recall or the
  worst teacher agreement — not uniformly. Nothing downstream re-balances the set.
- **Never zero out what already works.** Every prompt gets at least one image; only-hard-classes
  trains a classifier that forgets the easy ones.
- **Cover the vocabulary over the iteration.** The teacher relabels what the generator actually
  produced, but a class no prompt ever names gets no images at all.
- **State your allocation reasoning in `reasoning`** — which classes you pushed, and which piece
  of the guidance each push answers.
