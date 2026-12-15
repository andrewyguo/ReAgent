# Prompt exemplars — saxophone

<!--
No prior saxophone synthetic run has produced images yet, so like helicopter.md's own note these
are NOT drawn from a real run the user judged good — there is nothing to draw from. They are
hand-authored by applying prompt_writing_brief.md's rules (scene first target last,
target demoted via depth/occlusion not adjectives, 8-14 concrete named objects, no look-alikes,
people as anonymous occupied clutter) to the ACTUAL scene patterns found in the 119-image free-text
pass over real val positives that also designed this class's VLM questions
(reagent/assets/axes/detection/saxophone.yaml). Treat these as a
weaker placeholder than a real exemplar, not an equivalent one, and replace with actual good-prompt
picks once a saxophone run has produced some worth keeping.

WHY THESE SIX SCENES SPECIFICALLY: the free-text pass found this pool is almost entirely live-music
photography, and the same handful of contexts recurred independently across all 4 batches — solo
street/subway busker (with an open case as a recurring prop, never the sax's own resting place),
small jazz combo on a dim stage, multi-instrument street/festival band, marching-band field show at
night, and seated big-band/orchestra reed sections. Zero images showed a saxophone resting alone in
a stand, laid on a table, in a closed case, hanging on a wall, or in a store display — so none of
those are exemplified here; the class's own generation should skew toward what real saxophone
photographs actually look like, not toward generic "product shot" placements that would need their
own justification the free-text pass didn't provide.

LOOK-ALIKE NOTE: one free-text batch flagged a genuine confusion risk — a thin dark-bodied
woodwind with silver keys reads as ambiguously clarinet-vs-saxophone at a glance, and clarinets
recur in the same big-band/jazz-ensemble scenes a saxophone appears in. Keep clarinets, oboes, and
other single-reed/double-reed woodwinds OUT of generated scenes the same way helicopter.md keeps
drones/gliders/balloons out — no additional_instructions/saxophone.md exists yet to enforce this
outside the exemplar set itself, so it is worth restating in a future feedback pass if the
annotator starts boxing the wrong instrument.

Only the `- ` items under `## Exemplars` are sent to the model (`reagent/prompts/scenes.py::
load_prompt_exemplars`). The class selects this file with `prompts.exemplars: saxophone.md` in
configs/classes/saxophone.yaml.
-->

## Exemplars

- A city park path in late afternoon: a wrought-iron bench, an overflowing trash can, joggers on
  the paved trail, pigeons pecking near a fountain, a food cart with a striped umbrella, bare
  autumn trees lining the walkway, a couple sitting on a picnic blanket - a [TARGET] player sits on
  the bench playing, an open instrument case at his feet, his own raised arm and shoulder blocking
  part of the horn's body from view.

- A crowded subway platform under fluorescent light: a tiled pillar plastered with faded ads, a
  yellow safety line along the edge, a vending machine, commuters checking their phones, a rolling
  suitcase, an arrivals display overhead, litter near the tracks - a [TARGET] busker plays near the
  pillar, small and distant in the frame, two passersby crossing directly in front of him toward
  the stairs.

- A dim basement jazz club mid-set: a low stage with a single spotlight, a piano and upright bass
  crowding the small platform, a tangle of mic stands and cables, empty drink glasses on nearby
  tables, brick walls hung with old show posters, a bartender wiping down the counter in the
  background - a [TARGET] player stands just behind a mic stand, half the body silhouetted in the
  room's near-darkness.

- A sunset street-festival block party: a row of food-truck stalls, strings of paper lanterns
  overhead, a crowd of onlookers with phones raised, a guitarist and a trombonist sharing the small
  stage, a drum kit crammed to one side, a banner strung between two lampposts - a [TARGET] player
  stands mid-stage between the guitarist and drum kit, partly hidden behind the trombonist's raised
  bell.

- A floodlit stadium field at night during a halftime show: rows of uniformed marchers in tall
  plumed hats, a drum major raising a baton, a color guard with flags mid-spin, the opposing team's
  bleachers packed with spectators, a scoreboard glowing in the distance, yard-line markers on the
  turf - a [TARGET] player marches in a mid-field row, small against the crowd, mostly hidden by
  the shoulders and instruments of the players ahead.

- A community-hall rehearsal for a big band: rows of folding chairs and music stands, a conductor's
  podium at the front, sheet-music folders stacked on a side table, a wall clock above a bulletin
  board, coats draped over empty chair backs, a water cooler in the corner - two [TARGET] players
  sit shoulder to shoulder in the reed section's back row, their bells angled toward the floor,
  music stands blocking the lower half of each instrument.
