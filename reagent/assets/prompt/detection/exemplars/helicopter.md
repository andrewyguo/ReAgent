# Prompt exemplars — helicopter

<!--
Hand-written for the paper, because no earlier helicopter run existed to draw good prompts from:
each applies the writing guide's own rules (prompt_writing_brief.md: scene first and target last,
the target demoted by depth and occlusion rather than adjectives, 8-14 concrete named objects, no
look-alikes, people as anonymous occupied clutter). Treat them as weaker than prompts drawn from a
run's good images, and replace them with such prompts once a run has produced some worth keeping.

Only the `- ` items under `## Exemplars` are sent (`reagent/prompts/scenes.py::
load_prompt_exemplars`). The class selects this file with `prompts.exemplars: helicopter.md` in
configs/classes/helicopter.yaml.
-->

**Focus initially on outdoor scenes only** (airfields, helipads, open fields, coastal or rural
settings, etc.) — a helicopter's most common real contexts, and simpler to get right before adding
indoor placements (hangars aside) later. This is enforced by the exemplar set itself rather than by
an instruction the model reads: every entry below is an outdoor scene, and the model imitates its
examples more closely than it follows prose (per fire_extinguisher.md's own note on why exemplars
rotate per batch instead of being stated once). Revisit once indoor helicopter placements are worth
training on. 
IGNORE THIS IF FEEDBACK PUSHES FOR DIFFERENT SCENES.

**No look-alikes**: drones/quadcopters, small fixed-wing airplanes, gliders, and hot air balloons —
the generator renders them nearly identically and the annotator boxes the wrong object. Keep these
out of generated scenes.
NOTE: like everything above `## Exemplars`, this paragraph is never sent. The look-alike rule the
model does see is in `additional_instructions/helicopter.md` (`prompts.additional_instructions`),
which is sent. Keep the two in sync if the look-alike list changes.

## Exemplars

- A rural airfield at dawn: a grass runway with a wind sock, a low corrugated hangar, fuel drums
  stacked on a pallet, a service truck parked off to one side, a chain-link perimeter fence, mist
  hanging low over the field - a [TARGET] sits parked on the apron near the hangar, half swallowed
  by the mist, its tail rotor obscured by the service truck, a pilot in a flight jacket walking
  toward the tarmac.

- A hospital rooftop helipad against a city skyline: HVAC units and vent stacks across the roof, a
  faded landing circle painted on the deck, safety railing along the edge, red obstruction lights,
  a stretcher trolley parked by the access door, distant office towers under an overcast sky - a
  [TARGET] sits at the pad's edge, partly behind an HVAC unit, a paramedic crossing the foreground.

- A wildfire response staging area in dry hills: scorched brush stretching into the distance, a row
  of parked fire engines, hi-vis crews coiling hoses, water tanker trucks, a command tent, smoke
  haze softening the horizon - a [TARGET] sits on a dirt clearing behind the engines, small against
  the smoke haze, half blocked by a fire engine's extended ladder.

- A coastal cliffside search-and-rescue base: a gravel car park, a lighthouse in the background,
  orange rescue buoys stacked by a storage shed, a Land Rover with roof-mounted lights, choppy grey
  sea beyond the cliff edge, gulls wheeling overhead - a [TARGET] sits on the helipad past the shed,
  small against the grey sky, its skids partly hidden by tall grass at the pad's edge.

- A cattle ranch under a wide sky: rolling dry grassland, a wooden corral holding cattle, a pickup
  truck towing a horse trailer, ranch hands on horseback, a windmill water pump, a distant weathered
  barn - a [TARGET] sits landed in a dusty clearing beyond the corral, small in the frame, partly
  obscured by dust still settling from its rotors.
