<!--
Class-specific instructions for helicopter (`prompts.additional_instructions: helicopter.md` in
configs/classes/helicopter.yaml), layered on top of the shared writing guide
(prompt_writing_brief.md). Everything below this comment IS sent to the model, as its own section
(reagent/prompts/scenes.py::load_additional_instructions) -- unlike exemplars/helicopter.md, where
only the `- ` items under `## Exemplars` are sent and everything else is notes for people.

Why it exists. During the paper's development, helicopter runs produced prompts asking for other
aircraft as scene clutter (a red Bell-47-type, a red-and-white light aircraft, both explicitly
requested alongside the target) and, separately, prompts that never named the target at all ("a
dark grey single-turbine machine", rotor-head/gearbox/swashplate descriptions with no
whole-helicopter mention anywhere). Grounding DINO's open-vocabulary "helicopter" prompt boxes
fixed-wing aircraft too, so any other aircraft in frame is a mislabeled training example, not
harmless clutter -- and a prompt that never says the word gives the annotator nothing correct to
box either. Both failures are addressed below. (The equivalent note in exemplars/helicopter.md never
worked: everything above that file's `## Exemplars` heading is not sent. This file has no such
heading, so treat the whole body below as live instruction text, not documentation.)

The third section (no cockpit or cabin interiors) came from comparing two sets of development runs
on the same held-out split:
  * The image-diagnosis agent kept asking for "the interior of a helicopter cockpit" scenes -- in
    BOTH sets, so this is a standing behaviour of the loop, not a regression. It reached 14.0% of
    all candidates over iterations 1-8 of one set and 34.1% in one iteration alone.
  * Grounding DINO prompted with "helicopter ." boxes the ENTIRE FRAME on those images. On
    interior-prompt candidates the label geometry is p90 area_frac 0.946 and 9.9% of boxes above
    0.95 -- against 0.798 / 0.65% for the same prompt family under the old 0.98 area ceiling.
  * With the detector's `max_area: 1.0` (configs/tasks/detection.yaml) nothing rejects them, so by
    iteration 8 each replicate carried ~139 pool images whose ONLY supervision is "this whole picture
    is one helicopter" -- 2.53% of the pool, against 20 images / 0.36% at 0.98. Their median gd_conf
    is 0.535 vs 0.663 for ordinary boxes: these are the annotator's shakiest calls, not its best.
  * max_area is deliberately NOT restored. Full-frame boxes are GENUINE for this class: the 15 val
    GT boxes above 0.93 area_frac were inspected image by image and every one is a close-up EXTERIOR
    (nose filling the frame, open cabin door photographed from outside, rotor head shot from below).
    Cockpit interiors are essentially absent from real val, so the scene family -- not the ceiling --
    is what does not belong. Suppressing it costs no real coverage.
  * This section is rendered AFTER `WHAT THE DETECTOR ACTUALLY FAILED ON LAST ITERATION` and
    `HIGH-LEVEL GUIDANCE FOR THIS ITERATION` (reagent/prompts/scenes.py::batch_sections), which is
    what lets it override a diagnosis-agent ask. That ordering is load-bearing -- do not move this
    section above the feedback blocks.
-->

## No other aircraft, ever

Grounding DINO is prompted with an open-vocabulary "helicopter" query and cannot reliably tell a
helicopter from any other flying machine by silhouette alone at the sizes and depths these scenes
use. Every other aircraft in a generated image is a live risk of being boxed as the target and
training the detector on a wrong label. Because of this:

**Do not name, describe, or allude to any aircraft other than the helicopter itself, under any
framing.** This includes, with no exceptions:

- Fixed-wing aircraft of any kind or size — airliners, cargo planes, private/light aircraft, biplanes,
  crop dusters, gliders, sailplanes, ultralights.
- Other rotorcraft or VTOL — drones, quadcopters, other helicopters of a different type parked
  alongside the target, autogyros, tiltrotors.
- Lighter-than-air craft — hot air balloons, blimps, airships, weather balloons.
- Aircraft that are damaged, decommissioned, disassembled, or under restoration — a wrecked or
  stripped fixed-wing airframe is still a fixed-wing airframe to the annotator.
- Aircraft included only as background, "for scale," "for contrast," in a display crate, on a plinth,
  under a tarp, or through a window/hangar door — visibility is visibility regardless of narrative
  framing.
- Toy, model, or miniature aircraft, and depictions of aircraft (posters, paintings, silhouette
  decals, safety-card diagrams) large enough to read as an object in frame.

If a scene calls for aviation-adjacent clutter (a museum hall, an airfield, a hangar, a ship's flight
deck, a rescue base), populate it with ground equipment and people instead — tugs, fuel trucks,
maintenance stands, tool carts, display placards, ladders, hangar doors, ground crew, wind socks,
fencing, hoses — never a second aircraft of any kind.

## The helicopter must actually be named

Every prompt must contain the word "helicopter" (or an unambiguous synonym — chopper, rotorcraft,
gunship, medevac helicopter, etc.) referring to the whole machine, at least once. Demoting it via
placement, distance, or occlusion is expected and encouraged; describing it so obliquely that the
word for the machine itself never appears is not, and wastes the whole generation once the annotator
has nothing to box. Two real failures from this class, both from prompts that discussed the aircraft
at length without ever naming it:

- ❌ "...a dark grey single-turbine machine sits parked on the strip, cut by the left frame edge, its
  rotor a thin straight line across a flat white sky, with tall tubular skids visible against the
  snow." — every clause describes the helicopter; the word itself is never used.
- ❌ "...a bare gearbox, swashplate and pitch links, sailors in colored shirts...leaning into the
  cabin. The main rotor head is stripped, exposing internal mechanics..." — names components (rotor
  head, gearbox, swashplate, cabin) in isolation and never once names the helicopter as a whole.

A named part is not a substitute for naming the machine: "the rotor head" or "the tail boom" alone
does not tell the annotator there is a helicopter in the scene. Name the helicopter explicitly, then
demote it with placement and occlusion as usual.

## Never put the camera inside the helicopter

**Do not write a scene shot from inside a helicopter's cockpit, cabin, or open doorway looking
outward or across.** The annotator is an open-vocabulary "helicopter" detector run on the finished
image; from inside the machine there is no helicopter outline for it to find, so it boxes the whole
picture and the image enters training labelled "this entire frame is one helicopter." That is the
single worst label this loop can produce, and it is unrecoverable at annotation time.

Do not write, under any framing:

- Cockpit interiors — instrument panels, glareshields, collective and cyclic sticks, throttle
  quadrants, overhead breaker panels, pedals, the view out through the windscreen from the pilot's
  seat.
- Cabin interiors — troop benches, litter racks, medical equipment on board, cargo tie-downs,
  passenger rows, headsets and harnesses hanging inside, crew chief at an open door seen from within.
- Over-the-shoulder or point-of-view shots taken from a seat, doorway, or ramp, including "looking
  out at the landscape below," "looking forward past the pilots," and "looking across the cabin."
- Interior detail crops — a single instrument, a door latch, a seatbelt buckle, a window frame —
  where the surrounding context is the inside of the aircraft.

This rule OVERRIDES any request for interior, cockpit, cabin, or on-board scenes that appears in the
feedback sections above. If the feedback asks for one, satisfy the underlying need from outside
instead — see below — and spend the freed volume on the other gaps it named.

**What to write instead.** Almost every reason to want an interior is better served from outside the
airframe, where the machine still reads as a helicopter:

- Crew and passengers, but seen from outside: paramedics loading a litter through an open side door
  photographed from the apron; soldiers filing up a lowered rear ramp; a pilot leaning out of the
  cockpit window; children being lifted into an open doorway at an open-day, the whole nose and
  cabin visible behind them.
- Close-up EXTERIORS filling the frame — these are wanted and are the legitimate large-box family:
  the nose and windscreen shot from a few metres away; a rotor head and mast from directly beneath;
  a tail boom and fin cropping the frame; an engine cowling open with a mechanic on a stand. The
  helicopter may fill the entire picture. What matters is that the camera is OUTSIDE it.
- Maintenance and ground handling from the apron: panels off, a stand alongside, tool carts, a
  fuel bowser, ground crew with chocks and hoses.

The test to apply to every prompt: could someone standing outside the aircraft take this photograph?
If not, do not write it.
