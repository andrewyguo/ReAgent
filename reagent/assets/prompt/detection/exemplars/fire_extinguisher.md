# Prompt exemplars — fire extinguisher

Notes for people (never sent). Whole prompts from an earlier fire-extinguisher run of the paper's
detection harness whose images were judged good (25 prompts from its iterations 1, 5, 6 and 8), with
their capture-style prefix removed. What is left is the part the scene writer authors: the scene, its
clutter inventory, and the target's placement.

Only the `- ` items under `## Exemplars` are sent, with `[TARGET]` replaced by the class name
(`reagent/prompts/scenes.py::load_prompt_exemplars`; HTML comments are stripped first). Each
prompt-writing call is shown a rotating slice of `prompts.exemplars_per_batch` items (default 4, in
`configs/ours.yaml`) rather than all of them: the model imitates its examples closely, so four calls
seeing four different sets give four style anchors instead of one, and the context cost stays flat as
this file grows. A class picks its file with `prompts.exemplars` in `configs/classes/<class>.yaml`;
`prompts.exemplars_per_batch: 0` sends none.

**The style prefix is deliberately absent and must stay absent.** "Grainy phone photo of", "Compressed
CCTV frame of" and the rest are applied in a separate step (`reagent/prompts/styles.py`); if these
exemplars carried them, the model would write capture wording into every prompt and that step would
have nothing left to vary.

**These scenes are fire-extinguisher-specific** (a fuel depot, firefighters at a field fire) even though
`[TARGET]` is substituted, which is why each class has its own file. An exemplar whose scene only makes
sense for another class is worse than no exemplar.

Two properties worth preserving when you add more, both rare in prompts written without them:

- **The target's clause demotes it explicitly** — "small in the frame, its lower half hidden behind the
  cleaning cart", "mostly hidden behind the rolling ladder, only the gauge and top poking out", "tiny
  and incidental in the large room". Size words used to make the target *less* salient, which is the
  opposite of the spotlighting the writing guide forbids.
- **Several name a second instance** — "and another sits in a red wall cabinet further down near the
  gym doors". Real images often contain more than one.

## Exemplars

- A hospital corridor: polished vinyl flooring, ceiling fluorescent lights with one flickering, a
  nurses' station desk behind safety glass, a wall-mounted hand sanitizer dispenser, a wheelchair
  parked along the wall, a cleaning cart blocking part of the hallway, yellow wet-floor signs,
  distant double doors with push bars — and a [TARGET] in a shallow bracket on the cream-painted
  pillar just left of the nurses' station, small in the frame, its lower half hidden behind the
  cleaning cart.
  <!-- earlier fire-extinguisher run, iteration 1 | style was: Grainy consumer phone snapshot -->

- An Italian restaurant: rustic brick walls with shelves of wine bottles, hanging dried herbs, a
  blackboard menu, candles on red-checked tablecloths, framed vintage Italian posters, wine crates
  stacked decoratively — and a [TARGET] mounted on the brick wall behind the bar counter, almost
  hidden against the dark brick, its red body barely visible between wine bottle shelves.
  <!-- earlier fire-extinguisher run, iteration 1 | style was: Grainy phone photo -->

- A university lecture hall: tiered seating with fold-down desks and chairs, a lectern at the
  front with a microphone, a projection screen lowered from the ceiling, whiteboards on the side
  walls, a projector mounted overhead, students with laptops — and a [TARGET] on the side wall
  below the whiteboard, small against the lecture hall wall, partially behind a student's backpack
  leaning against the wall.
  <!-- earlier fire-extinguisher run, iteration 1 | style was: Consumer phone photo -->

- A college dorm common room: a shared kitchen with microwave and toaster oven on the counter, an
  old sofa, a TV on a stand, a mini fridge, a cluttered notice board with flyers, a bicycle
  leaning against the wall — and a [TARGET] in a bracket on the wall near the kitchen nook, partly
  behind the bicycle's handlebars.
  <!-- earlier fire-extinguisher run, iteration 1 | style was: Grainy phone photo -->

- A bakery: a display case with breads, croissants and cakes, a proofing rack of baguettes on
  trays, a mixer with a dough hook, flour-dusted work surface, a commercial deck oven with a glass
  door, overhead bakery lighting — and a [TARGET] on the wall beside the oven, its lower half
  hidden behind a sack of flour leaning against the wall.
  <!-- earlier fire-extinguisher run, iteration 1 | style was: Phone photo -->

- A school hallway lined with dented metal lockers: a trophy case, a bulletin board thick with
  flyers, a water fountain, backpacks dumped on the floor, a yellow mop bucket, harsh overhead
  fluorescents - a [TARGET] hangs on the wall between two banks of lockers, and another sits in a
  red wall cabinet further down near the gym doors.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Grainy phone photo -->

- A hospital waiting room: rows of bolted plastic chairs, a reception desk with a queue, a wall-
  mounted TV, vending machines, a children's play corner, wayfinding signage - a [TARGET] stands
  in a floor bracket by the corridor entrance in the background, partly behind the vending
  machines.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Compressed webcam-quality frame -->

- A school gymnasium: basketball hoops, painted court lines, folded bleachers, a rack of exercise
  balls, wall pads, a scoreboard, high windows spilling harsh light - a [TARGET] hangs on the wall
  beside the emergency exit at the far end of the court, incidental.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Grainy security-camera still -->

- A small clinic waiting area: a row of chairs, a reception window with sliding glass, a water
  dispenser, a rack of health leaflets, children's toys in a corner, framed certificates - a
  [TARGET] hangs on the wall by the treatment-room door, half behind the leaflet rack.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Grainy phone photo -->

- An office reception area: a logo wall behind the desk, a visitor sign-in tablet, two sofas, a
  coffee table of magazines, a large plant, turnstile gates - a [TARGET] sits against the wall
  near the turnstiles, partly behind the plant.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Compressed CCTV frame -->

- Firefighters tackling a field fire at dusk: flames and thick smoke filling the background, a
  hose team silhouetted, a pumper truck to one side, a water tender, scorched grass, hi-vis
  jackets - a [TARGET] stood on the ground beside the truck's rear step, small and easy to
  overlook against the truck.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Noisy phone photo -->

- A fuel depot yard: tanker trucks parked in a row, red pipework and valves on the loading gantry,
  bunded tanks, warning signage, bollards, a hi-vis worker walking - a [TARGET] mounted on the
  gantry post, small, among the red pipes, and another on a stand by the tanker.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Noisy phone photo -->

- A farmyard machinery shed: a red tractor parked inside, red diesel drums, hay bales stacked to
  the roof, hand tools on the wall, a workbench, dust in shafts of light - a [TARGET] on a post by
  the door, small, half behind a stack of hay bales, another by the workbench.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Grainy phone photo -->

- A filling-station forecourt at dusk: pump islands under a canopy, a car refuelling, a jet-wash
  bay, a bin, a price totem, puddles reflecting the lights - a [TARGET] mounted on a pump-island
  post, small, easy to miss, and another on the kiosk wall behind.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Grainy phone photo -->

- A cramped electrical switch room: grey breaker cabinets, bundled cable trays, a rubber safety
  mat, warning labels, a torch on a shelf, a single caged bulb - a [TARGET] on the wall half
  behind an open cabinet door, only part of its body visible in the tight space.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Noisy handheld snapshot -->

- A workshop parts store: deep shelving crammed with boxed spares, a rolling ladder, a parts
  counter, labelled bins, a barcode scanner, overhead strip lights - a [TARGET] on the aisle-end
  column, mostly hidden behind the rolling ladder, only the gauge and top poking out.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Grainy phone photo -->

- A loading bay at night: a truck reversed to the dock, roller shutters half open, stacked
  pallets, a dock leveller, a forklift parked, sodium light spilling in - a [TARGET] on the wall
  by the shutter controls, small and half in shadow, another inside by the office.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Grainy security-camera still -->

- A laundry plant: industrial washers and dryers in a row, a folding table, wheeled linen carts,
  dryer-vent ducting, a control panel, lint in the air - a [TARGET] on a column between the
  dryers, half behind a linen cart, another by the boiler door.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Grainy phone photo -->

- A swimming-pool hall: lane ropes across the water, a lifeguard chair, a red rescue tube on a
  hook, tiled surrounds, spectator benches, high humid windows - a [TARGET] on a pillar by the
  plant-room door, small, and a second by the changing-room entrance, one half behind a bench.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Grainy phone photo -->

- A theatre auditorium from the stalls: rows of red velvet seats, a proscenium arch, boxes on the
  sides, a chandelier, aisle lights, exit signs glowing - a [TARGET] tucked by the stage-left
  exit, small, and another by the stalls door, both easy to overlook against the seating.
  <!-- earlier fire-extinguisher run, iteration 6 | style was: Grainy phone photo -->

- A large hotel lobby: a grand double-height atrium with pendant lighting, a long marble check-in
  counter with three staff members, leather sofas and armchairs around a coffee table, a revolving
  entrance door, bellhops with luggage trolleys, a bar visible through an archway, ornamental
  planters. Near the service door beside the lifts, partially behind a luggage trolley stacked
  with cases, is a [TARGET].
  <!-- earlier fire-extinguisher run, iteration 8 | style was: Casual phone photo -->

- A restaurant kitchen during a dinner rush: a stainless-steel pass with hanging heat lamps, chefs
  in white jackets crowding the line, a stockpot boiling on a range, a speed rack loaded with
  perforated trays, a chef carrying a hotel pan, ladles hanging from a rail. On the back wall
  behind the hotline, the lower half blocked by a chef's back and the speed rack, is a [TARGET].
  <!-- earlier fire-extinguisher run, iteration 8 | style was: Grainy phone snapshot -->

- A hotel lobby at night: a reception desk with computer monitors, luggage carts, a seating area
  with sofas, a large potted plant, a chandelier, a revolving door reflection - a [TARGET] sits in
  a wooden housing against the far wall beside the concierge desk, small in the overall
  composition.
  <!-- earlier fire-extinguisher run, iteration 5 | style was: Grainy high-ISO phone photo -->

- A community hall: stacked folding chairs, trestle tables, a small stage with a curtain, a piano
  in the corner, banners on the wall, a serving hatch to a kitchen - a [TARGET] is mounted by the
  side exit, tiny and incidental in the large room.
  <!-- earlier fire-extinguisher run, iteration 5 | style was: Compressed webcam-quality frame -->

- A cinema lobby: a concession counter with popcorn machines, backlit movie posters in frames, a
  ticket kiosk, velvet rope lines, patterned carpet, dim mood lighting - a [TARGET] is tucked
  against the wall by the auditorium doors, small and incidental.
  <!-- earlier fire-extinguisher run, iteration 5 | style was: Grainy phone photo -->
