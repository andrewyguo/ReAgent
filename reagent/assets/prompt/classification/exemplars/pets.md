# Prompt exemplars — scenes that produce good classification training images

Hand-written exemplars for the fine-grained classification loop, structured like
detection's exemplar files: only the `- ` items under `## Exemplars` are sent to the model
(`reagent/prompts/scenes.py::load_prompt_exemplars`), and each batch gets a rotating slice of
`prompts.exemplars_per_batch` (default 4) rather than all of them — the model imitates its
examples closely, so different batches seeing different sets is several style anchors instead of
one, and the context cost stays flat as this file grows. Everything above the heading is
human-facing and never sent.

**The style prefix is deliberately absent and must stay absent.** "Grainy phone photo of" and the
rest are applied in a separate step; if these exemplars carried them, the model would write capture
wording into every prompt and that step would have nothing left to vary.

**These exemplars are Pets-specific** (breeds by exact name). They demonstrate the properties the
brief asks for, which is what the author should imitate whatever the dataset:

- **The exact class name appears once, early, as the subject** — the teacher labels against the
  exact vocabulary, and the agreement telemetry keys on the name.
- **Diagnostic features are stated concretely** — coat, ears, muzzle, markings — because the
  generator renders what is named, and the features are what separate the class from its
  confusors.
- **The variation is in pose / activity / setting / lighting**, never in hiding the subject: the
  subject is dominant in every one, and no second breed ever shares the frame.

When the dataset changes, swap the set — an exemplar whose scene only makes sense for
the old classes is worse than no exemplar.

## Exemplars

- An Abyssinian cat mid-stride along a sun-warmed garden wall, its ticked ruddy coat and large
  tufted ears sharp in the morning light, lean body low and tail extended, ivy spilling over the
  brickwork behind it and a watering can on the path below.

- A Basset Hound asleep on a farmhouse porch, its extraordinarily long velvety ears pooled on the
  boards and heavy wrinkled brow relaxed, short white-and-tan body rising slowly, a pair of muddy
  boots and a coiled hose by the door in soft overcast light.

- A Bengal cat crouched on a bookshelf looking down at the camera, its rosetted golden coat and
  thick tail vivid against the spines of the books, muscular shoulders bunched, a reading lamp
  throwing warm side-light across the marbled pattern.

- A Pug trotting toward the camera across autumn leaves in a city park, its flat wrinkled muzzle,
  bulging dark eyes and tightly curled tail unmistakable, fawn coat with a black mask, a park
  bench and an abandoned tennis ball behind it.

- A Birman cat sitting upright on a windowsill in lamplight, its colourpoint cream body, dark
  face and striking blue eyes turned to the glass, the four white "gloved" paws tucked neatly, a
  potted fern and rain-streaked window framing it.

- A Samoyed standing chest-deep in fresh snow, mouth open in the breed's upturned "smile", its
  dense pure-white double coat backlit by low winter sun, plumed tail curled over the back, a
  child's sled half-buried a few paces behind.

- A Sphynx cat curled on a grey wool blanket near a radiator, its entirely hairless wrinkled skin,
  oversized ears and long bony tail plainly visible, one eye half open, a mug of tea and a paper
  book on the side table.

- A Beagle nose-down following a scent across a dewy meadow at first light, tricolour coat with
  the white-tipped tail up like a flag, long ears swinging near the grass, a wooden stile and
  hedgerow blurred in the background.

- A Maine Coon draped over a cat tree in a living-room corner, its enormous shaggy brown-tabby
  body, lynx-tipped ears and bushy raccoon-like tail hanging off the platform, late-afternoon sun
  through blinds striping the fur, a scratched sofa arm nearby.

- A wet Golden Retriever shaking off water at the edge of a lake, feathered golden coat slicked
  and mid-spray, broad friendly head and dark eyes clear, a thrown stick floating a metre out and
  a canoe pulled up on the shingle.

- A Chihuahua peering out of a canvas tote bag on a cafe chair, its tiny apple-domed head,
  oversized upright ears and large round eyes just above the rim, smooth fawn coat, an espresso
  cup and folded newspaper on the table beside it.

- A British Shorthair sitting like an ornament on a kitchen counter, its dense plush blue-grey
  coat, round copper eyes and chipmunk-cheeked face front-on to the camera, tail wrapped over the
  paws, a fruit bowl and kettle along the counter behind.
