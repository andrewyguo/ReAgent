# Data

Three scripts set up the paper's data. Each writes `<data root>/<dataset>/<class>/` exactly as
the paper's runs read it. The data root is `--data-root`, else `$REAGENT_DATA`, else `./data`.

```bash
python data/setup_objects365.py     # detection: fire_extinguisher, helicopter, saxophone
python data/setup_ade20k.py         # segmentation: chair, lamp, painting
python data/setup_oxford_pets.py    # classification: pets10, the paper's 10 Pet breeds
```

Every image and mask is checked against the sha256 recorded in `data/manifests/`. A rerun downloads
only what is still missing.

## Where each dataset comes from

| Dataset | Images | Labels | Download |
|---|---|---|---|
| Objects365 (detection) | The real set R: Objects365 train. The held-out set: Objects365 val. | GroundingDINO boxes, frozen in `data/manifests/` (see Labels) | The official archives (368 GB; 6 GB are kept), or `--source`. See [below](#objects365) |
| ADE20K (segmentation) | R: ADE20K training. Held-out: ADE20K validation. | SAM3 masks, in `data/manifests/` (see Labels), or `--regenerate-masks` | ADE20K's official `ADEChallengeData2016.zip` (about 1 GB) |
| Oxford-IIIT Pet (classification) | R: the official trainval images. Held-out: the official test images of the 10 breeds (986). | The breed labels | The official `images.tar.gz` (0.8 GB) |

**`--source DIR`** takes the images from a copy you already have, found by file name in any
layout:

```bash
python data/setup_objects365.py --source /path/to/Objects365
python data/setup_ade20k.py --source /path/to/ADEChallengeData2016
python data/setup_oxford_pets.py --source /path/to/oxford-iiit-pet/images
```

**The archives:**
- Their URLs and sizes are in `data/downloads.yaml`. All are the datasets' official ones.
- `--download-dir` sets where they go (default `<data root>/downloads`).
- `--url-base URL` takes the Objects365 archives from a mirror of the official server.

### Objects365

Objects365's terms don't allow anyone to redistribute its images, so we ship the list of the images
the paper used and a script that gets them from the official archives.

- **The list** is `data/manifests/object365/archives.json`: for each official archive, the file names
  of our images in it (18,976 images in all). Each class's `images.json` gives their sizes and
  sha256.
- **The script** downloads an archive, takes the images on the list, deletes the archive, and goes on
  to the next.
- **The size:** our images are spread over all 95 archives, so it downloads 368 GB, whichever classes
  you set up. Set up all the classes you need in one go.
- **The time:** our full run took 2 hours 22 minutes (about 43 MB/s) with the default `--jobs 4` (four
  archives at a time). In short tests one connection gave about 9 MB/s, and eight about 56 MB/s.
- **The disk:** up to 10 GB per parallel download while it runs, and 6 GB of images at the end
  (about 2 GB per class).
- **Stopping:** run the same command again to carry on, also in the middle of an archive.
- **Checks:** every image is checked against its sha256. One that is missing or differs doesn't stop
  the rest: it is listed at the end, and a rerun downloads only its archive again.
- **Keeping the archives:** `--keep-archives`.
- **One difference from the paper's runs:** our copy of `objects365_v2_01581698.jpg` was cut short
  (71 of 240 KB), and you get the whole image. It is a negative in the 1500- and 2000-image sets of
  helicopter and saxophone.

## What a class's directory holds

```text
<data root>/<dataset>/<class>/
  splits/     fold_<NNNN>.json: the real set R for budgets 50-2000 (detection also writes
              fold_<NNNN>_gt.json, its boxes); heldout.json; cv_<NNNN>_cv<k>.json, the Real
              baseline's five cross-validation splits per budget
  images/     val/ (R's images, all budgets) and heldout/
  labels/     val/ and heldout/: YOLO box files (detection) or 0/255 PNG masks (segmentation;
              all zero for a negative)
  analysis/   fold_<NNNN>/ for budgets 50-500: the analysis of R that a run loads
```

**Classification's directory** differs in three ways:
- `classes.json` gives the breed order;
- `splits/fold_<NNNN>.json` maps file name to class index;
- `views/fold_<NNNN>/val/<Breed>/` presents each fold's val split as an ImageFolder.

**The real set R:** at budget N it holds N positives and, for detection and segmentation, 3N
negatives. A run uses R as its val split, for early stopping and for the agents' evidence. The
held-out set is used only for scoring.

## The frozen manifests (`data/manifests/`)

Per class, `data/manifests/` holds:
- `images.json`: every image's file name, size and sha256 (Objects365 also has `archives.json`, the
  official archive that holds each image);
- `labels.json` (detection), or `masks.tar.gz` and the masks' sizes and sha256 in `masks.json`
  (segmentation);
- `splits/`;
- `analysis/`.

They ship in git because not all of them can be regenerated:
- **Detection's splits and boxes:** the negatives were drawn from one machine's image pool, and
  GroundingDINO ran from a checkpoint that wasn't pinned.
- **Classification's folds:** the script that drew them changed after the paper's runs.
- **Segmentation's splits** rebuild exactly from ADE20K (`data/new_class/` does it). They ship
  frozen anyway, so every task works the same way.
- **The analysis caches (`analysis/fold_<NNNN>/`):**
  - `val_reference.json`, ρ_R, the property measurements of R;
  - `style_reference/`, the capture-style reference;
  - `blockiness/`, the JPEG blockiness;
  - for classification, the teacher's linear probe.

  `scripts/analyze.py` rebuilds them, for these budgets or any other, and made the shipped ones
  (the probe is the paper's). Qwen's answers vary a little between servers, so a rebuild agrees
  closely with the shipped files, not exactly. The paper's runs read their own measurements of the
  same images. About 95% of those answers are the same; the rest is that variation, plus a small
  effect of the paper's wording, which named the class by its fold id ("helicopter fold0500").

## Labels

The labels are **pseudo-labels** from the same annotators the loop uses on its synthetic images,
so real and synthetic data are labelled alike:

- **Detection:** GroundingDINO boxes, with two exceptions.
  - Helicopter's and saxophone's R also holds Objects365's own human boxes: 39 and 38 of fold
    50's 50 positives, and about half of fold 500's.
  - The held-out sets keep the positives GroundingDINO couldn't label, with no boxes: 9, 9 and
    18 images for fire extinguisher, helicopter and saxophone.
- **Segmentation:** SAM3 masks on the positives. The paper's masks came from a SAM3 checkpoint
  revision that was not recorded, so they ship in the repo
  (`data/manifests/ade20k/<class>/masks.tar.gz`).
  `python data/setup_ade20k.py --regenerate-masks` makes them again with the pinned SAM3 (a GPU).
  For chair, 98% of the masks of images with the object agree with ours at IoU 0.95 or more, and
  about 1% fall below 0.9.
- **Classification:** the Oxford-IIIT Pet breed labels.

## A class the paper didn't use

`data/new_class/build.py` builds a new class from ADE20K, from Objects365, or from a folder of
images per class (`imagefolder`):
- it draws the folds and a held-out set with the paper's rules and seeds;
- it labels them with the task's annotator;
- it writes the class's config and axes file.

See the main [README](../README.md#adding-a-class).

## Terms of use

| Dataset | Terms |
|---|---|
| [Objects365](https://www.objects365.org/download.html) | Annotations: CC BY 4.0. Images: academic use only; the copyright stays with their owners, and the images may not be redistributed. |
| [ADE20K](https://ade20k.csail.mit.edu/terms/) | Annotations: BSD-3. Images: non-commercial research and educational use only. |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | CC BY-SA 4.0; the copyright of the images stays with their owners. |

The boxes and masks we ship were made by GroundingDINO (Apache 2.0) and SAM3 (SAM License) from
these datasets' images.
