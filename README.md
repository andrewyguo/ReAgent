# ReAgent

ReAgent is an agentic loop that writes, generates and labels synthetic training data for
detection, segmentation and classification. Each iteration writes prompts, generates and labels
images, and trains the task's model on them. A diagnosis agent then reads how that model does on
a small real set and writes feedback for the next iteration.

Paper: [arXiv:2612.09394](https://arxiv.org/abs/2612.09394). Citation: [below](#citation).

## Requirements

- **System:** Linux x86_64 with an NVIDIA driver >= 580, or an older driver with the CUDA 12.9
  build (`setup.sh --cuda 12.9`). It needs `git`, `curl`, `g++` (vLLM compiles GPU kernels when it
  starts) and a Python with pip to install uv, which installs Python 3.11 if needed. It doesn't
  need a CUDA toolkit. On Ubuntu: `apt install git curl g++ python3-pip`.
- **GPUs (48 GB each):**

  | Role | GPUs |
  |---|---|
  | Qwen server | 1 |
  | FLUX server | 1 or more (the paper used 3) |
  | Harness: labelling and training | 1 |

  The servers and the harness can share a machine. Give the harness a GPU the servers don't use;
  see [Running](#running). The paper ran the servers on one 4-GPU node and the harness on another
  GPU.
- **Disk:**
  - the environment: ~14 GB, plus ~11 GB of package cache;
  - model weights: ~64 GB;
  - data: ~9 GB, plus up to 40 GB while Objects365 downloads;
  - runs: ~1 GB per 10-iteration run.
- **Accounts:**
  - **Hugging Face:** a token with access to the gated weights. SAM3 and DINOv3 are approved by
    hand by their owner; FLUX.2 klein is granted at once when you accept its license.
  - **Claude:** a Claude login for the agents. The diagnosis agent runs on Claude Sonnet, and so
    do classification's style and image agents. The Claude Agent SDK bundles the CLI; it uses
    your Claude Code login, or `ANTHROPIC_API_KEY`.
- **Time and cost:**
  - A 10-iteration run takes 4-5 hours.
  - In our tests Claude cost about $0.30 per iteration for detection and segmentation (one
    diagnosis call), and about $1 per iteration for classification (three agents).

## Quickstart

A short run on one class: 2 iterations of 24 images. Once the servers are up, it takes about
20 minutes and under $1 of Claude.

```bash
git clone https://github.com/andrewyguo/ReAgent.git reagent && cd reagent
bash setup.sh --download-models --check          # environment in ./.venv, weights in ./models
source env.sh
bash servers/launch.sh start --qwen-gpus 0 --flux-gpus 1,2,3
python data/setup_ade20k.py --classes chair       # segmentation data for one class (~1 GB download)
# the harness on a GPU the servers don't use (here the fifth)
CUDA_VISIBLE_DEVICES=4 python scripts/run.py --class chair --real-n 50 --out runs/quickstart \
    --set budget.images_per_iter=24 --set budget.max_iters=2 \
    --set prompts.n_scenes=8 --set prompts.batch_size=4 --set training.epochs_cap=30
cat runs/quickstart/RUN.md                       # one row per iteration
```

`runs/quickstart/runs/iter_1/iteration.md` shows what one iteration did. A full run drops the
`--set` lines.

## Install

```bash
bash setup.sh --download-models --check   # environment in ./.venv, weights (~64 GB) in ./models
source env.sh
```

Options:
- `--cuda 12.9`: for NVIDIA drivers older than 580. It also installs NVIDIA's CUDA 12.9 compiler.
  On an older driver we have only run the harness; the servers of this build ran on driver 580.
- `--env-dir` and `--models-dir`: put the environment and the weights elsewhere, for example on
  local disk if your home directory is on NFS.
- `--with-codex`: also install the Codex CLI. Only the `gpt_diagnosis` ablation uses it.

Every version is pinned in `requirements.lock` (and `requirements-cu129.lock`). Every model
revision is pinned in `reagent/models.py`. `python scripts/download_models.py --check-access`
reports which gated weights your token can't reach yet. Set `HF_TOKEN` or run `hf auth login`.

## Model servers

```bash
bash servers/launch.sh start --qwen-gpus 0 --flux-gpus 1,2,3
bash servers/launch.sh status
bash servers/launch.sh stop
```

Qwen3.5 (on vLLM) writes the prompts, measures image properties and allocates classification's
images. FLUX.2 klein generates the images. See [servers/README.md](servers/README.md).

## Data

```bash
python data/setup_objects365.py     # detection: fire extinguisher, helicopter, saxophone (368 GB download, ~2.5 h)
python data/setup_ade20k.py         # segmentation: chair, lamp, painting
python data/setup_oxford_pets.py    # classification: the paper's 10 Pet breeds
```

Each script writes `<data root>/<dataset>/<class>/` exactly as the paper's runs read it:
- the split files: the real set R for budgets 50-2000, the held-out set, and the Real baseline's
  cross-validation folds;
- the labels and the images;
- `analysis/`, the analysis of R that a run compares its synthetic data with.

The data root is `--data-root`, else `$REAGENT_DATA`, else `./data`. Runs use the same rule.
`--classes` limits the Objects365 and ADE20K scripts to some of their classes. Every image and mask
is checked against its sha256.

**Objects365 is a large download.** Its terms don't allow us to host the images, and the ones the
paper used (6 GB on disk) are spread over all 95 of its official archives (368 GB). The script downloads
the archives a few at a time, keeps the paper's images and deletes the rest, so it needs little
disk. It can be stopped and run again. With a copy of Objects365 at hand, use `--source`.

See [data/README.md](data/README.md) for:
- where each dataset comes from;
- what the frozen manifests hold;
- the labels. Detection's boxes and segmentation's masks are GroundingDINO and SAM3
  pseudo-labels, with a few exceptions;
- `--source` for a copy you already have, and `--regenerate-masks`.

**The analysis of R** (`analysis/fold_<NNNN>/`) holds:
- ρ_R, the property measurements of every real val image or box;
- the capture-style reference;
- the JPEG blockiness;
- classification's teacher probe.

The setup scripts install it for budgets 50-500. `scripts/analyze.py` builds it for any budget.
ρ_R and the style reference need the Qwen server; the probe uses a GPU if there is one.

```bash
python scripts/analyze.py --class chair --real-n 1000
```

## Configuration

A run is one class, one real-data budget, one seed and, optionally, ablations. The classes are:
- detection (Objects365): fire_extinguisher, helicopter, saxophone;
- segmentation (ADE20K): chair, lamp, painting;
- classification (Oxford-IIIT Pet): pets10, one run over the paper's 10 breeds.

```bash
python scripts/run.py --class fire_extinguisher --real-n 50 --seed 0 --print-config
python scripts/run.py --class helicopter --real-n 50 --ablate no_df,no_if --out runs/heli_ablation
```

The configuration is layered, and the resolved result is saved in the run as `config.yaml`:

| Layer | What it holds |
|---|---|
| `configs/ours.yaml` | The method as run for the paper. |
| `configs/tasks/<task>.yaml` | Task-specific settings. |
| `configs/classes/<class>.yaml` | The class: its data and its own values (under `per_real_n`, values for one budget only). |
| `configs/ablations/<name>.yaml` | One overlay per `--ablate` name. |
| `--set key.path=value` | Individual overrides. |

**Paper terms:**

| Paper | Flag or key |
|---|---|
| N, the real-data budget | `--real-n` |
| Images per iteration, iterations | `budget.images_per_iter` (250), `budget.max_iters`, `budget.target_images` (2,500) |
| ModelFeedback (MF), ImageFeedback (IF), DistributionFeedback (DF), RealizationFeedback (RF) | `feedback.model`, `feedback.image`, `feedback.distribution`, `feedback.realization`; ablated with `--ablate no_mf`, `no_if`, `no_df`, `no_rf` |
| Aug | `augment.mode` (`fixed` / `off`); `--ablate no_aug` |
| Factorized prompts (scenes × capture styles) | `prompts.factorized`; `--ablate unified_prompts` for one call per prompt |
| The scene writer's example prompts | `prompts.exemplars` (the class's file), `prompts.exemplars_per_batch` (4) |
| The ablation table's rows | Ours: no flag. +IF: `no_df`. +MF: `no_df,no_if`. +RF: `no_df,no_if,no_mf`. No FB: `no_feedback,oneshot` (detection), `no_feedback,no_aug,unified_prompts,oneshot,no_feedback_minimal` (segmentation), `no_df,no_if,no_mf,no_rf` (classification). |
| The diagnosis agent's model | `diagnosis.backend`: `claude` (default), or `--ablate qwen_diagnosis` / `gpt_diagnosis` for detection and segmentation |

`configs/paper/experiments.yaml` lists the flags of every run in the paper.

## Running

```bash
python scripts/run.py --class fire_extinguisher --real-n 50 --seed 0 --out runs/fe50_s0
```

A run iterates until `budget.max_iters` iterations, or until the accepted training set holds
`budget.target_images` images. Each iteration:
1. **Generates images:** the scene writer, then FLUX.2 klein, the annotator and the property
   measurements.
2. **Trains** the task's model on the accumulated pool.
3. **Evaluates** it on the real val split and on the held-out set.
4. **Lets the diagnosis agent write the next iteration's feedback.**

| Task | Annotator | Model | Metric |
|---|---|---|---|
| detection | GroundingDINO (boxes) | YOLO26n | COCO AP@[.5:.95] |
| segmentation | SAM3 (masks) | YOLO26n-sem, with a one-class head | foreground IoU, pooled over the split |
| classification | a teacher: DINOv3-B with a linear probe trained on the fold's real val images | YOLO26n-cls | balanced accuracy |

**Segmentation** scores and diagnoses against the SAM3 masks of the real splits, the same
annotator as its synthetic data.

**Classification** writes each prompt for an assigned breed.
- The iteration's images are split over the breeds: evenly in iteration 1, then by a Qwen call
  that reads each breed's recall. The teacher's top breed is an image's label.
- The diagnosis agent reads accuracy per photo stratum, per breed, and the most frequent
  confusions.
- The image agent opens collages of the most confused breed pairs.

**GPUs:** the harness runs its labelling models and the trainer on the GPUs it can see. The
trainer uses all of them (`training.devices: auto`); the paper's runs each saw one GPU. On a
machine that also runs the servers, restrict the harness to free GPUs with
`CUDA_VISIBLE_DEVICES`. If the servers run elsewhere, point the run at them:
`--set servers.llm_url=http://HOST:8000 --set servers.flux_url=http://HOST:8180`.

**Resuming:** re-running the same command resumes the run where it stopped. That covers
interruption (Ctrl-C or SIGTERM stop the trainer with it) and a run lost with its node. The run
directory's `config.yaml` must still describe the same experiment; only the server addresses may
change.

**Continuing with other settings:** a finished run can continue from its next iteration. Add
`--extend` and the new values to its command, for example
`--set budget.images_per_iter=1000 --set budget.max_iters=17`.
- The change is recorded in the run's `config_history.yaml`.
- Each iteration's `summary.yaml` names the settings it ran under.
- Re-running the original command afterwards resumes the extended run.

**Claude:** when the account runs out of usage, the run waits and retries rather than falling
back. Each agent call's cost is in `agent_log.jsonl`.

**Caches:** Qwen's measurement answers, the val crops and the style references are cached under
`$REAGENT_CACHE` (default `./cache`), so later runs of the same class reuse them.

**What a run writes:**

| Path | What |
|---|---|
| `RUN.md` | One row per iteration: images, pool size, val and held-out score, the pool verdict. |
| `config.yaml`, `config_history.yaml` | The resolved settings, and any `--extend` changes. |
| `runs/iter_<N>/iteration.md` | One page per iteration. |
| `runs/iter_<N>/summary.yaml` | The iteration's numbers; its presence marks the iteration complete. |
| `runs/iter_<N>/generate_stage/` | The prompts, every candidate image with its record, the training set. |
| `runs/iter_<N>/training_stage/` | The pool, the trainer's outputs, the val and held-out scores. |
| `runs/iter_<N>/diagnosis_stage/` | The measurements, every agent's request and reply, the feedback. |
| `agent_log.jsonl`, `llm_usage.jsonl` | Every agent call (task, tool calls, reply, cost) and every Qwen request. |
| `diagnosis_memory.yaml`, `pool_state.json` | The diagnosis agent's memory and the pool verdicts. |

## Reproducing the paper

Results vary from run to run: the models sample, so the generated data differs each time.
- **What to expect:** a rerun lands near the paper's numbers, not on them. Retraining one
  iteration's exact images with a different trainer seed alone moves held-out AP by about ±0.01.
- **The list:** `configs/paper/experiments.yaml` lists the paper's 480 runs in groups (the main
  runs, each row of the ablation table, the diagnosis-agent backends, unified prompts, the runs
  extended past 2,500 images). Each run names the tables and figures that read it.

```bash
python scripts/sweep.py --group main --class chair --real-n 50 --dry-run   # the commands, and each run's state
python scripts/sweep.py --used-by tab:ablation_3 --task segmentation --seed 0
python scripts/sweep.py --real --class chair --devices 0,1,2,3             # the Real baseline
python scripts/summarize.py --runs runs/paper --out results/
```

**`scripts/sweep.py`** runs a selection one run at a time, into
`runs/paper/<group>/<class>/fold<NNNN>_r<seed>`.
- It selects with `--group`, `--used-by` (a paper label), `--task`, `--class`, `--real-n` and
  `--seed`.
- Re-running a sweep skips what is done and resumes what was interrupted.
- An extended run starts as a copy of its main run, then continues step by step with `--extend`.
- `--print` writes the commands for a scheduler. `--list` takes your own list in the same format.
- The whole list is far more than anyone needs to run.

**`scripts/real_baseline.py`** trains the task's model on a budget's real images alone, with 5-fold
cross-validation of the budget's fold.
- Each split trains on 4/5 of the positives and validates on the rest of the images. For
  classification it is 4/5 of the images, stratified by breed.
- It uses the loop's training recipe at every budget (300 epochs, patience 50, batch 16 on one
  GPU), and scores the held-out set with the loop's scorer.
- `--devices 0,1,2,3` trains four splits at once, and a rerun resumes.
- It writes `runs/real/<class>/real_baseline.json` and `REAL.md`, with the held-out mean and
  standard deviation per budget.

**`scripts/summarize.py`** rebuilds the paper's tables and figure data from the runs and the Real
baseline, as markdown and CSV.
- Each table reads the runs by the paper's own rule (`configs/paper/tables.yaml`): Tab. 1 at
  iteration 10, Tab. 3 the last iteration, the heatmap the best score so far, and Tab. 2 the
  score at each image count.
- Every number is relative to the Real baseline of its class at 500 real images.
- Each cell gives its number of runs, and missing runs are listed, so a partial sweep is fine.

## Adding a class

`data/new_class/build.py` builds a new class:
- it draws its folds (N positives and 3N negatives, nested, with the paper's seeds) and a
  held-out set;
- labels them with the task's annotator;
- writes the class's config and axes file.

Then run `scripts/analyze.py` and `scripts/run.py` as for any class.

```bash
python data/new_class/build.py ade20k --class bed --ade-id 8 --ade-dir ADEChallengeData2016
python data/new_class/build.py objects365 --class kite --category-id ID --train-json ... --val-json ... \
    --images-train DIR --images-val DIR
python data/new_class/build.py imagefolder --class mydata --train-dir DIR --heldout-dir DIR
```

Every paper class has hand-written example prompts for the scene writer, in
`reagent/assets/prompt/<task>/exemplars/`, and class questions for the VLM instrument, in
`reagent/assets/axes/`. Both are up to you for a new class. Without them the scene writer sees
no examples, and only the class-agnostic properties are measured.

## Tests

```bash
pytest   # CPU only: the servers and the Qwen calls run against stubs
```

## Troubleshooting

- **A server isn't ready.** `bash servers/launch.sh status` shows each replica and worker. Qwen's
  first start takes about 5 minutes (it compiles), or 20 if the environment is on NFS. Logs are in
  `runs/servers/logs/`. A run waits for FLUX to become healthy (`flux.health_wait_minutes`).
- **A run stopped.** Re-run the same command; it resumes. If it says the configuration changed,
  compare the command with the run's `config.yaml`. To change settings on purpose, use `--extend`.
- **The Claude account is out of usage.** The run waits and retries, and the console says so. It
  doesn't fall back to another model.
- **Out of GPU memory in training.** The harness needs a GPU the servers don't use; set
  `CUDA_VISIBLE_DEVICES`.
- **CUDA errors on an older driver.** Rebuild with `bash setup.sh --cuda 12.9`.
- **Usage reporting:** ultralytics sends anonymous usage events unless they're turned off
  (`yolo settings sync=False`). ReAgent doesn't change that setting.

## Licenses

**The code:** MIT ([LICENSE](LICENSE)).

**The models and ultralytics** are installed separately and keep their own licenses:

| Model | Used for | License |
|---|---|---|
| [Qwen3.5-35B-A3B-GPTQ-Int4](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4) | prompts, measurements, allocation | Apache 2.0 |
| [FLUX.2 klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) | image generation | FLUX Non-Commercial License (it also covers the images it generates) |
| [GroundingDINO base](https://huggingface.co/IDEA-Research/grounding-dino-base) | detection labels | Apache 2.0 |
| [SAM3](https://huggingface.co/facebook/sam3) | segmentation labels | SAM License |
| [DINOv3 ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) | classification teacher | DINOv3 License |
| [YOLO26 / ultralytics](https://github.com/ultralytics/ultralytics) | the trained models | AGPL-3.0 |
| Claude (Anthropic) | the agents | Anthropic's terms of service |

**The datasets:**

| Dataset | Terms |
|---|---|
| [Objects365](https://www.objects365.org/download.html) | Annotations: CC BY 4.0. Images: academic use only; the copyright stays with their owners, and the images may not be redistributed. |
| [ADE20K](https://ade20k.csail.mit.edu/terms/) | Annotations: BSD-3. Images: non-commercial research and educational use. |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | CC BY-SA 4.0; the copyright of the images stays with their owners. |

## Citation

```bibtex
@misc{guo2026selfimprovingagenticdatageneration,
  title         = {Self-Improving Agentic Data Generation},
  author        = {Andrew Y. Guo and Anagh Malik and Howard Xiao and Albert Y. Guo and Gordon Wetzstein and Kiriakos N. Kutulakos and David B. Lindell},
  year          = {2026},
  eprint        = {2612.09394},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.09394}
}
```
