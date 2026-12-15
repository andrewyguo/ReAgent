# Model servers

ReAgent calls two HTTP servers. Both run from the same environment as the harness (`setup.sh`).

| Server | Model | Used for | Port |
|---|---|---|---|
| Qwen3.5 on vLLM (`qwen_vllm/`) | `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` | writing prompts and capture styles, measuring image properties (VLM), detection's and segmentation's style and image agents, classification's allocation | 8000 (OpenAI-compatible `/v1`) |
| FLUX.2 klein (`flux2_klein/`) | `black-forest-labs/FLUX.2-klein-9B` | generating images | 8180 |

The labelling models (GroundingDINO, SAM3, DINOv3) run inside the harness and need no server.

## Start, check, stop

```bash
source env.sh
bash servers/launch.sh start --qwen-gpus 0 --flux-gpus 1,2,3   # the paper's single-node layout
bash servers/launch.sh status
bash servers/launch.sh stop
```

- **Qwen:** one vLLM replica per GPU in `--qwen-gpus`, behind a gateway on port 8000.
  - The replicas use the int4 checkpoint with the paper's settings: 32k context, 128 concurrent
    sequences, constrained JSON with xgrammar, and thinking off unless a request turns it on.
  - The first start takes about 5 minutes: vLLM compiles the model and its GPU kernels, into the
    environment's `server-cache/` (about 20 minutes if that is on NFS). Later starts reuse them.
- **FLUX:** one worker per GPU in `--flux-gpus`, behind a gateway on port 8180.
  - Each worker holds the whole 9B model in bf16 (about 37 GB peak at 1024 x 1024) and generates
    one image at a time, with 4 steps at guidance 1.0.
- **GPUs:** each replica and each worker needs its own 48 GB GPU, and a GPU can't serve both.
- **Where things go:**
  - Logs, PID files and generated images: `runs/servers/` (`--run-dir`).
  - Weights are read from `--models-dir`, offline. Download them first with
    `python scripts/download_models.py`.
  - `--dry-run` prints the exact commands.
- **Network:** both gateways listen on all interfaces (`--host 0.0.0.0`), so a harness on another
  machine can reach them. Use `--host 127.0.0.1` to keep them local. They have no authentication.

## Pointing the harness at the servers

The harness expects the servers at `http://localhost:8000` (Qwen) and `http://localhost:8180`
(FLUX). If they run on another machine, pass their addresses to the run:

```bash
python scripts/run.py ... --set servers.llm_url=http://HOST:8000 --set servers.flux_url=http://HOST:8180
```

A resumed run may use new addresses; they are the only settings allowed to change.

The harness uses the servers for the whole run, not only while generating:
- the scene and style writers;
- the property measurements;
- the agents that run on Qwen (detection's and segmentation's style and image agents);
- classification's allocation.

`python scripts/check_env.py --servers --llm-url http://HOST:8000 --flux-url http://HOST:8180`
checks that both answer.

## Troubleshooting

- **A replica takes a long time to come up the first time.** It compiles: about 5 minutes, or 20
  with the environment on NFS. `launch.sh` waits up to 40 minutes and prints progress. The
  replica's log is in `runs/servers/logs/qwen-<i>.log`.
- **CUDA errors at startup on an older driver.** The default environment uses CUDA 13.0 wheels,
  which need NVIDIA driver >= 580. Rebuild with `bash setup.sh --cuda 12.9`.
- **Sharding one Qwen replica over two GPUs.** This is not needed for the int4 checkpoint, which
  fits one 48 GB GPU. On GPUs without NVLink, tensor parallelism can hang in vLLM's custom
  all-reduce; add `--disable-custom-all-reduce` if you change `--tensor-parallel-size`.
