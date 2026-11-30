# BlenderFaceBench

**Interactive 3D head reconstruction in Blender for multimodal coding agents**

[![Homepage](https://img.shields.io/badge/Homepage-BlenderFaceBench-green)](https://blenderfacebench.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.36353-b31b1b.svg)](https://arxiv.org/pdf/2611.36353)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-BlenderFaceBench-yellow)](https://huggingface.co/datasets/VectorZhao/BlenderFaceBench)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**English** | [中文](README_CN.md)

An agent sees one frontal render of a human head and writes a self-contained Blender Python script that rebuilds the head surface in a fixed canonical frame. During a 60-minute session it can run Blender, render its result from any angle, look at the images and fix its code. A separate offline verifier then replays the final script in a fresh Blender and scores the geometry against a private ground-truth mesh, without any alignment.

![Overview of BlenderFaceBench](https://blenderfacebench.github.io/assets/images/fig1-overview.png)

*Overview of BlenderFaceBench: (a) four data sources provide 130 canonicalized heads and single-view frontal references; (b) a multimodal coding agent iteratively edits a Blender script and inspects its own renders; (c) clean offline replay scores canonical geometry against private ground truth.*

## News

- **2026-11** Paper released on [arXiv](https://arxiv.org/pdf/2611.36353) and [project homepage](https://blenderfacebench.github.io/) launched.
- **2026-11** Code release: task builder, container images, verifier, LLM gateway, the four agent harnesses of the paper and the scripts that run every experiment against a self-hosted model.

## Overview

Coding agents can now drive Blender: write a script, run it, look at the render, change the geometry. Existing 3D benchmarks for such agents mostly check whether objects and scenes are *semantically* right. Faces are a sharper test. All heads share the same layout, and a few millimetres on the brow, the nose bridge or the jaw are what make one person look like another, so "this is a face" says nothing about success.

BlenderFaceBench measures how far agents get past that point:

- **Task.** One 512×512 orthographic frontal render (grey clay, fixed lights). The answer is `/app/submission/solution.py`, a bpy script that builds the head from an empty scene. Whatever that file holds when the session ends is the answer.
- **Two starting points.** In the *easy* split the agent starts from a working script that builds the ICT mean face (leave-one-out for ICT targets) and edits it toward the target. In the *default* split it starts from an empty scene.
- **Strict scoring.** Area-sampled F-score at 0.5% and 2% of the ground-truth diagonal, in the canonical frame with no ICP or similarity alignment. Scale and depth errors stay in the score. Two relative scores are also reported: an *identity* score (closer to this person than to a random other one?) and a *gain* over the starting mesh. A silhouette IoU on 10 hidden views catches surfaces that only look right from the front.
- **Isolation.** Every trial is a fresh container that can reach only the LLM gateway. The verifier is a separate offline container that receives nothing but `solution.py`.

The main evaluation set has 100 parametric heads from ICT-FaceKit. FaceScape scans, FLAME and MPFB heads (10 each) check whether conclusions transfer to other data sources.

### Editing trajectories

Five complete agent editing trajectories from starting geometry to final reconstruction (each frame shows the target reference, editing step, and token usage; see the [project homepage](https://blenderfacebench.github.io/#trajectories) for full details):

| (a) GPT-6 Astra (high) · `ict_068` | (b) GPT-6 Luna · `ict_073` | (c) DeepSeek-V4.1-Flash · `ict_013` | (d) GPT-6 Astra (low) · `ict_051` | (e) GLM-5.3-Flash · `mpfb_003` |
| :---: | :---: | :---: | :---: | :---: |
| ![GPT-6 Astra (high) on ict_068](https://blenderfacebench.github.io/assets/trajectories/a_astrahigh_ict_068.gif) | ![GPT-6 Luna on ict_073](https://blenderfacebench.github.io/assets/trajectories/b_luna_ict_073.gif) | ![DeepSeek-V4.1-Flash on ict_013](https://blenderfacebench.github.io/assets/trajectories/c_deepseek1017_ict_013.gif) | ![GPT-6 Astra (low) on ict_051](https://blenderfacebench.github.io/assets/trajectories/d_astralow_ict_051.gif) | ![GLM-5.3-Flash on mpfb_003](https://blenderfacebench.github.io/assets/trajectories/e_glm_mpfb_003.gif) |
| *Target-directed refinement* | *Gradual geometric improvement* | *Non-monotonic editing* | *Degradation and recovery* | *Limited facial deformation* |

## Main results

100 ICT targets, easy split (start = mean face), terminus-2-vision, 60 minutes, one trial per target. F is F@0.5%. Gain = (F − F<sub>init</sub>) / (1 − F<sub>init</sub>) with a 95% t-interval. Identity = (F − F<sub>other</sub>) / (1 − F<sub>other</sub>), where F<sub>other</sub> is the target's mean F against the other 99 identities.

| Agent / method | F@0.5% | F@2% | Hidden IoU | Identity | Gain [95% CI] |
| --- | ---: | ---: | ---: | ---: | --- |
| GPT-6 Astra (high) | **0.321** | **0.797** | 0.898 | **+0.174** | **+0.118** [+0.099, +0.137] |
| Claude Opus 5.5 (high) | 0.297 | 0.773 | **0.900** | +0.145 | +0.087 [+0.073, +0.102] |
| GPT-6 Astra (low) | 0.281 | 0.764 | 0.892 | +0.126 | +0.065 [+0.050, +0.081] |
| Claude Opus 5.5 (none) | 0.277 | 0.757 | 0.889 | +0.120 | +0.061 [+0.048, +0.074] |
| Claude Sonnet 5.5 | 0.277 | 0.758 | 0.887 | +0.121 | +0.061 [+0.048, +0.074] |
| GPT-6 Luna | 0.268 | 0.750 | 0.885 | +0.109 | +0.049 [+0.037, +0.060] |
| DeepSeek-V4.1-Flash | 0.258 | 0.726 | 0.891 | +0.097 | +0.034 [+0.017, +0.051] |
| GLM-5.3-Flash | 0.251 | 0.718 | 0.867 | +0.088 | +0.026 [+0.009, +0.043] |
| Qwen3.8-27B | 0.245 | 0.711 | 0.879 | +0.082 | +0.019 [+0.004, +0.035] |
| Gemini 3.5 Flash-Lite | 0.182 | 0.587 | 0.791 | +0.005 | −0.064 [−0.085, −0.043] |
| DECA (single-image FLAME regression) | 0.219 | 0.651 | — | +0.050 | −0.016 [−0.028, −0.003] |
| Hunyuan3D-2 (image-to-3D) | 0.190 | 0.551 | — | +0.014 | −0.057 [−0.076, −0.038] |
| *Mean-face start* | 0.229 | — | — | +0.062 | 0 |
| *ICT 3DMM frontal fit (reference)* | 0.297 | 0.760 | — | +0.144 | — |

The best configuration closes about 12% of the gap between the mean face and a perfect match. From an empty scene (default split), 3 of 200 trials reach a positive identity score.

## How it works

```mermaid
flowchart LR
    subgraph HOST["one Linux host"]
        H["harbor run<br/>(orchestrates trials)"]
        GW["LLM gateway :4000<br/>per-trial key, sampling,<br/>image trimming, request logs"]
        subgraph TRIAL["one trial (Podman)"]
            A["agent container<br/>Blender 5.2.1 + bench-preview<br/>reference image, task.json"]
            V["verifier container<br/>offline, ground truth"]
        end
        M["vLLM server<br/>(key known only to the gateway)"]
    end
    H --> TRIAL
    A -->|"trial key"| GW --> M
    A -->|"solution.py only"| V
```

- **Tasks** are generated from the Hugging Face dataset with `scripts/build_tasks.py`, one [Harbor](https://github.com/harbor-framework/harbor) task per sample. Only `tests/` holds ground truth, and it is baked into the per-task verifier image, never into the agent's container.
- **Agent image**: Ubuntu 24.04, Blender 5.2.1 (Cycles on CPU), `bench-preview` / `bench-check` (run a script exactly as the grader does and render clay views) and the pinned agent CLIs.
- **Agents** (`AGENTS=`): `terminus-2-vision` (Harbor's terminus-2 plus a `view_image` command; the main harness), `codex` (Codex CLI 0.162.1), `opencode` (1.18.35) and `hermes` (Hermes Agent v0.21.6).
- **Gateway** (`blenderfacebench/gateway.py`): the only model endpoint a trial can reach. It issues one HMAC key per trial and enforces the profile's sampling and output cap. It keeps the first and the five most recent images, retries context overflows with a smaller output cap, and logs every request.
- **Verifier** (`images/verifier/grade.py`): replays `solution.py` alone (≤ 500k triangles, ≤ 120 s), computes the canonical F-scores on 100k area samples, renders ray passes for the 10 hidden views, and in the easy split also scores the starting script the same way.

## Layout

```
BlenderFaceBench/
├── blenderfacebench/            # Python package
│   ├── hub.py, cli.py           #   fetch a pinned dataset revision; `python -m blenderfacebench`
│   ├── geometry.py, surface.py  #   canonical-frame surface metrics (F-score, Chamfer)
│   ├── face_regions.py          #   F-scores per face part (brow/eyes, nose, mouth, jaw, ears)
│   ├── blender/                 #   Blender worker + readers for its embedded geometry snapshots
│   ├── agents.py                #   Harbor agents: terminus-2-vision, prebuilt Codex/opencode/Hermes
│   └── gateway.py               #   the LLM gateway (aiohttp)
├── images/                      # Containerfiles: base (agents), blender (agent image), verifier
├── scripts/
│   ├── setup.sh                 #   venv + Compose + Podman API + images (idempotent)
│   ├── build_tasks.py           #   dataset -> Harbor tasks (default / easy split)
│   ├── build_mean_face.py       #   ICT mean faces for the easy split (from ICT-FaceKit)
│   ├── serve_vllm.sh            #   start|stop|status a vLLM server for a model preset
│   ├── gateway.sh               #   start|stop|status the gateway; issue test keys
│   ├── run_agents.sh            #   one Harbor job: agents × tasks behind the gateway
│   ├── run_eval.sh              #   one job per agent, a retry pass, then the score tables
│   ├── run_paper.sh             #   the paper's four experiment groups for one model
│   ├── aggregate.py             #   jobs -> per-sample scores and summary tables
│   └── face_metrics.py          #   jobs -> face-part scores (the face columns of the paper)
├── configs/
│   ├── gateway/*.toml           #   gateway profiles (sampling) per model preset
│   ├── jobs/*.yaml              #   oracle job configs
│   ├── ict20.txt                #   the 20 ICT samples of the harness / difficulty comparisons
│   └── ict_manifest.json        #   identity weights of the 100 ICT samples
├── reference/                   # per-sample reference lines (other-identity and mean-face F-scores)
├── smoke/                       # infrastructure smoke tasks (no Blender, no ground truth)
└── tests/                       # unit tests (no GPU, no containers)
```

Generated and downloaded data stays out of git: `data/` (dataset), `init-mean-face/`, `datasets/` (tasks with ground truth), `jobs/` (Harbor jobs, gateway logs) and `results/`.

## Requirements

- Linux x86_64 with root and [Podman](https://podman.io/) ≥ 4 (tested: Podman 4.9.4, cgroup v1, kernel 5.4). Docker is not needed.
- Outbound HTTP(S) for setup (directly or through `http_proxy` / `https_proxy`). `setup.sh` installs [uv](https://docs.astral.sh/uv/) if it is missing.
- For the model: GPUs and an environment with [vLLM](https://github.com/vllm-project/vllm) (tested with vLLM 0.29.0). Qwen3-VL-8B-Instruct needs one GPU.
- CPU for the trials: each trial gets 8 CPUs and 16 GB; 32 concurrent trials (the paper's setting) want a large host.

## Quick start

### 1. Setup

```bash
git clone https://github.com/HaochenZhao/BlenderFaceBench.git && cd BlenderFaceBench
cp .env.example .env              # optional: HF_HOME, HF_TOKEN, proxies, GPUs
bash scripts/setup.sh             # .venv (Harbor 0.24.0, pinned and hashed), Compose, Podman API, images
source env.sh                     # in every new shell
python -m pytest -q tests         # unit tests, no GPU
```

`setup.sh` builds four local images: `localhost/blenderfacebench/{base,agents,blender,verifier}:1.2`. A first run takes about 30 minutes, mostly downloads and the agent CLIs' installs; later runs take seconds. The Podman API socket does not survive a reboot. If `harbor run` says the compose provider is not working, run `bash scripts/podman-service.sh start`.

### 2. Data and tasks

```bash
# BlenderFaceBench v1.2 (130 samples) with ground truth, verified against the manifest's SHA256
python -m blenderfacebench fetch --dest data --with-private

# default split: start from an empty scene
python scripts/build_tasks.py --data data                          # -> datasets/blenderfacebench-v1.2

# easy split: start from the ICT mean face, rebuilt from ICT-FaceKit (MIT)
git clone https://github.com/USC-ICT/ICT-FaceKit third_party/ICT-FaceKit
python scripts/build_mean_face.py --facekit third_party/ICT-FaceKit --data data   # -> init-mean-face/
python scripts/build_tasks.py --data data --init-dir init-mean-face \
    --out datasets/blenderfacebench-v1.2-easy

# check the grading chain without a model: the oracle rebuilds the GT mesh and scores 1.0
harbor run -c configs/jobs/smoke-oracle.yaml
harbor run -c configs/jobs/oracle.yaml
```

### 3. Model and gateway

```bash
# a vLLM server on this host (preset qwen3-vl-8b: Qwen/Qwen3-VL-8B-Instruct, GPU 0)
MODEL=qwen3-vl-8b GPUS=0 bash scripts/serve_vllm.sh start
# the gateway on :4000 with configs/gateway/qwen3-vl-8b.toml
MODEL=qwen3-vl-8b bash scripts/gateway.sh start
bash scripts/gateway.sh status
```

`serve_vllm.sh` needs `vllm` on `PATH` (or `VLLM=/path/to/bin/vllm`) and reads the weights from the Hugging Face cache (`HF_HOME`). The server requires a key that only the gateway holds, so a container cannot reach the model directly.

### 4. Run agents

```bash
# smoke tasks (the vision one checks that the agent really sees images), a minute or two
MODEL=qwen3-vl-8b AGENTS="terminus-2-vision codex opencode hermes" bash scripts/run_agents.sh

# a few benchmark tasks with the main harness
MODEL=qwen3-vl-8b DATASET=datasets/blenderfacebench-v1.2-easy TASKS="ict_002 ict_005 fs_pub_122" \
    JOB_NAME=try-easy bash scripts/run_agents.sh
python scripts/aggregate.py jobs/try-easy

# a full run with a retry pass and tables in results/<RUN>/
MODEL=qwen3-vl-8b RUN=qwen3vl8b-main DATASET=datasets/blenderfacebench-v1.2-easy \
    TASKS="$(printf 'ict_%03d ' $(seq 0 99))" CONCURRENCY=16 bash scripts/run_eval.sh
```

Each trial writes `jobs/<job>/<trial>/` (agent logs, trajectory, `verifier/reward.json`, `verifier/report.json`). The gateway writes every request and response to `jobs/gateway/<profile>/<trial>/`. Running a job again with the same `JOB_NAME` (or `RUN`) resumes it.

## Reproducing the paper

`scripts/run_paper.sh` runs all four experiment groups of the paper for one model at once (32 concurrent sessions, 60 minutes each, 128k context, one trial per task):

| Group | Tasks | Split | Agents | Concurrency |
| --- | --- | --- | --- | ---: |
| main | 100 ICT | easy | terminus-2-vision | 16 |
| xdomain | 10 FaceScape + 10 FLAME + 10 MPFB | easy | terminus-2-vision | 4 |
| default | ICT20 (`configs/ict20.txt`) | default | terminus-2-vision | 3 |
| harness | ICT20 | easy | codex, opencode, hermes | 3 each |

```bash
MODEL=qwen38-27b bash scripts/serve_vllm.sh start       # 8 GPUs
MODEL=qwen38-27b bash scripts/gateway.sh start
MODEL=qwen38-27b TAG=v12 nohup bash scripts/run_paper.sh > jobs/paper-qwen38.log 2>&1 &
cat results/qwen38-27b-v12-*/summary.md
```

For a quick end-to-end check of all four groups (≈ 10 minutes), shrink the task lists and the session to 5 minutes:

```bash
MODEL=qwen3-vl-8b TAG=check AGENT_TIMEOUT_MULTIPLIER=0.0833 \
    ICT100="ict_000 ict_001" ICT20="ict_002" XDOMAIN="fs_pub_122 flame_000 mpfb_000" bash scripts/run_paper.sh
```

The open-weight models of the paper have presets in `scripts/serve_vllm.sh` and profiles in `configs/gateway/`. The sampling below is enforced by the gateway; agents cannot override it.

| Preset (`MODEL=`) | Weights | Sampling | Reasoning |
| --- | --- | --- | --- |
| `qwen38-27b` | `Qwen/Qwen3.8-27B` | T 1.0, top-p 0.95, top-k 20 | thinking on, effort xhigh |
| `glm53-flash` | `zai-org/GLM-5.3-Flash` | T 0.2 | effort high |
| `deepseek-v41-flash` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | T 0.2 | effort high |
| `qwen3-vl-8b` | `Qwen/Qwen3-VL-8B-Instruct` | T 0.7, top-p 0.8, top-k 20 | — (not in the paper) |

All profiles cap a single output at 32,768 tokens and forward at most 6 images per request. There is no token budget: the 60-minute wall clock binds, and token usage is recorded per trial.

**Exactness.** The generated tasks (instruction, task.json, reference image, ground truth) are byte-identical to the ones used in the paper, and the verifier is the same code. `build_mean_face.py` is deterministic on a given machine, but float summation can differ across CPUs in the last bit (≤ 7×10⁻¹⁶ here), so a rebuilt starting mesh may differ from the paper's by one ulp. The verifier replays it in float32, and the starting scores we checked came out bit-identical to the paper's.

## Scoring

The verifier writes `verifier/reward.json` for every trial (all values in [0, 1]):

| Field | Meaning |
| --- | --- |
| `reward` | = `f02`, Harbor's headline reward |
| `f005`, `f01`, `f02`, `f05` | F-score at 0.5% / 1% / 2% / 5% of the GT diagonal (strictly less than) |
| `hidden_iou` | mean silhouette IoU over the 10 hidden views |
| `replay_success`, `submitted` | the script replayed / the answer file existed |
| `init_f005`, `init_f02`, ... | easy split only: the same scores for the starting script |

`report.json` next to it adds Chamfer distance, precision/recall, normal consistency and per-view IoU. **F@0.5% is the main metric**: resampling the same mesh already gives F@2% ≈ 1, so individual differences live at 0.5%. Only the part of the head above the chin plane (`z ≥ −1.05`) is scored; neck and shoulders neither help nor hurt.

`scripts/aggregate.py` keeps, per agent and sample, the latest trial that reached the verifier (a missing answer scores 0). It reports, per data subset, F@0.5%, F@2%, hidden IoU, the identity score with the number of positive samples, and, in the easy split, the starting F@0.5%, the mean gain and how many samples beat their start. Wall time, request counts and token usage come from the gateway logs.

`scripts/face_metrics.py` adds the paper's face-level columns from the same trials. It scores the replayed mesh the verifier leaves in `verifier/replay/` and, in the easy split, the task's starting mesh. Five face parts (brow/eyes, nose, mouth, jaw, ears) are boxes in the canonical frame built from each ground truth's landmarks, and a predicted point counts toward the part of its nearest ground-truth sample. The script reports F@0.5% per part, for the face as their union, the face gain over the start and the face normal error. A trial without a mesh scores 0, as for the whole head.

```bash
python scripts/face_metrics.py jobs/qwen3vl8b-main-* --data data --out results/qwen3vl8b-main/face
```

To score a mesh from another method directly (canonical frame, `.npz` with `vertices` and `faces`):

```bash
python -m blenderfacebench score my_ict_000.npz data/private/ict_000
```

## Using another model or agent

- **Another model.** Serve it with vLLM, either through a new preset in `scripts/serve_vllm.sh` or by hand with `--api-key` set to the content of `.secrets/vllm_api_key`. Copy a file in `configs/gateway/` and set `served_model`, `aliases` (Codex sends only the part after the last `/`), `upstreams`, the sampling and any `chat_extra` / `responses_extra` fields. Then start the gateway with that file and pass `PROFILE=<profile name>` to the run scripts.
- **Another agent.** Any Harbor agent works. Add an entry to the agent table in `scripts/run_agents.sh`. Installed agents need `extra_allowed_hosts: [<gateway host>]` and the per-trial key; see `blenderfacebench/agents.py` for how the existing ones receive it.

## Notes

- **Network.** Tasks run the agent phase with `no-network`. A job opens only the gateway host for installed agents (`extra_allowed_hosts`), through Harbor's nftables + gost egress sidecar. The allowlist is per host, not per port, which is why the vLLM server also requires a key. A TCP handshake to a blocked host still succeeds, so probe with real requests.
- **Prebuilt agents.** The agent CLIs are baked into the image at pinned versions, so a trial's setup only checks that they exist and downloads nothing.
- **Codex** gets a provider of its own (`model_providers.bfb`), so it compacts long contexts locally instead of sending a server-side compaction request that vLLM does not implement.
- **Hermes** registers `vision_analyze` only for models its catalog marks as vision-capable. `PrebuiltHermes` declares the served model vision-capable; the gateway adds the `detail` field to Hermes's image parts, which vLLM requires.
- **Podman** prints a compose banner on stdout that breaks Harbor's parsing; `configs/containers.conf` turns it off. Images are built with `podman build`, which receives the host proxy as build arguments. Per-task Dockerfiles only `COPY` on top of the prebuilt images.
- **Replay.** Blender on CPU can reorder or move a few vertices between hosts in the last bits. The verifier always replays in its own container, so scores within one setup are exactly reproducible.

## Data and licenses

The dataset ([`VectorZhao/BlenderFaceBench`](https://huggingface.co/datasets/VectorZhao/BlenderFaceBench), revision `v1.2`) has its own terms on its dataset card. They follow the sources: ICT-FaceKit (MIT), FaceScape (non-commercial research licence, publishable identities only), FLAME and MPFB. Generated task directories contain ground truth: keep them private and do not redistribute them. ICT-FaceKit is only needed to rebuild the easy split's mean faces.

## Citation

```bibtex
@misc{zhao2026blenderfacebenchevaluatingmultimodalcoding,
  title         = {BlenderFaceBench: Evaluating Multimodal Coding Agents on Interactive Fine-Grained 3D Head Reconstruction},
  author        = {Haochen Zhao and Yuanmeng Zhang and Dawei Zhu and Yifan Li and Zimo Meng and Zheng Li and Ruitao Liu and Bowen Qin and Yuhao Cheng and Haosheng Zou and Jeff Chen and Sujian Li},
  year          = {2026},
  eprint        = {2611.36353},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.36353},
}
```

## License

Code: Apache-2.0 ([LICENSE](LICENSE)). The dataset is released separately under the terms on its dataset card. Harbor, the agent CLIs, Blender and ICT-FaceKit keep their own licenses.
