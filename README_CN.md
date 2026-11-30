# BlenderFaceBench

**面向多模态编程智能体的交互式三维人头重建评测**

[![Homepage](https://img.shields.io/badge/Homepage-BlenderFaceBench-green)](https://blenderfacebench.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.36353-b31b1b.svg)](https://arxiv.org/pdf/2611.36353)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-BlenderFaceBench-yellow)](https://huggingface.co/datasets/VectorZhao/BlenderFaceBench)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[English](README.md) | **中文**

智能体只看到一张人头的正面渲染，需要写一段自包含的 Blender Python 脚本，在统一的规范坐标系里重建头部表面。一小时的会话里，它可以运行 Blender、从任意角度渲染自己的结果、查看图片并修改代码。会话结束后，独立的离线评分器在全新的 Blender 中重放最终脚本，与私有真值网格比较几何。

![BlenderFaceBench 流程概览](https://blenderfacebench.github.io/assets/images/fig1-overview.png)

*BlenderFaceBench 概览：(a) 四类数据来源提供 130 个规范化人头与正面单视角参考图；(b) 多模态编程智能体迭代修改 Blender 脚本并检视自身渲染结果；(c) 独立离线重放在规范坐标系中相对私有真值评分。*

## 动态

- **2026-11** 论文发布于 [arXiv](https://arxiv.org/pdf/2611.36353)，[项目主页](https://blenderfacebench.github.io/)上线。
- **2026-11** 代码开源：任务生成、容器镜像、评分器、LLM 网关、论文中的四种agent harness，以及用自部署模型跑完全部实验的脚本。

## 简介

编程智能体已经能够驱动 Blender：写脚本、执行、看渲染、改几何。现有面向这类智能体的三维评测，主要检查物体和场景在语义上是否正确。人脸是更严格的检验：所有人头的结构相同，眉弓、鼻梁或下颌上几毫米的差别，才是一个人与另一个人的区别。“这是一张脸”并不说明重建成功。

BlenderFaceBench 衡量智能体能否越过这一步：

- **任务**：一张 512×512 的正面正交渲染（灰色clay材质、固定光照）。答案是 `/app/submission/solution.py`，一段从空场景建出人头的 bpy 脚本；会话结束时这个文件里是什么，答案就是什么。
- **两种起点**：*easy* 档从一段能运行的平均脸脚本出发（ICT 目标使用留一法 ICT 平均脸），在它上面向目标修改；*default* 档从空白场景开始。
- **严格评分**：在规范坐标系中、不做 ICP 或相似变换对齐，按面积采样计算 GT 包围盒对角线 0.5% 和 2% 处的 F-score，尺度和深度误差都留在分数里。另报两个相对量：*身份分*（是否比随便另一个人更接近这个人）和相对起点的*提升*。10 个未给出视角上的轮廓 IoU 用来发现只在正面看起来对的表面。
- **隔离**：每个 trial 是一个新容器，只能连到 LLM 网关；评分器是另一个离线容器，只拿到 `solution.py`。

主评测集是 100 个 ICT-FaceKit 参数化人头；FaceScape 扫描、FLAME 和 MPFB 各 10 个，用来检验结论换一个数据来源是否仍然成立。

### 编辑轨迹示例

以下展示五条完整的智能体编辑轨迹，从初始几何逐步演化至最终重建（每帧标注参考目标、编辑步数与 token 用量，完整交互视图见[项目主页](https://blenderfacebench.github.io/#trajectories)）：

| (a) GPT-6 Astra (high) · `ict_068` | (b) GPT-6 Luna · `ict_073` | (c) DeepSeek-V4.1-Flash · `ict_013` | (d) GPT-6 Astra (low) · `ict_051` | (e) GLM-5.3-Flash · `mpfb_003` |
| :---: | :---: | :---: | :---: | :---: |
| ![GPT-6 Astra (high) on ict_068](https://blenderfacebench.github.io/assets/trajectories/a_astrahigh_ict_068.gif) | ![GPT-6 Luna on ict_073](https://blenderfacebench.github.io/assets/trajectories/b_luna_ict_073.gif) | ![DeepSeek-V4.1-Flash on ict_013](https://blenderfacebench.github.io/assets/trajectories/c_deepseek1017_ict_013.gif) | ![GPT-6 Astra (low) on ict_051](https://blenderfacebench.github.io/assets/trajectories/d_astralow_ict_051.gif) | ![GLM-5.3-Flash on mpfb_003](https://blenderfacebench.github.io/assets/trajectories/e_glm_mpfb_003.gif) |
| *目标导向的精细调整* | *渐进式几何改进* | *非单调编辑* | *退化与恢复* | *局部面部形变有限* |

## 主要结果

100 个 ICT 目标，easy 档（从平均脸出发），terminus-2-vision，60 分钟，每个目标一次。F 指 F@0.5%。提升 = (F − F<sub>init</sub>) / (1 − F<sub>init</sub>)，括号内为 95% t 区间；身份分 = (F − F<sub>other</sub>) / (1 − F<sub>other</sub>)，F<sub>other</sub> 是该真值对其余 99 个 ICT 个体的平均 F。

| 智能体 / 方法 | F@0.5% | F@2% | 未见视角 IoU | 身份分 | 提升 [95% 区间] |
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
| DECA（单图 FLAME 回归） | 0.219 | 0.651 | — | +0.050 | −0.016 [−0.028, −0.003] |
| Hunyuan3D-2（图像到三维） | 0.190 | 0.551 | — | +0.014 | −0.057 [−0.076, −0.038] |
| *平均脸起点* | 0.229 | — | — | +0.062 | 0 |
| *ICT 三维可变形模型正面拟合（参照）* | 0.297 | 0.760 | — | +0.144 | — |

最好的配置只补上了平均脸与完全重合之间约 12% 的差距；从空白场景开始（default 档），200 次试验中只有 3 次身份分为正。

## 工作方式

```mermaid
flowchart LR
    subgraph HOST["一台 Linux 主机"]
        H["harbor run<br/>（编排 trial）"]
        GW["LLM 网关 :4000<br/>每个 trial 一个 key、采样参数、<br/>图片裁剪、请求日志"]
        subgraph TRIAL["一个 trial（Podman）"]
            A["agent 容器<br/>Blender 5.2.1 + bench-preview<br/>参考图、task.json"]
            V["verifier 容器<br/>离线，含真值"]
        end
        M["vLLM 服务<br/>（key 只有网关持有）"]
    end
    H --> TRIAL
    A -->|"trial key"| GW --> M
    A -->|"只传 solution.py"| V
```

- **任务**：`scripts/build_tasks.py` 从 Hugging Face 数据集生成，每条数据一个 [Harbor](https://github.com/harbor-framework/harbor) task。只有 `tests/` 含真值，它被打进每个 task 自己的 verifier 镜像，永远不进 agent 容器。
- **agent 镜像**：Ubuntu 24.04、Blender 5.2.1（Cycles CPU）、`bench-preview` / `bench-check`（与评分器完全相同地运行脚本并渲染黏土图）以及固定版本的 agent CLI。
- **智能体**（`AGENTS=`）：`terminus-2-vision`（Harbor 的 terminus-2 加一个 `view_image` 命令，主实验使用）、`codex`（Codex CLI 0.162.1）、`opencode`（1.18.35）、`hermes`（Hermes Agent v0.21.6）。
- **网关**（`blenderfacebench/gateway.py`）：trial 唯一能访问的模型入口。它为每个 trial 签发 HMAC key，并强制 profile 的采样参数和输出上限。每个请求只保留第一张和最近五张图；上下文溢出时降低输出上限重试，并记录每一个请求。
- **评分器**（`images/verifier/grade.py`）：单独重放 `solution.py`（≤ 50 万三角面、≤ 120 秒），在 10 万个面积采样点上计算规范坐标系 F-score，为 10 个未见视角渲染光线 pass；easy 档还会用同样的方式给起点脚本打分。

## 目录结构

```
BlenderFaceBench/
├── blenderfacebench/            # Python 包
│   ├── hub.py, cli.py           #   下载固定版本的数据集；`python -m blenderfacebench`
│   ├── geometry.py, surface.py  #   规范坐标系表面指标（F-score、Chamfer）
│   ├── face_regions.py          #   面部各区域的 F-score（眉眼、鼻、嘴、下颌、耳）
│   ├── blender/                 #   Blender worker 及其内嵌几何快照的读取
│   ├── agents.py                #   Harbor agent：terminus-2-vision、预装的 Codex/opencode/Hermes
│   └── gateway.py               #   LLM 网关（aiohttp）
├── images/                      # Containerfile：base（agent CLI）、blender（agent 镜像）、verifier
├── scripts/
│   ├── setup.sh                 #   venv + Compose + Podman API + 镜像（可重复执行）
│   ├── build_tasks.py           #   数据集 -> Harbor task（default / easy 档）
│   ├── build_mean_face.py       #   easy 档的 ICT 平均脸（由 ICT-FaceKit 重建）
│   ├── serve_vllm.sh            #   按模型预设 start|stop|status 一个 vLLM 服务
│   ├── gateway.sh               #   start|stop|status 网关；生成测试 key
│   ├── run_agents.sh            #   一个 Harbor job：网关后面的 agents × tasks
│   ├── run_eval.sh              #   每个 agent 一个 job，补跑一次，再出分数表
│   ├── run_paper.sh             #   一个模型的论文四组实验
│   ├── aggregate.py             #   jobs -> 逐条分数与汇总表
│   └── face_metrics.py          #   jobs -> 面部分区分数（论文中的面部指标列）
├── configs/
│   ├── gateway/*.toml           #   各模型预设的网关 profile（采样参数）
│   ├── jobs/*.yaml              #   oracle job 配置
│   ├── ict20.txt                #   工具对比 / 难度对比共用的 20 个 ICT 样本
│   └── ict_manifest.json        #   100 个 ICT 样本的身份系数
├── reference/                   # 逐样本参照线（换一个人、平均脸的 F-score）
├── smoke/                       # 基础设施冒烟任务（不需要 Blender 和真值）
└── tests/                       # 单元测试（不需要 GPU 和容器）
```

下载和生成的数据不进 git：`data/`（数据集）、`init-mean-face/`、`datasets/`（含真值的 task）、`jobs/`（Harbor job、网关日志）和 `results/`。

## 环境要求

- Linux x86_64、root 权限和 [Podman](https://podman.io/) ≥ 4（已测试：Podman 4.9.4、cgroup v1、内核 5.4），不需要 Docker。
- 安装时需要访问外网（直连或通过 `http_proxy` / `https_proxy`）。若没有 [uv](https://docs.astral.sh/uv/)，`setup.sh` 会自动安装。
- 模型侧：GPU 和装有 [vLLM](https://github.com/vllm-project/vllm) 的环境（已测试 vLLM 0.29.0）。Qwen3-VL-8B-Instruct 只需一张卡。
- trial 侧的 CPU：每个 trial 8 CPU / 16 GB；论文设置下同时 32 个 trial，需要一台较大的机器。

## 快速开始

### 1. 安装

```bash
git clone https://github.com/HaochenZhao/BlenderFaceBench.git && cd BlenderFaceBench
cp .env.example .env              # 可选：HF_HOME、HF_TOKEN、代理、GPU
bash scripts/setup.sh             # .venv（Harbor 0.24.0，锁定版本和哈希）、Compose、Podman API、镜像
source env.sh                     # 每个新 shell 都要执行
python -m pytest -q tests         # 单元测试，不需要 GPU
```

`setup.sh` 会在本地构建四个镜像：`localhost/blenderfacebench/{base,agents,blender,verifier}:1.2`。首次运行约 30 分钟，主要是下载和安装 agent CLI；之后只需几秒。Podman API socket 重启后不会保留；如果 `harbor run` 提示 compose provider 不可用，执行 `bash scripts/podman-service.sh start`。

### 2. 数据与任务

```bash
# BlenderFaceBench v1.2（130 条），含真值，按 manifest 的 SHA256 校验
python -m blenderfacebench fetch --dest data --with-private

# default 档：从空白场景开始
python scripts/build_tasks.py --data data                          # -> datasets/blenderfacebench-v1.2

# easy 档：从 ICT 平均脸开始，平均脸由 ICT-FaceKit（MIT）重建
git clone https://github.com/USC-ICT/ICT-FaceKit third_party/ICT-FaceKit
python scripts/build_mean_face.py --facekit third_party/ICT-FaceKit --data data   # -> init-mean-face/
python scripts/build_tasks.py --data data --init-dir init-mean-face \
    --out datasets/blenderfacebench-v1.2-easy

# 不用模型检查评分链路：oracle 把真值网格写成脚本，应得 1.0
harbor run -c configs/jobs/smoke-oracle.yaml
harbor run -c configs/jobs/oracle.yaml
```

### 3. 模型与网关

```bash
# 在本机起 vLLM（预设 qwen3-vl-8b：Qwen/Qwen3-VL-8B-Instruct，GPU 0）
MODEL=qwen3-vl-8b GPUS=0 bash scripts/serve_vllm.sh start
# 在 :4000 起网关，配置为 configs/gateway/qwen3-vl-8b.toml
MODEL=qwen3-vl-8b bash scripts/gateway.sh start
bash scripts/gateway.sh status
```

`serve_vllm.sh` 需要 `PATH` 上有 `vllm`（或设置 `VLLM=/path/to/bin/vllm`），权重从 Hugging Face 缓存（`HF_HOME`）读取。服务要求一个只有网关持有的 key，容器无法绕过网关直连模型。

### 4. 运行智能体

```bash
# 冒烟任务（vision 那一条检查 agent 是否真能看到图），一两分钟
MODEL=qwen3-vl-8b AGENTS="terminus-2-vision codex opencode hermes" bash scripts/run_agents.sh

# 用主实验外壳跑几条评测数据
MODEL=qwen3-vl-8b DATASET=datasets/blenderfacebench-v1.2-easy TASKS="ict_002 ict_005 fs_pub_122" \
    JOB_NAME=try-easy bash scripts/run_agents.sh
python scripts/aggregate.py jobs/try-easy

# 完整一轮：失败的 trial 补跑一次，分数表写到 results/<RUN>/
MODEL=qwen3-vl-8b RUN=qwen3vl8b-main DATASET=datasets/blenderfacebench-v1.2-easy \
    TASKS="$(printf 'ict_%03d ' $(seq 0 99))" CONCURRENCY=16 bash scripts/run_eval.sh
```

每个 trial 写入 `jobs/<job>/<trial>/`（agent 日志、轨迹、`verifier/reward.json`、`verifier/report.json`）；网关把每个请求和响应写到 `jobs/gateway/<profile>/<trial>/`。用相同的 `JOB_NAME`（或 `RUN`）再次运行即为续跑。

## 复现论文

`scripts/run_paper.sh` 为一个模型同时运行论文的四组实验（共 32 个并发会话，每个 60 分钟，128k 上下文，每个任务一次）：

| 组 | 任务 | 起点 | 智能体 | 并发 |
| --- | --- | --- | --- | ---: |
| main | 100 个 ICT | easy | terminus-2-vision | 16 |
| xdomain | FaceScape、FLAME、MPFB 各 10 个 | easy | terminus-2-vision | 4 |
| default | ICT20（`configs/ict20.txt`） | default | terminus-2-vision | 3 |
| harness | ICT20 | easy | codex、opencode、hermes | 各 3 |

```bash
MODEL=qwen38-27b bash scripts/serve_vllm.sh start       # 8 张卡
MODEL=qwen38-27b bash scripts/gateway.sh start
MODEL=qwen38-27b TAG=v12 nohup bash scripts/run_paper.sh > jobs/paper-qwen38.log 2>&1 &
cat results/qwen38-27b-v12-*/summary.md
```

如果只想快速走通四组实验（约 10 分钟），可以缩小任务列表，并把会话限制为 5 分钟：

```bash
MODEL=qwen3-vl-8b TAG=check AGENT_TIMEOUT_MULTIPLIER=0.0833 \
    ICT100="ict_000 ict_001" ICT20="ict_002" XDOMAIN="fs_pub_122 flame_000 mpfb_000" bash scripts/run_paper.sh
```

论文中的开源模型在 `scripts/serve_vllm.sh` 里有预设，在 `configs/gateway/` 里有对应 profile。下表的采样参数由网关强制执行，agent 无法覆盖：

| 预设（`MODEL=`） | 权重 | 采样 | 推理 |
| --- | --- | --- | --- |
| `qwen38-27b` | `Qwen/Qwen3.8-27B` | T 1.0、top-p 0.95、top-k 20 | thinking 开，effort xhigh |
| `glm53-flash` | `zai-org/GLM-5.3-Flash` | T 0.2 | effort high |
| `deepseek-v41-flash` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | T 0.2 | effort high |
| `qwen3-vl-8b` | `Qwen/Qwen3-VL-8B-Instruct` | T 0.7、top-p 0.8、top-k 20 | —（不在论文中） |

所有 profile 的单次输出上限都是 32,768 token，每个请求最多转发 6 张图。不设 token 预算，约束是 60 分钟墙钟；每个 trial 的 token 用量照样记录。

**一致性**：生成的任务（instruction、task.json、参考图、真值）与论文使用的逐字节相同，评分器是同一份代码。`build_mean_face.py` 在同一台机器上是确定的；但浮点求和在不同 CPU 上可能差最后一位（这里 ≤ 7×10⁻¹⁶），所以重建出的起点网格可能与论文的相差一个 ulp。评分器以 float32 重放起点，我们核对过的起点分数与论文逐位相同。

## 评分

评分器为每个 trial 写 `verifier/reward.json`（取值都在 [0, 1]）：

| 字段 | 含义 |
| --- | --- |
| `reward` | 等于 `f02`，Harbor 的主 reward |
| `f005`、`f01`、`f02`、`f05` | GT 对角线 0.5% / 1% / 2% / 5% 处的 F-score（严格小于） |
| `hidden_iou` | 10 个未见视角的平均轮廓 IoU |
| `replay_success`、`submitted` | 脚本重放成功 / 答案文件存在 |
| `init_f005`、`init_f02` 等 | 仅 easy 档：起点脚本的同一组分数 |

同目录的 `report.json` 另有 Chamfer 距离、精确率/召回率、法向一致性和逐视角 IoU。**主指标是 F@0.5%**：同一网格重采样时 F@2% 已接近 1，个体差别主要体现在 0.5%。只对下巴平面以上（`z ≥ −1.05`）计分，脖子和肩膀既不加分也不扣分。

`scripts/aggregate.py` 对每个 agent、每条数据取最新一次进入评分的 trial（没有答案记 0）。按数据来源分别报告 F@0.5%、F@2%、未见视角 IoU、身份分及其为正的条数；easy 档另报起点 F@0.5%、平均提升和超过起点的条数。墙钟、请求数和 token 用量来自网关日志。

`scripts/face_metrics.py` 在同一批 trial 上补出论文的面部指标。它给评分器留在 `verifier/replay/` 的重放网格打分；easy 档还给任务的起点网格打分。五个面部区域（眉眼、鼻、嘴、下颌、耳）是按每个真值的标志点在规范坐标系里划出的盒子，预测点归入离它最近的真值点所在的区域。脚本报告各区域和五区合并后“面部”的 F@0.5%、面部相对起点的提升以及面部法向误差。没有网格的试验记 0，与整头分数相同。

```bash
python scripts/face_metrics.py jobs/qwen3vl8b-main-* --data data --out results/qwen3vl8b-main/face
```

直接给其他方法的网格打分（规范坐标系，`.npz` 含 `vertices` 和 `faces`）：

```bash
python -m blenderfacebench score my_ict_000.npz data/private/ict_000
```

## 接入其他模型或智能体

- **其他模型**：用 vLLM 起服务，可以在 `scripts/serve_vllm.sh` 里加一个预设，也可以手动启动，并把 `--api-key` 设为 `.secrets/vllm_api_key` 的内容。复制一份 `configs/gateway/` 下的文件，设置 `served_model`、`aliases`（Codex 只发送最后一个 `/` 之后的部分）、`upstreams`、采样参数以及需要的 `chat_extra` / `responses_extra`。然后用这个文件启动网关，并给运行脚本传 `PROFILE=<profile 名>`。
- **其他智能体**：任何 Harbor agent 都可以，在 `scripts/run_agents.sh` 的 agent 表里加一项即可。已安装类 agent 需要 `extra_allowed_hosts: [<网关主机>]` 和每个 trial 的 key，可参考 `blenderfacebench/agents.py` 中现有 agent 的做法。

## 说明

- **网络**：任务的 agent 阶段是 `no-network`。job 通过 Harbor 的 nftables + gost 出口 sidecar，只为已安装类 agent 放行网关主机（`extra_allowed_hosts`）。白名单按主机而不是端口，所以 vLLM 服务另外要求 key。被拦截的主机 TCP 握手也会成功，验证隔离要发真实请求。
- **预装 agent**：agent CLI 以固定版本打进镜像，trial 的 setup 阶段只检查它们是否存在，不下载任何东西。
- **Codex** 使用单独的 provider（`model_providers.bfb`），在本地压缩长上下文，而不是发送 vLLM 不支持的服务端压缩请求。
- **Hermes** 只为其模型目录里标记为可看图的模型注册 `vision_analyze`。`PrebuiltHermes` 把服务的模型声明为可看图；网关为 Hermes 的图片片段补上 vLLM 要求的 `detail` 字段。
- **Podman**：`podman compose` 会在 stdout 打印一行提示，干扰 Harbor 解析，`configs/containers.conf` 将其关闭。镜像用 `podman build` 构建，宿主代理以 build 参数传入；每个 task 的 Dockerfile 只在预建镜像上 `COPY`。
- **重放**：CPU 上的 Blender 在不同主机之间可能让少数顶点的末位不同或顺序变化。评分器总在自己的容器里重放，因此同一套环境内分数完全可复现。

## 数据与许可

数据集（[`VectorZhao/BlenderFaceBench`](https://huggingface.co/datasets/VectorZhao/BlenderFaceBench)，revision `v1.2`）的使用条款见其数据集卡片，与各来源一致：ICT-FaceKit（MIT）、FaceScape（非商业研究许可，仅限可公开的个体）、FLAME 和 MPFB。生成的 task 目录包含真值，请勿公开或再分发。ICT-FaceKit 只用于重建 easy 档的平均脸。

## 引用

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

## 许可证

代码采用 Apache-2.0（[LICENSE](LICENSE)）。数据集单独发布，条款见其数据集卡片。Harbor、各 agent CLI、Blender 和 ICT-FaceKit 遵循各自的许可证。
