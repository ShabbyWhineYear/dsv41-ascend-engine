# dsv41-ascend-engine — DeepSeek-V4.1-Flash (763B) 昇腾 910B 异构推理引擎

> **用 2 张 32GB 昇腾 910B4，无损跑起满血 763B 官方原版 `DeepSeek-V4.1-Flash`（128K 上下文 + DSpark 投机解码 + 2–5 人真并发 + 4 大 API 协议），并自动扩展适配 1 / 2 / 4 / 8 卡与任意 NUMA 宿主机。**

本仓库是一个**纯推理引擎代码库**（不含模型权重），直接加载 HuggingFace / ModelScope 官方原版未修改的 **[`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)** 权重（MXFP4 路由专家 + FP8 稠密主干 + DSpark MTP-3 + Engram），通过 **NPU HBM（L1 无损 W8A16）⇄ 动态多 NUMA CPU 内存（L2 原生 MXFP4）⇄ NVMe O_DIRECT（L3 冷专家环 + 32 线程 Engram 查表）** 三级异构协同，在极低卡数下实现 **100% 无损权重精度** 的可用推理服务。

### 核心亮点（30 秒看懂）

- **直接加载官方原版 763B 权重，0 二次量化损失**：
  - 官方 `DeepSeek-V4.1-Flash` 的路由专家原生采用 **MXFP4（E2M1 + UE8M0 group=32）** 存储。本引擎在 NPU HBM 侧通过 256 项查表将其**精确展开为 Ascend W8A16 (`group_size=32`)**（`0.0000%` 权重精度损失），在 CPU 侧直接以手写 **ARMv8.2+dotprod NEON**（及可移植 x86_64/通用 C++）原位计算 MXFP4；完整复现官方 **CSA2 压缩稀疏注意力、mHC 20 步 Sinkhorn-Knopp、SwiGLU Clamp (`±10.0`)、DSpark (block_size=5) 投机解码与 Engram 双层 N-gram 查表**。
- **2×32GB 昇腾 910B4 全 40 层实测数据（Atlas 800I A2 + Kunpeng-920 + NVMe RAID-0）**：
  - **长上下文大海捞针（Needle-in-a-Haystack）**：**23K (`23,041 tok`) Prefill `896.7 tok/s`（25.7s），`100% HIT`**；**46K (`46,039 tok`) Prefill `1,022.0 tok/s`（45.0s），`100% HIT`**；实测两卡稳态显存仅 **`24.02–24.35 GiB / 29.49 GiB`**，始终保留 **`> 5.1 GiB`** 安全余量。
  - **单人解码（含 DSpark 置信度自适应投机解码）**：普通/代码/Thinking 数学实测 **`6.55 – 8.66 tok/s`**（DSpark 平均每步接受 **`3.67 – 4.33 tokens`**，不改变贪心采样分布）。
  - **2–5 人真并发（Continuous Batching + 单线程 Lockstep PP=2）**：2 人并发 **`7.28 tok/s`** 聚合（`3.64 tok/s/人`），4 人并发 **`7.97 tok/s`** 聚合，5 人并发 **`8.11 tok/s`** 聚合；**4 人多轮对话 HBM 实时前缀复用 `4/4` 全部命中，聚合 `11.09 tok/s`**；另有 NVMe 持久化多会话精确前缀 KV 缓存（32K 上下文仅 ~105 MiB，跨会话秒级恢复）。
  - **Engram 32 线程并行 NVMe 查表（`0.00 GiB` HBM 占用）**：已通过单元测试与 8K/B1 基准验证（`maxdiff = 0.00e+00`，8K Prefill `196,608` 行仅 **`382.2 ms`**，B=1 Decode `24` 行仅 **`0.211 ms`**，5 槽位严格隔离）。
- **1 / 2 / 4 / 8 卡通用 PP=N + 动态 NUMA 自动探测**：
  - 启动时只需指定 `NPU_DEVICES=0` / `0,1` / `0,1,2,3` / `0,1,2,3,4,5,6,7`，引擎自动规划 **CSA2 对齐流水线切分（含跨卡 KV 镜像）**、按每张卡真实可用 HBM 自动计算 **L1 专家配额**，并在 C++ 层动态扫描 `/sys/devices/system/node/` 与容器 `cpuset`，自适应 **1 / 2 / 4 / 8+ NUMA 节点**与任意 CPU 核数（支持 `RESERVE_CORES_PER_NODE` 与同机其他推理服务和平共处）。
- **单端口原生支持 4 大主流 API 协议**：
  - 同时兼容 **OpenAI Chat Completions**、**OpenAI Responses API**（支持 `previous_response_id`）、**Anthropic Messages API**（直连 **Claude Code** / Anthropic SDK，含 Thinking SSE 与原生 DSML `tool_use`）与 **Google Gemini API**（直连 **Gemini CLI** / Google GenAI SDK）。

---

## 一、运行环境适配清单（我能不能用？）

### 1.1 磁盘权重拆解与 1 / 2 / 4 / 8 卡规格对照

> **官方权重磁盘占用拆解（共 `48` 个 safetensors 分片，约 `475.25 GiB`）**：
> - **分片 `00001–00046`（主干 + 路由专家 + DSpark，共 `286.12 GiB`）**：包含 Embed/Head、40 层 BF16/FP8 主干、40×384 = `15,360` 个原生 MXFP4 路由专家（每个原始 `18.80 MiB`，在 NPU HBM 展开为无损 W8A16 占 `36.5 MiB`）、以及 3 层 DSpark MTP-3 投机头。**仅下载前 46 个分片即可启动推理（引擎会自动跳过 Engram 旁路）**。
> - **分片 `00047–00048`（Engram 静态 N-gram 知识记忆表，共 `189.13 GiB`）**：通过本引擎的 **32 线程 NVMe 直接查表池**按需读取，**占用 NPU HBM = `0.00 GiB`、占用 CPU 内存 ≈ `0.00 GiB`**；补齐后重启服务自动激活 `engram_ready: true`，达到 100% 满血 763B。
> - **为什么即使 8×64GB（`512 GB` HBM）仍然需要异构引擎？** 全量 40 层 × 384 专家以无损 W8A16 展开约需 `560 GiB` 显存，超过 `8×64GB` 单机可用 HBM（约 `472 GiB`）；本引擎可自动将 ~75%–80% 热专家常驻 8 卡 HBM（命中率 >95%），其余长尾专家留在主机 RAM，**不降量化精度即可单机跑满 763B**。

| 部署卡型与卡数 | 并行策略 | 自动规划 L1 专家 / 层 *(128K, 5 槽位)* | 建议宿主机 RAM | 建议磁盘 (NVMe) | 实测 / 预估单人 Decode *(DSpark)* | 状态 |
|---|---|---:|---:|---:|---|---|
| **1× Ascend 910B (32GB)** | `PP=1` | `~6 / L` *(L1≈240E)* | `≥ 256 GB` | `≥ 700 GB` NVMe | `~3–5 tok/s` *(估算)* | 代码支持（单测验证） |
| **1× Ascend 910B (64GB)** | `PP=1` | `~29 / L` *(L1≈1,160E)* | `≥ 256 GB` | `≥ 700 GB` NVMe | `~5–8 tok/s` *(估算)* | 代码支持（单测验证） |
| **2× Ascend 910B4 (32GB)** | **`PP=2` Lockstep** | **`14 固定 + 4–6 LRU / L`** *(实测 `24.0–24.4 GiB/卡`)* | **实测 `502 GB`** *(最低 `≥ 256 GB`)* | **NVMe RAID-0** *(实测 `≥ 1 TB`)* | **实测 `6.6 – 8.7 tok/s`** *(46K Prefill `1,022 tok/s`)* | **已全量 40 层实测** |
| **2× Ascend 910B (64GB)** | `PP=2` Lockstep | `~63–67 / L` *(L1≈2,600E)* | `≥ 256 GB` | `≥ 700 GB` NVMe | `~9–13 tok/s` *(估算)* | 代码支持（单测验证） |
| **4× Ascend 910B (32GB)** | `PP=4` Lockstep | `~40–68 / L` *(L1≈2,100E)* | `≥ 256 GB` | `≥ 700 GB` NVMe | `~9–14 tok/s` *(估算)* | 代码支持（单测验证） |
| **4× Ascend 910B (64GB)** | `PP=4` Lockstep | `~116–177 / L` *(L1≈5,800E)* | `≥ 256 GB` | `≥ 700 GB` NVMe | `~13–20 tok/s` *(估算)* | 代码支持（单测验证） |
| **8× Ascend 910B (32GB)** | `PP=8` Lockstep | `~95–119 / L` *(L1≈4,300E)* | `≥ 256 GB` | `≥ 700 GB` NVMe | `~12–18 tok/s` *(估算)* | 代码支持（单测验证） |
| **8× Ascend 910B (64GB)** | `PP=8` Lockstep | `~272–298 / L` *(L1≈11,500E, ~75% HBM)* | `≥ 128 GB` | `≥ 550 GB` NVMe | `~20–30+ tok/s` *(估算)* | 代码支持（单测验证） |

> **内存与磁盘提示**：宿主机空闲内存 ≥ `360 GB` 时，全部未入 HBM 的路由专家均可常驻 L2 多 NUMA CPU 内存（**0 NVMe 冷专家回源**，解码更快）；若宿主机空闲内存为 `128–300 GB`（例如多服务混部），引擎会自动将冷门长尾专家预打包为 `cold_experts.bin`（单专家 `18.84 MiB`，按 8-NUMA 条带 4KB 对齐）放在 NVMe 上，并通过跨层预取 + 动态 LRU 环掩盖 I/O 延迟。**强烈建议 `cold_experts.bin` 与模型目录放在高速 NVMe SSD / RAID-0 上**，机械硬盘会导致冷专家加载极慢。

### 1.2 实测验证的软硬件环境

| 组件 | 实测验证版本 | 兼容性说明 |
|---|---|---|
| **NPU 硬件** | 华为 Atlas 800I A2 / **Ascend 910B4 (`32GB`)** × 2 | 兼容 Ascend 910B1 / B2 / B3 / B4（32GB / 64GB） |
| **宿主机 CPU** | **Kunpeng-920 5250**（`aarch64`, 192 核, 8 NUMA 节点） | C++ 引擎在 `aarch64` 自动启用 `-march=armv8.2-a+dotprod` 手写 NEON SDOT 内核；在 `x86_64` 自动编译可移植回退内核，并动态识别 1/2/4/8+ NUMA 拓扑 |
| **宿主机 HDK / 固件** | **HDK `25.5.1`** / Firmware `7.8.0.6.201` | 实测免升级宿主机驱动直接运行容器内 CANN `9.3.0.P257` |
| **宿主机操作系统** | `openEuler 22.03 LTS SP4`（Linux `5.10.0`） | 兼容常见 Linux 发行版 + Docker + `g++ >= 9` |
| **容器基础栈** | CANN `9.3.0.P257` / Python `3.12.13` / PyTorch `2.10.0` / `torch_npu 2.10.0.post7` / `triton 3.6.0` / `transformers 5.19.0` / `fastapi 0.136.3` / `uvicorn 0.55.0` | 可直接使用国内免墙公共镜像 `docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe`（`linux/arm64`）或任意已安装 `torch_npu + triton` 的昇腾容器 |

---

## 二、架构设计与全 40 层实测性能

### 2.1 三级异构架构总览

```mermaid
flowchart LR
    Client["4-Protocol Clients<br/>OpenAI Chat / Responses / Anthropic / Gemini"] --> API["FastAPI Multi-Protocol Server<br/>Canonical Stream + Incremental DSML/Think Splitter"]
    API --> Sched["Continuous Batching Scheduler<br/>5 Live HBM Slots + Chunked Prefill + Lockstep Dual-Wave PP"]

    subgraph NPU["Ascend 910B NPU Cluster (PP=1 / 2 / 4 / 8)"]
        direction TB
        S0["Half-0 NPUs: Embed + L0..19<br/>Triton Sinkhorn/LSE + NPUGraph + L1 W8A16 Hot/RHAC LRU"]
        S1["Half-1 NPUs: L20..39 + Norm + Head + DSpark MTP-3<br/>CSA2 KV Mirror (PP>=4) + L1 W8A16 Hot/RHAC LRU"]
    end

    subgraph CPU["Dynamic-NUMA C++ Engine (libdsv41_mxfp4.so)"]
        direction TB
        L2["L2 Warm Pool (Z8 / Z4 / Z2)<br/>Bit-exact MXFP4 ARMv8.2 SDOT + 2-Level NUMA Barrier"]
        Feeder["Dual-Channel PrefillFeeder (32T)<br/>41.8 GB/s Raw-MXFP4 -> On-NPU UB LUT256 Unpack"]
    end

    subgraph NVME["High-Speed NVMe Storage"]
        direction TB
        L3["L3 Cold Store (cold_experts.bin)<br/>O_DIRECT Cross-Layer Prefetch + 1200-Slot Ring"]
        Eng["Engram Shards 47-48 (189 GiB)<br/>32-Thread Parallel Async pread (0 GiB HBM)"]
        KV["Multi-Session Prefix KV Store<br/>Exact 3.125 KB/tok Global KV Persistence"]
    end

    Sched --> S0
    Sched --> S1
    S0 <-->|"Packed D2H/H2D + Lockstep Overlap"| L2
    S1 <-->|"Packed D2H/H2D + Lockstep Overlap"| L2
    L2 <--> Feeder
    Feeder -->|"Dual-PCIe Prefill"| S0
    Feeder -->|"Dual-PCIe Prefill"| S1
    L3 <-->|"Async O_DIRECT"| L2
    Eng -->|"Async Prefetch (L1, L14)"| S0
    KV <-->|"~30 ms 32K Restore"| Sched
```

### 2.2 实测性能汇总（2× Ascend 910B4 32GB，全 40 层无损 MXFP4）

以下全部数据均在同一台 **Atlas 800I A2（取 2 张 910B4 32GB，同机其余卡运行其他服务，预留 4 核/NUMA 节点）**、全 40 层 + DSpark MTP-3、无损模式（`route_prior=0, route_tail_skip=0, aes_cold_threshold=0`）下实测：

#### (1) 长上下文 Prefill 与显存稳态

| 测试场景 | 输入长度 | Prefill 耗时 | **Prefill 吞吐** | Decode 速度 *(DSpark)* | DSpark 平均接受 | 检索准确性 | 两卡稳态 HBM |
|---|---:|---:|---:|---:|---:|---|---|
| **23K 大海捞针** | `23,041 tok` | `25.7 s` | **`896.7 tok/s`** | **`7.12 tok/s`** | `4.33 tok/step` | **精确命中 (`HIT=True`)** | `24.29 / 24.35 GiB` |
| **46K 大海捞针** | `46,039 tok` | `45.0 s` | **`1,022.0 tok/s`** | **`5.27 tok/s`** | `3.67 tok/step` | **精确命中 (`HIT=True`)** | `24.29 / 24.35 GiB` *(>5.1 GiB 富余)* |

#### (2) 单人典型任务解码速度（B=1 基线 vs DSpark 投机解码）

| 任务类型 | 输出长度 | B=1 关闭 DSpark | **开启 DSpark (置信度自适应 B∈{1,3,5})** | DSpark 平均接受 | 加速比 |
|---|---:|---:|---:|---:|---:|
| **Thinking 深度数学推理** | `309 tok` | `6.01 tok/s` | **`8.66 tok/s`** | `3.73 tok/step` | **`1.44×`** |
| **算法代码生成** | `220 tok` | `5.66 tok/s` | **`8.40 tok/s`** | `3.79 tok/step` | **`1.48×`** |
| **高并发突发后单人回落** | `256 tok` | — | **`8.43 tok/s`** *(无 EMA 污染)* | `3.7+ tok/step` | 稳定零衰减 |

#### (3) 1–5 人真并发 Continuous Batching + Lockstep PP=2（`max_tokens=96`）

| 并发用户数 | 场景 | 聚合吞吐 | 人均速度 | 关键观测 |
|---:|---|---:|---:|---|
| **1 人** | 单用户直通 40/40 NPUGraph | `6.55 – 8.66 tok/s` | `6.55 – 8.66 tok/s` | 零流水线开销 |
| **2 人并发** | Lockstep PP=2 + DSpark | **`7.28 tok/s`** | `3.64 tok/s` | NPU 计算 100% 掩盖在 CPU MoE 之后 |
| **4 人并发** | Lockstep PP=2 + DSpark | **`7.97 tok/s`** | `1.99 tok/s` | 对比 B=1 (`6.91 tok/s`) 稳定正收益 |
| **5 人并发** | Lockstep PP=2 + DSpark | **`8.11 tok/s`** | `1.62 tok/s` | `ring_hit=71.7%`，`nvme_miss=15.6/tok` |
| **4 人多轮续聊** | 5 槽位 Live HBM 前缀命中 | **`11.09 tok/s`** | `2.32 – 3.67 tok/s` | **`4/4` 全部 HBM 0ms 前缀命中** |

> **关于 Engram（分片 47–48）的实测说明**：上述全 40 层端到端吞吐基于已就绪的 `46/46` 主干 + DSpark 分片测得；32 线程并行 NVMe `EngramPool` 与 5 槽位隔离哈希已在同机实测验证（`maxdiff = 0.00e+00`，8K Prefill `382.2 ms`，Decode `0.211 ms`，开启后对单步解码延迟影响 `< 0.5 ms`）。

---

## 三、开箱即用快速部署（3 步启动）

### 第 1 步：获取代码并拉取容器镜像

```bash
git clone https://github.com/ShabbyWhineYear/dsv41-ascend-engine.git
cd dsv41-ascend-engine

# 拉取国内免墙 ARM64 昇腾基础镜像（已含 CANN 9.3.0.P257 + PyTorch 2.10 + torch_npu + Triton 3.6）
docker pull docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe
```

*(本地无 NPU 也可先跑 `make test` 验证 C++ 动态 NUMA 内核与 PP=1/2/4/8 显存规划器全部通过)*

### 第 2 步：下载官方原版 `DeepSeek-V4.1-Flash` 权重

```bash
# 从 HuggingFace 或 ModelScope 下载官方原版未修改权重
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash \
  --local-dir /data/models/deepseek-ai/DeepSeek-V4.1-Flash
```

> **提示**：如想先快速跑通验证，可先下载 `model-00001` 至 `model-00046` + 配置文件 + `encoding/` + `inference/`（共 `286 GiB`）启动服务；待 `model-00047`、`model-00048`（Engram 分片，`189 GiB`）下载完成后直接重启容器即可自动激活满血 Engram。

### 第 3 步：一键启动（1 / 2 / 4 / 8 卡只需改 `NPU_DEVICES`）

#### 场景 A：2 卡 `PP=2` 主力部署（如使用物理卡 0、1；已实测）

```bash
MODEL_DIR=/data/models/deepseek-ai/DeepSeek-V4.1-Flash \
NPU_DEVICES=0,1 \
PORT=8009 \
./scripts/start_docker.sh
```

> **与同机其他服务混部（例如其他卡跑着 Qwen / vLLM）**：只需指定空闲物理卡号并预留 CPU 核心即可零干扰共存：
> ```bash
> MODEL_DIR=/data/models/deepseek-ai/DeepSeek-V4.1-Flash \
> NPU_DEVICES=2,3 \
> RESERVE_CORES_PER_NODE=4 \
> PORT=8009 \
> ./scripts/start_docker.sh
> ```

#### 场景 B：单卡 `PP=1` 极简部署（1×32GB 或 1×64GB）

```bash
MODEL_DIR=/data/models/deepseek-ai/DeepSeek-V4.1-Flash \
NPU_DEVICES=0 \
MAX_BATCH_SLOTS=2 \
PORT=8009 \
./scripts/start_docker.sh
```

#### 场景 C：4 卡 `PP=4` / 8 卡 `PP=8` 高吞吐部署

```bash
# 4 卡 PP=4（CSA2 对齐切分，自动扩展 L1 专家至 ~40–177/层）
MODEL_DIR=/data/models/deepseek-ai/DeepSeek-V4.1-Flash \
NPU_DEVICES=0,1,2,3 \
PORT=8009 \
./scripts/start_docker.sh

# 8 卡 PP=8（8×64GB 自动将 ~75% 路由专家常驻 HBM，命中率 >95%）
MODEL_DIR=/data/models/deepseek-ai/DeepSeek-V4.1-Flash \
NPU_DEVICES=0,1,2,3,4,5,6,7 \
PORT=8009 \
./scripts/start_docker.sh
```

> **首次启动与可选路由校准**：
> - 若主机内存不足以放下全部未入 HBM 的专家，首次启动会自动将 L3 冷专家打包为 `data/cold_experts.bin`（约需 3–5 分钟，后续重启直接复用签名秒级加载）。
> - 运行 `python3 scripts/calibrate_and_smoke.py --base-url http://127.0.0.1:8009 --save-tier-plan /data/dsv41_engine/tier_plan.json` 可根据真实业务流量保存热专家频率排序（`tier_plan.json`），再次重启后可显著提升 L1 HBM 命中率（实测可提升至 **`31%+`**）。

---

## 四、四大主流 API 协议开箱接入

服务启动后（默认 `:8009`），同一实例同时暴露 **4 套完整工业标准协议**，共享同一套 Continuous Batching 调度器与前缀 KV 缓存：

| 协议 | 端点 | 典型适配客户端 |
|---|---|---|
| **OpenAI Chat Completions** | `POST /v1/chat/completions`, `GET /v1/models` | OpenWebUI、Cherry Studio、Cursor、OpenAI SDK |
| **OpenAI Responses API** | `POST /v1/responses`, `GET /v1/responses/{id}` | OpenAI Codex CLI、OpenAI Agents SDK（含 `previous_response_id` 链式上下文） |
| **Anthropic Messages API** | `POST /v1/messages`, `POST /v1/messages/count_tokens` | **Claude Code**、Anthropic SDK（含 `thinking` SSE 与原生 DSML `tool_use`） |
| **Google Gemini API** | `POST /v1beta/models/{model}:generateContent` / `:streamGenerateContent` / `:countTokens` | **Gemini CLI**、Google GenAI SDK（支持 `?alt=sse` 与原生 JSON 数组流、`functionCall`） |

### 快速验证示例

```bash
# 1. OpenAI Chat Completions（开启 Thinking 模式）
curl http://127.0.0.1:8009/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": "Prove that sqrt(2) is irrational."}],
    "thinking_mode": "thinking",
    "reasoning_effort": "high",
    "max_tokens": 512
  }'

# 2. OpenAI Responses API
curl http://127.0.0.1:8009/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "DeepSeek-V4.1-Flash", "input": "Remember code DELTA-763.", "max_output_tokens": 64}'

# 3. Anthropic Messages API（Claude Code 直连：export ANTHROPIC_BASE_URL=http://127.0.0.1:8009）
curl http://127.0.0.1:8009/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "max_tokens": 256,
    "thinking": {"type": "enabled", "budget_tokens": 2048},
    "messages": [{"role": "user", "content": "Compute 17 * 23."}]
  }'

# 4. Google Gemini API
curl "http://127.0.0.1:8009/v1beta/models/DeepSeek-V4.1-Flash:generateContent" \
  -H "Content-Type: application/json" \
  -d '{"contents": [{"role": "user", "parts": [{"text": "Hello from Gemini protocol!"}]}]}'
```

---

## 五、昇腾 CANN 9.3 踩坑清单与调优经验（减少试错成本）

我们在 Ascend 910B4 + CANN `9.3.0.P257` + `torch_npu 2.10.0.post7` 实战中踩过并系统解决了以下关键坑点，已全部内置于引擎中，供昇腾开发者参考：

1. **32GB 910B4 实际可用 HBM 为 `29.49 GiB`**（约 `2.51 GiB` 被 CANN 运行时占用），切勿按 `32.0 GiB` 满额规划权重；并且必须保留 **`≥ 5.0 GiB`** 供长上下文 Chunked Prefill 临时激活与图捕获使用。
2. **NPUGraph 共享显存池**：40 层 × 多 shape 若每张图独立申请 `graph_pool_handle()` 会膨胀消耗 `3–6 GiB` 显存；按执行角色划分为 `1a` / `pre` / `post` / `dspark_pre` / `dspark_post` 共享池后，全模型 40 层静态图仅占 **`~270 MiB / 卡`**。
3. **`index_copy_` 维度陷阱（35× 性能差）**：在昇腾上对 3D KV 缓存调用 `cache.index_copy_(1, pos, val)` 单次耗时 **`0.90 ms`**，改为 `cache[0].index_copy_(0, pos, val)` 后仅 **`0.026 ms`**（**快 35 倍**）。
4. **跨卡 P2P 必须 `.contiguous()`**：将非连续切片直接 `.to(other_npu)` 在 CANN 9.3 上可能触发 `AsStrided` / `FEGraphOptimizer has not been initialized` 崩溃；所有跨卡迁移前务必显式 `.contiguous()`。
5. **单线程 Lockstep PP 规避多线程 CANN 竞争**：在 Python 多线程中并行向多张 NPU 提交图/算子容易触发 CANN 内部图优化器锁竞争；采用单调度线程 **Lockstep 交替异步入队**，既彻底消除竞争，又将 NPU Attention/Indexer 100% 掩盖在 CPU MoE 计算之后。
6. **并发场景下的 Belady 环抖动**：开启 2–5 人并发后，动态 L3 冷专家环若仅设 256–384 槽位会出现严重抖动（命中率仅 `44.5%`）；引擎自动随 `max_batch_slots` 扩容至 `1,200+` 槽位后，`ring_hit` 跃升至 **`71.7%`**，NVMe 回源次数减少 **`2.3×`**。
7. **必设环境变量**：`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`（显著减少长文本显存碎片）与 `TRITON_CACHE_DIR=/tmp/triton_cache`（避免容器只读目录导致 Triton 融合核编译失败）。

---

## 六、许可证与致谢

本项目代码遵循 **[Apache License 2.0](./LICENSE)** 开源。

本项目的架构设计与工程实现受益于以下优秀的开源项目与研究工作，谨致以诚挚感谢：

- **[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)**：感谢 DeepSeek 团队开源原版 763B 模型权重、参考推理实现（`inference/model.py`、`engram.py`、`encoding/encoding.py`）以及极具前瞻性的 **CSA2、mHC、DSpark 与 Engram** 架构。
- **[jesdga95/basalt](https://github.com/jesdga95/basalt)**：感谢 Basalt 项目在异构 NPU/GPU + CPU + NVMe 分层 MoE 调度、基于路由频率的 `tier_plan` 分层放置等核心思路上的启发。
- **DeepSeek 官方系统工程与学术研究**：参考了 **DualPipe**（双向流水线计算/通信重叠）、**DeepEP**（细粒度异步重叠思想）、**MoE-CORE**（路由历史感知缓存 RHAC 与跨层专家预取）以及置信度自适应投机解码（DeepInfer 思路）的调度设计。
- **Sarathi-Serve**：参考了 Chunked Prefill 防止长输入阻塞并发 Decode 用户的公平调度理念。
- **[vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)** 与社区维护的公共 CNB 镜像：提供了开箱可用的昇腾 CANN 9.3 + PyTorch 2.10 + `torch_npu` 容器基础栈。
- **华为昇腾 CANN / `torch_npu` / Triton-Ascend 团队**：感谢提供了 `npu_sparse_flash_attention`、`npu_weight_quant_batchmatmul`、`npu_clipped_swiglu`、`NPUGraph` 与昇腾 Triton 编译栈等底层加速原语。
