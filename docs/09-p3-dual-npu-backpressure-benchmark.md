# 09 - RK3576 双核 NPU 并发、RKNN 2.5.0 NEON 零拷贝与背压压测报告（P3 Step 4–5）

本文档归档 EdgeFlow P3 阶段 Step 4–5 在 KickPi RK3576 开发板上的 **19 份标准化调度器压测 JSON 基线**（合计约 **80,000 帧** 1080p NV12 → YOLOv8n 并发推理），覆盖：

1. **B4 vs B5 双核调度对照与 `1 / 2 / 4 / 8` 路并发扩展性**（`5,000` 帧/组）及 `dup_context` vs `dual_init` 内存对比；
2. **RKNN `2.5.0` 原生输出零拷贝 + ARM NEON `NC1HWC2 → NCHW` 消融对照**与 **`1 / 2 / 4 / 6 / 8` Worker 扩展拐点**（`5,000` 帧/组）；
3. **4 种背压策略（`block` / `reject` / `drop_oldest` / `drop_newest`）在三段式 Burst 洪峰下的排队延迟、P99、Goodput（SLA 有效产出）、突发恢复时间、优先级隔离与账目守恒审计**。

---

## 1. 测试环境状态与测量口径（实测快照）

> **重要口径声明**：本次全部 19 份 JSON 基线均由调度器压测引擎（现已统一收敛至 `edgeflow bench -c <config.yaml>`，`bench.target: scheduler`）自动采集 `environment` 快照并写入文件。与 P1/P2 归档（`librknnrt 2.0.0b0` + 默认调频）不同，本次压测运行在 **工程内置 `librknnrt 2.5.0`（RUNPATH 隔离，未触碰系统 `/usr/lib/librknnrt.so` `2.0.0b0`）+ 全锁频 `performance` 策略** 下，用于消除 DVFS 调频波动并准确评估运行时与调度架构的真实能力。

| 维度 | 实测环境状态（2026-12-18） |
|---|---|
| 开发板 / 架构 | KickPi RK3576 (`aarch64`, 4×Cortex-A72 + 4×Cortex-A53, 双核 RKNPU, 双核 RGA2_PRO) |
| 操作系统 / 内核 | `Ubuntu 24.04.3 LTS` / Linux `6.1.75` (`hostname: kickpi`) |
| 物理内存 | 总内存 `3,897.85 MiB`（压测前可用约 `2,337 MiB`） |
| **NPU 频率与策略** | **`950 MHz` (`performance`)** — 全程 `950 -> 950 -> 950 MHz` 零掉频 |
| **CPU 小核 (`policy0`)** | **`2,016 MHz` (`performance`)** |
| **CPU 大核 (`policy4`)** | **`2,208 MHz` (`performance`)** |
| **DDR (`dmc`)** | **`2,736 MHz` (`performance`)** |
| **RKNN Runtime（隔离）** | **`2.5.0 (74ea630ce8@2026-09-30T09:41:17)`**，`third_party/rknn/lib/aarch64/librknnrt.so`（`rknn_runtime_source = "bundled"`） |
| **RKNPU 内核驱动** | **`0.9.7`**（`/dev/dri/renderD129` 普通用户 RW，全程 `dmesg` 零新增错误） |
| **RGA 硬件与运行库** | `/usr/lib/aarch64-linux-gnu/librga.so.2.1.0` (`rga_api 1.10.1_[0]`, 内核 `rga v1.3.4`) |
| 构建与代码版本 | `g++ 13.3.0`, CMake `Release` (`-O3`, Ninja), `WITH_RKNN=ON`, `WITH_RGA=ON`, 基于 `825783c` + Step 4 `bench scheduler` |
| 测试模型与输入 | `models/yolov8n.rknn`（SHA-256 `d11a916b23b962c270d0b0fe7d9acd74e9e955dd9c01909e40adf5561f0d9840`），合成 `1920×1080 NV12` DMA-BUF → RGA `640×640 RGB888 Letterbox` DMA-BUF → 原生 `INT8` 9 分支输出 |
| 冷却与泄漏口径 | 每组预热 `40` 帧、组间 `sleep 3`；所有组强制校验 `conservation_ok == true`、`scheduler_metrics_match == true`、`live_frames_after == 0`、`open_fds_delta == 0` |

> **关于 `vm_rss_delta_kib`（`184 ~ 952 KiB`）的说明**：`RunSchedulerBenchmark` 在预热后按 `reserve()` 预分配 `5,000` 帧的延迟采样数组（仅保留虚拟地址，按需写入触发物理页映射），加上 `SchedulerState` 的 `metrics_window = 5,000` 环形样本区，物理页首次触碰约占 `360 ~ 730 KiB`，属一次性延迟采样容器缺页而非运行时内存泄漏；所有 19 组测试均满足 **`open_fds_delta == 0`**、**`live_frames_after == 0`** 且各 Worker `dma_bindings == 1`、`rga_fallbacks == 0`。

---

## 2. 实验一：B4 vs B5 双核调度对照与 `1 / 2 / 4 / 8` 路并发（5,000 帧/组）

固定链路：`1080p NV12 DMA → RGA 640×640 Letterbox DMA → RKNN 2.5.0 (bound + ARM NEON)`，`backpressure = block`，每组 `warmup = 40`、`requests = 5,000`。

| 归档 JSON | 策略 / 配置 | 并发路数 (`S×inflight`) | 总吞吐 (FPS) | 相对 B4 | `queue_wait` P50 / P99 (ms) | `preprocess` Mean (ms) | `infer` Mean / P99 (ms) | **端到端 P50 / P99 (ms)** | 进程 CPU 占比 | 加载 RSS 增量 / 峰值 HWM | NPU 温度前→后 (°C) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| [`b4_yolov8n_s1_core01_5k.json`](../benchmarks/b4_yolov8n_s1_core01_5k.json) | **B4**：`1W`, `CORE_0_1` | `1 × 4` | `63.34` | `1.01×` | `48.14 / 51.61` | `2.56` | `13.19 / 14.64` | `64.12 / 68.39` | `14.57%` | `13.0 / 27.8 MiB` | `45.3 → 52.7` |
| [`b4_yolov8n_s4_core01_5k.json`](../benchmarks/b4_yolov8n_s4_core01_5k.json) | **B4 基线**：`1W`, `CORE_0_1` | `4 × 4` | **`62.42`** | `1.00×` | `242.65 / 253.66` | `2.57` | `13.42 / 14.67` | `258.76 / 270.43` | `14.75%` | `13.0 / 27.8 MiB` | `48.1 → 53.6` |
| [`b5_yolov8n_1w_core0_bound_5k.json`](../benchmarks/b5_yolov8n_1w_core0_bound_5k.json) | 对照：`1W`, 单核 `CORE_0` | `4 × 4` | `69.59` | `1.11×` | `211.31 / 225.80` | `2.75` | `11.58 / 12.16` | `225.38 / 240.68` | `13.35%` | `13.0 / 27.8 MiB` | `50.8 → 55.5` |
| [`b5_yolov8n_s1_dual_dup_5k.json`](../benchmarks/b5_yolov8n_s1_dual_dup_5k.json) | **B5**：`2W dup` (`0,1`) | `1 × 8` | `134.68` | `2.16×` | `44.09 / 48.15` | `2.70` | `12.11 / 13.01` | **`58.82 / 64.16`** | `25.36%` | `14.9 / 36.8 MiB` | `49.0 → 59.2` |
| [`b5_yolov8n_s2_dual_dup_5k.json`](../benchmarks/b5_yolov8n_s2_dual_dup_5k.json) | **B5**：`2W dup` (`0,1`) | `2 × 4` | `134.57` | `2.16×` | `44.06 / 47.78` | `2.73` | `12.10 / 12.99` | **`58.76 / 63.66`** | `26.15%` | `14.8 / 36.8 MiB` | `51.8 → 60.1` |
| [`b5_yolov8n_s4_dual_dup_5k.json`](../benchmarks/b5_yolov8n_s4_dual_dup_5k.json) | **B5 基线**：`2W dup` (`0,1`) | `4 × 4` | **`134.99`** | **`2.16×`** | **`103.02 / 109.84`** | `2.69` | **`12.09 / 12.90`** | **`117.71 / 125.42`** | `24.99%` | **`14.8 / 36.8 MiB`** | `51.8 → 60.1` |
| [`b5_yolov8n_s8_dual_dup_5k.json`](../benchmarks/b5_yolov8n_s8_dual_dup_5k.json) | **B5**：`2W dup` (`0,1`) | `8 × 2` | `134.09` | `2.15×` | `103.10 / 109.94` | `2.74` | `12.13 / 12.92` | `117.83 / 125.56` | `26.70%` | `14.8 / 36.9 MiB` | `52.7 → 60.1` |
| [`b5_yolov8n_s4_dual_init_5k.json`](../benchmarks/b5_yolov8n_s4_dual_init_5k.json) | B5 对照：`2W dual_init` | `4 × 4` | `133.41` | `2.14×` | `103.75 / 110.68` | `2.72` | `12.23 / 13.02` | `118.56 / 126.35` | `27.44%` | `22.5 / 40.2 MiB` | `53.6 → 61.0` |

### 核心结论
1. **B5 全面碾压 B4**：4 路并发下，B5（`2W dup` 各绑单核）达到 **`134.99 FPS`**，是 B4（`1W CORE_0_1` `62.42 FPS`）的 **`2.16×`**，同时端到端 P99 从 `270.43 ms` 压低至 **`125.42 ms`（`-53.6%`）**。
2. **单上下文 `CORE_0_1` 反而慢于单核 `CORE_0`**：对 YOLOv8n，单核 `CORE_0` 纯推理仅 `11.58 ms`（`69.59 FPS`），而 `CORE_0_1` 因跨核图切分与同步开销拉长至 `13.42 ms`（`62.42 FPS`）。因此 RK3576 上部署检测模型应**始终采用多上下文单核绑定**而非 `CORE_0_1`。
3. **1 → 8 路并发扩展几乎零衰减**：B5 在 `1 / 2 / 4 / 8` 路并发下吞吐稳态维持在 **`134.09 ~ 134.99 FPS`**（波动 `< 0.7%`），证明 `BoundedQueue` 与调度器锁竞争极低。
4. **`dup_context` 实测省内存且更快**：相比 `dual_init`（加载 RSS 增量 `23,080 KiB`、峰值 HWM `41,192 KiB`），`dup_context`（`15,176 KiB` / `37,716 KiB`）**节省加载内存 `7,904 KiB`（`7.72 MiB`, `-34.2%`）**、峰值内存省 `3.39 MiB`，初始化更快（`108.8` vs `116.7 ms`），吞吐还略高 `1.2%`。

---

## 3. 实验二：RKNN `2.5.0` 输出零拷贝 + ARM NEON 消融与 Worker 扩展拐点（5,000 帧/组）

固定条件：YOLOv8n `1080p NV12 DMA → RGA 640×640 DMA`，`dup_context`，`4 streams`，`5,000` 帧/组，Workers 按 `0,1,0,1,...` 交替绑核。

| 归档 JSON | Workers | 输出路径 | **总吞吐 (FPS)** | 相对 `1W` | `RGA` Mean (ms) | `run` Mean (ms) | `fetch` Mean (ms) | 端到端 P50 / P99 (ms) | 加载 RSS / 峰值 HWM | 进程 CPU 占比 | 终态 NPU 温度 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| [`b5_yolov8n_1w_core0_bound_5k.json`](../benchmarks/b5_yolov8n_1w_core0_bound_5k.json) | `1W` | `bound + NEON` | `69.59` | `1.00×` | `2.75` | `10.70` | `0.86` | `225.38 / 240.68` | `13.0 / 27.8 MiB` | `13.35%` | `55.5 °C` |
| [`b5_yolov8n_2w_original_5k.json`](../benchmarks/b5_yolov8n_2w_original_5k.json) | `2W` | `original` (`outputs_get`) | `128.68` | `1.85×` | `2.67` | `11.70` | `1.10` | `124.27 / 133.03` | `14.8 / 33.8 MiB` | `30.46%` | `60.1 °C` |
| [`b5_yolov8n_s4_dual_dup_5k.json`](../benchmarks/b5_yolov8n_s4_dual_dup_5k.json) | `2W` | **`bound + NEON`** | **`134.99` (`+4.9%`)** | `1.94×` | `2.69` | **`11.16`** | **`0.90`** | `117.71 / 125.42` | `14.8 / 36.8 MiB` | **`24.99%` (`-5.5 pp`)** | `60.1 °C` |
| [`b5_yolov8n_4w_original_5k.json`](../benchmarks/b5_yolov8n_4w_original_5k.json) | `4W` | `original` (`outputs_get`) | `151.07` | `2.17×` | `2.88` | `21.70` | `1.80` | `105.16 / 110.63` | `27.1 / 48.4 MiB` | `48.35%` | `61.9 °C` |
| [`b5_yolov8n_4w_bound_5k.json`](../benchmarks/b5_yolov8n_4w_bound_5k.json) | **`4W`** | **`bound + NEON`** | **`178.25` (`+18.0%`)** | **`2.56×`** | `3.00` | **`17.77`** | **`1.57`** | **`89.57 / 91.80`** | **`27.1 / 54.0 MiB`** | `50.80%` | `64.7 °C` |
| [`b5_yolov8n_6w_bound_5k.json`](../benchmarks/b5_yolov8n_6w_bound_5k.json) | `6W` | `bound + NEON` | `172.53` | `2.48×` | `3.65` | `28.46` | `2.48` | `138.72 / 146.65` | `39.3 / 71.5 MiB` | `80.73%` | `72.1 °C` |
| [`b5_yolov8n_8w_bound_5k.json`](../benchmarks/b5_yolov8n_8w_bound_5k.json) | `8W` | `bound + NEON` | `177.98` | `2.56×` | `3.04` | `40.01` | `1.77` | `179.34 / 185.75` | `51.6 / 88.7 MiB` | `55.54%` | `67.5 °C` |

### 核心结论
1. **为什么 `4W` 能比 `2W` 再涨 `+32.0%`（`134.99 → 178.25 FPS`）？**
   - 在 `2W`（每 NPU 核 1 Worker）下，每个 Worker 串行执行 `RGA (2.69 ms) → NPU run (11.16 ms) → NEON unpack (0.90 ms)`，NPU 硬件在 RGA 与 NEON 期间空等了约 `25%` 的时间；
   - 升至 **`4W`（每 NPU 核 2 Worker，双缓冲重叠）** 后，同核上的两个 Worker 形成天然流水线：一个在跑 NPU，另一个同时在跑 RGA / ARM NEON 解包，把 NPU 硬件占空比几乎拉满，把整机吞吐推到 **`178.25 FPS`**，同时把端到端 P99 压到全场最低的 **`91.80 ms`**。
2. **`bound + ARM NEON` 在高并发下收益放大**：
   - `2W` 下相对 `original` 提速 **`+4.9%`** 且进程 CPU 占用下降 `5.47 pp`；
   - `4W` 下驱动内部缓冲竞争被消除，`run + fetch` 耗时显著收缩，吞吐暴涨 **`+18.0%`**（`151.07 → 178.25 FPS`），P99 降 **`-17.0%`**（`110.63 → 91.80 ms`），仅多占 `5.6 MiB` 峰值内存。
3. **最佳生产推荐点为 `4W`（`0,1,0,1` + `dup` + `bound + NEON`）**：继续加到 `6W / 8W` 后 NPU 硬件已彻底饱和（吞吐停在 `172 ~ 178 FPS`），反而使单帧排队和核内争抢翻倍（P99 恶化至 `146.7 / 185.8 ms`）、峰值内存膨胀至 `71.5 / 88.7 MiB`、NPU 温度升至 `72.1 °C`。

---

## 4. 实验三：Burst 三段式背压、Goodput、突发恢复与优先级隔离

固定配置：B5 `2W dup + bound`（稳态能力 `~135 FPS`），`4 streams`，`queue_capacity = 16`。
三段式开环波形：**稳态 `80 FPS × 5 s`（400 帧，~59% 负载）→ 洪峰 `320 FPS × 12 s`（3,840 帧，~237% 过载）→ 恢复 `80 FPS × 8 s`（640 帧）**，规划总量 **`4,880` 帧 / 25 秒**，SLA 截止时间 `deadline = 120 ms`。

| 归档 JSON | 背压策略 & SLA | 实际提交 / 完成 / 跳过 | 丢弃 / 拒绝 / 超时 | 排队 P50 / P99 (ms) | **端到端 P50 / P99 (ms)** | 总 FPS | **Goodput (FPS / 有效率)** | **突发恢复耗时 (ms)** | 峰值队列 / 峰值活跃帧 | `VmHWM` / `FDΔ` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`bp_burst_block_nodl.json`](../benchmarks/bp_burst_block_nodl.json) | `block`（无 deadline） | `2,622 / 2,622 / 2,258` | `0 / 0 / 0` | `118.24 / 127.93` | `146.48 / 296.00` | `104.87` | — | **`437.30`** | `16 / 22` | `36.6 MiB / 0` |
| [`bp_burst_block_dl120.json`](../benchmarks/bp_burst_block_dl120.json) | `block` (`120 ms`) | `3,248 / 2,619 / 1,632` | `0 / 28 / 601` | `87.95 / 110.40` | `111.17 / 133.20` | `104.75` | `71.52` (`68.27%`) | `258.38` | `16 / 22` | `36.6 MiB / 0` |
| [`bp_burst_reject_dl120.json`](../benchmarks/bp_burst_reject_dl120.json) | `reject` (`120 ms`) | `4,880 / 2,642 / 0` | `0 / 2,168 / 70` | `109.22 / 119.34` | `124.55 / 134.95` | `105.67` | `42.80` (`40.50%`) | `257.98` | `16 / 17` | `36.6 MiB / 0` |
| [`bp_burst_drop_newest_dl120.json`](../benchmarks/bp_burst_drop_newest_dl120.json) | `drop_newest` (`120 ms`) | `4,880 / 2,658 / 0` | `0 / 2,167 / 55` | `109.14 / 119.14` | `124.50 / 134.60` | `106.31` | `43.64` (`41.05%`) | `270.04` | `16 / 17` | `36.9 MiB / 0` |
| [`bp_burst_drop_oldest_dl120.json`](../benchmarks/bp_burst_drop_oldest_dl120.json) | **`drop_oldest` (`120 ms`)** | `4,880 / 2,624 / 0` | `2,256 / 0 / 0` | **`46.92 / 50.10`** | **`61.94 / 67.03`** | `104.95` | **`104.83` (`99.89%`)** | `270.89` | `16 / 17` | `36.9 MiB / 0` |
| [`bp_burst_priority_mix_dl120.json`](../benchmarks/bp_burst_priority_mix_dl120.json) | `drop_oldest` + `15% High` | `4,880 / 2,648 / 0` | `2,232 / 0 / 0` | **`35.97 / 50.63`** | **`50.67 / 66.11`** | `105.91` | **`105.75` (`99.85%`)** | `271.66` | `16 / 17` | `36.9 MiB / 0` |

### 优先级隔离细分（`bp_burst_priority_mix_dl120.json`）

| 优先级组 | 提交数 | 完成数 | 完成率 | `queue_wait` P50 / P99 (ms) | 端到端 P50 / P99 (ms) |
|---|---:|---:|---:|---:|---:|
| `Normal`（85% 洪峰背景流） | `4,145` | `2,017` | `48.66%` | `46.83 / 65.58` | `61.82 / 80.35` |
| **`High`（15% 高优告警通道）** | `735` | **`631`** | **`85.85%`** | **`20.07 / 49.75` (`P50 -57.1%`)** | **`34.81 / 64.46`** |

### 背压工程选型结论（直接指导 P4 / P5）
1. **实时视频流（P4 `edge-vision`）首选 `drop_oldest` + `deadline`**：
   - 虽然 `reject` / `drop_newest` / `drop_oldest` 的总完成吞吐都是 `~105 FPS`（由硬件上限决定），但 `reject` 与 `drop_newest` 把队列塞满了陈旧帧，导致 `queue_wait P50` 高达 `109 ms`、端到端超过 `120 ms` SLA，**有效产出（Goodput）暴跌至 `42.8 ~ 43.6 FPS`（近 60% NPU 算力被浪费在过期帧上）**；
   - `drop_oldest` 持续淘汰队列最老帧，把已完成帧的 `queue_wait P50` 压半至 **`46.92 ms`**、端到端 P99 压至 **`67.03 ms`**，**Goodput 飙升至 `104.83 FPS`（`99.89%` 准时达标，是 `reject` 的 `2.45×`）**。
2. **HTTP API（P5 `POST /v1/infer`）首选 `reject` 或 `block + deadline`**：`reject` 能在微秒级返回 `ResourceExhausted` 映射 HTTP `429/503`，防止客户端连接池雪崩；无 `deadline` 的 `block` 会把生产者反压卡死（跳过 `2,258` 帧）、端到端 P99 膨胀到 `296 ms`、突发恢复时间长达 `437.3 ms`。
3. **严格内存封顶与零泄漏实证**：全部 6 组过载测试下 `queue_peak_size == 16`、`peak_live_frames <= 22`、`VmHWM` 恒定封顶在 `36.6 ~ 36.9 MiB`（绝不随洪峰增长），压测结束瞬间 `live_frames_after == 0`、`in_flight_after == 0`、`open_fds_delta == 0`、`conservation_ok == true`。
4. **高优先级隔离有效**：15% `High` 通道在 237% 背景洪峰下仍保持 **`85.85%`** 完成率，排队中位延迟从 `46.83 ms` 压低至 **`20.07 ms`（`-57.1%`）**。

---

## 5. 复现命令与故障注入验收

EdgeFlow CLI 已统一为纯 YAML 配置驱动（完整字段说明见 [config-reference.md](config-reference.md)），可直接复用仓库内置预设配置复现关键基线：

```bash
# 1. 最佳吞吐点 4W bound+NEON（5,000 帧，实测 178.25 FPS）
./build/release/edgeflow validate -c ./configs/bench_scheduler_b5_4w.yaml
./build/release/edgeflow bench    -c ./configs/bench_scheduler_b5_4w.yaml

# 2. 三段式 Burst 洪峰背压（drop_oldest）+ 120 ms SLA + 15% 高优隔离
./build/release/edgeflow validate -c ./configs/bench_scheduler_burst.yaml
./build/release/edgeflow bench    -c ./configs/bench_scheduler_burst.yaml
```

若需单独复现 **B4（`1W CORE_0_1`）vs B5（`2W dup`）** 5,000 帧对照并将结果写入指定 JSON 文件，可复制 [`configs/bench_scheduler_b5_4w.yaml`](../configs/bench_scheduler_b5_4w.yaml) 并调整 `scheduler` 与 `bench.output` 字段（或在临时配置中覆盖）：

```bash
# 3. B4 基线（1W CORE_0_1, queue_size=16, 5,000 帧）
cat <<'EOF' > /tmp/b4_yolov8n_s4_core01_5k.yaml
version: 1
model:
  path: ./models/yolov8n.rknn
  backend: rknn
  output_mode: native
  zero_copy: true
  bind_native_outputs: true
  run_timeout_ms: 5000
preprocess:
  backend: rga
  resize: auto
  src: { width: 1920, height: 1080, format: nv12, memory: dmabuf }
scheduler:
  npu_mode: core0_1
  workers: 1
  queue_size: 16
  backpressure: block
bench:
  target: scheduler
  workload: sustained
  streams: 4
  inflight: 4
  warmup: 40
  requests: 5000
  output: ./benchmarks/b4_yolov8n_s4_core01_5k.json
EOF
./build/release/edgeflow bench -c /tmp/b4_yolov8n_s4_core01_5k.yaml

# 4. B5 基线（2W dup 各绑单核, queue_size=16, 5,000 帧）
#    将上述配置中 scheduler.npu_mode 改为 dual_core、workers 改为 2、context_mode 设为 dup 即可
sed -e 's/npu_mode: core0_1/npu_mode: dual_core/' \
    -e 's/workers: 1/workers: 2\n  context_mode: dup/' \
    -e 's/b4_yolov8n_s4_core01_5k.json/b5_yolov8n_s4_dual_dup_5k.json/' \
    /tmp/b4_yolov8n_s4_core01_5k.yaml > /tmp/b5_yolov8n_s4_dual_dup_5k.yaml
./build/release/edgeflow bench -c /tmp/b5_yolov8n_s4_dual_dup_5k.yaml
```

### Step 4 故障注入覆盖（`edgeflow_scheduler_fault_tests` + `edgeflow_cli_tests`）
- **4 种背压策略持续超载有界性**：验证 `queue_peak_size <= capacity`、上游 `BufferPool` 零槽位残留、`open_fds_delta == 0`、`conservation_ok == true`。
- **间歇性 NPU 故障隔离 + 连续失败熔断**：间歇错误隔离不拖垮 Worker；连续失败达阈值立即打开熔断器并快速中止排队请求。
- **真实 `SIGTERM` 优雅退出**：子进程在 `Block` 背压满载阻塞态收到真实 `SIGTERM` 后毫秒级唤醒生产者、等待在途推理结束并逆序释放资源，线程数与 FD 零泄漏。
- **磁盘只读 / 不可写路径故障**：`bench.output` 指向只读目录返回明确退出码 `1`，无未处理异常。
