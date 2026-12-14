# 04 - RK3576 RGA 硬件预处理与 DMA-BUF 零拷贝性能报告（v0.3.0）

本文档归档 EdgeFlow `v0.3.0`（P2 阶段 `edge-frame` 收官版本）在 KickPi RK3576 开发板上的 **RGA IM2D 硬件预处理性能与精度基线**、**B2（RGA Copy）vs B3（RGA + DMA-BUF 零拷贝输入 + 原生量化/FP16 输出）端到端消融对照**、**RKNN `2.0.0b0` DMA-BUF 兼容性探针实测结论**，以及 **DVFS 动态调频影响分析与零泄漏验收结果**。

---

## 1. 测试环境与测量口径

| 项目 | 实测信息 |
|---|---|
| 开发板 / 架构 | KickPi RK3576 (`rockchip,rk3576-evb1-v10`, `aarch64`, 4×A72 大核 `policy4` + 4×A53 小核 `policy0`, 双核 RKNPU, RGA2_PRO) |
| 系统与内核 | Ubuntu 24.04.3 LTS, Linux `6.1.75` |
| 物理内存 | `3897.9 MiB` |
| RKNN Runtime & 驱动 | `/lib/librknnrt.so` `2.0.0b0 (35a6907d79@2024-03-24T10:31:14)`, RKNPU 驱动 `v0.9.7`（`/dev/dri/renderD129` 普通用户 RW） |
| RGA 硬件与运行库 | `/usr/lib/aarch64-linux-gnu/librga.so.2.1.0`, `rga_api 1.10.1_[0]`（`/dev/rga` 普通用户 RW） |
| DMA-BUF 分配节点 | `/dev/dma_heap/system`（普通用户 RW，`DMA_HEAP_IOCTL_ALLOC` + `mmap` + `DMA_BUF_IOCTL_SYNC`） |
| 编译器与版本 | `g++ 13.3.0`, CMake `Release` 预设（`-O3`, Ninja）, EdgeFlow `0.3.0` |
| 归档 JSON 测试口径 | `edgeflow bench preprocess`（预热 20 轮 + 正式 500 轮）与 `step5_ab`（预热 20 轮 + 正式 1,000 轮）；进程通过 `taskset -c 4-7` 绑大核、组间 `sleep 3`；NPU 稳态 `950 MHz`，CPU `schedutil` 与 DDR `dmc` 保持系统默认调频 |
| 端到端计时范围（`step5_ab`） | 单帧覆盖 **RGA 预处理 → RKNN 推理 → 后处理（Top-5 分类 / YOLOv8 解码 + NMS + Letterbox 原图坐标反算）**，不含模型加载与 JPEG 解码；1080p NV12 由样图预转换存入 DMA-BUF |
| 资源与泄漏监控口径 | 预热结束后刷新内核线程本地 RSS 统计缓存，再通过 `/proc/self/status`（`VmRSS`/`VmHWM`）、`/proc/self/fd` 与 `getrusage(RUSAGE_SELF)` 采集压测前后差值 |

> **零拷贝语义界定**：本文所称“DMA-BUF 零拷贝输入”指 RGA 直接向映射的共享 DMA-BUF `Tensor` 写入目标帧，RKNN 通过 `rknn_create_mem_from_fd` + `rknn_set_io_mem` 一次绑定并复用该缓冲，应用层消除每帧 Host 拷贝与 `rknn_inputs_set` 提交（`inputs_set_per_frame = 0`、`dma_bindings = 1`）。因 `attr.pass_through = 0`，RKNN Runtime 内部仍可按模型要求执行必要的输入转换，不空口宣称硬件全程零内存读写。

---

## 2. 归档原始 JSON 基线清单

### 2.1 预处理对照基线（`edgeflow bench preprocess`，500 轮/组）

| 归档文件 | 源规格与内存 | 目标规格与模式 | 预热 / 正式轮数 | 对比维度 |
|---|---|---|---:|---|
| [`benchmarks/prep_1080p_nv12_640_dmabuf.json`](../benchmarks/prep_1080p_nv12_640_dmabuf.json) | `1920×1080 NV12` (`dmabuf`) | `640×640 RGB888 NHWC` (`letterbox`) | `20 / 500` | 检测流典型 NV12 输入 CPU vs RGA |
| [`benchmarks/prep_720p_nv12_224_dmabuf.json`](../benchmarks/prep_720p_nv12_224_dmabuf.json) | `1280×720 NV12` (`dmabuf`) | `224×224 RGB888 NHWC` (`stretch`) | `20 / 500` | 分类流典型 NV12 输入 CPU vs RGA |
| [`benchmarks/prep_1080p_rgb888_640_host.json`](../benchmarks/prep_1080p_rgb888_640_host.json) | `1920×1080 RGB888` (`host`) | `640×640 RGB888 NHWC` (`letterbox`) | `20 / 500` | 大尺寸 Host 虚拟地址 RGA 反向案例 |

### 2.2 B2 vs B3 端到端链路基线（`step5_ab`，1080p NV12 DMA 输入，1,000 轮/组，NPU `950 MHz`）

| 归档文件 | 阶段代号 | 模型 | 输入路径 | 输出模式 | 预热 / 正式轮数 |
|---|---|---|---|---|---:|
| [`benchmarks/b2_mobilenet_1080p_nv12_rga_copy_float.json`](../benchmarks/b2_mobilenet_1080p_nv12_rga_copy_float.json) | B2 | `mobilenet_v1.rknn` | RGA → Host Copy (`inputs_set`) | `float` (`Float32`, `4,004 B`) | `20 / 1000` |
| [`benchmarks/b3_mobilenet_1080p_nv12_rga_dma_float.json`](../benchmarks/b3_mobilenet_1080p_nv12_rga_dma_float.json) | B3a | `mobilenet_v1.rknn` | RGA → DMA-BUF (`set_io_mem`) | `float` (`Float32`, `4,004 B`) | `20 / 1000` |
| [`benchmarks/b3_mobilenet_1080p_nv12_rga_dma_native.json`](../benchmarks/b3_mobilenet_1080p_nv12_rga_dma_native.json) | B3 | `mobilenet_v1.rknn` | RGA → DMA-BUF (`set_io_mem`) | `native` (`Float16`, `2,002 B`) | `20 / 1000` |
| [`benchmarks/b2_yolov8n_1080p_nv12_rga_copy_float.json`](../benchmarks/b2_yolov8n_1080p_nv12_rga_copy_float.json) | B2 | `yolov8n.rknn` | RGA → Host Copy (`inputs_set`) | `float` (`Float32`, `4.65 MiB`) | `20 / 1000` |
| [`benchmarks/b3_yolov8n_1080p_nv12_rga_dma_float.json`](../benchmarks/b3_yolov8n_1080p_nv12_rga_dma_float.json) | B3a | `yolov8n.rknn` | RGA → DMA-BUF (`set_io_mem`) | `float` (`Float32`, `4.65 MiB`) | `20 / 1000` |
| [`benchmarks/b2_yolov8n_1080p_nv12_rga_copy_native.json`](../benchmarks/b2_yolov8n_1080p_nv12_rga_copy_native.json) | B2b | `yolov8n.rknn` | RGA → Host Copy (`inputs_set`) | `native` (`Int8`, `1.16 MiB`) | `20 / 1000` |
| [`benchmarks/b3_yolov8n_1080p_nv12_rga_dma_native.json`](../benchmarks/b3_yolov8n_1080p_nv12_rga_dma_native.json) | B3 | `yolov8n.rknn` | RGA → DMA-BUF (`set_io_mem`) | `native` (`Int8`, `1.16 MiB`) | `20 / 1000` |

- `mobilenet_v1.rknn` SHA-256：`bc66943ea85ec0dd8a04da22c4276bfc8a4c6fe24f5ea8be7a1e5c3c22c8259d`
- `yolov8n.rknn` SHA-256：`d11a916b23b962c270d0b0fe7d9acd74e9e955dd9c01909e40adf5561f0d9840`

---

## 3. 预处理专项：CPU vs RGA 性能、精度与内存路径分水岭

复现命令：

```bash
taskset -c 4-7 ./build/release/edgeflow bench preprocess \
  --src 1920x1080 --dst 640x640 --src-format nv12 --memory dmabuf \
  --resize letterbox --warmup 20 --runs 500 \
  --output ./benchmarks/prep_1080p_nv12_640_dmabuf.json

taskset -c 4-7 ./build/release/edgeflow bench preprocess \
  --src 1280x720 --dst 224x224 --src-format nv12 --memory dmabuf \
  --resize stretch --warmup 20 --runs 500 \
  --output ./benchmarks/prep_720p_nv12_224_dmabuf.json

taskset -c 4-7 ./build/release/edgeflow bench preprocess \
  --src 1920x1080 --dst 640x640 --src-format rgb888 --memory host \
  --resize letterbox --warmup 20 --runs 500 \
  --output ./benchmarks/prep_1080p_rgb888_640_host.json
```

### 3.1 实测性能与 CPU 占用对照（500 轮）

> 注：`edgeflow bench preprocess` 中 RGA 输出张量使用 Host `Tensor`（`D->H` 或 `H->H`）以便与 CPU 输出逐字节计算像素误差。

| 测试场景 | 后端 | Min (ms) | Mean (ms) | P50 (ms) | P99 (ms) | 墙钟吞吐 (FPS) | 加速比 (`Mean / P50`) | CPU 耗时 ms/帧 (`user / sys`) | 进程 CPU 占比 | `VmRSS / FD` 差值 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1080p NV12 (`dmabuf`) → `640×640` Letterbox** | CPU | `16.613` | `16.672` | `16.659` | `16.921` | `59.98` | `1.00×` | `16.642` (`16.642 / 0.000`) | `99.82%` | `0 KiB / 0` |
| | **RGA (`D->H`)** | **`3.686`** | **`4.527`** | **`4.612`** | **`5.499`** | **`220.88`** | **`3.68× / 3.61×`** | **`1.909`** (`0.134 / 1.775`, **`-88.5%`**) | **`42.17%`** (`-57.65 pp`) | `0 KiB / 0` |
| **720p NV12 (`dmabuf`) → `224×224` Stretch** | CPU | `6.515` | `6.550` | `6.544` | `6.668` | `152.67` | `1.00×` | `6.549` (`6.541 / 0.008`) | `99.98%` | `0 KiB / 0` |
| | **RGA (`D->H`)** | **`1.201`** | **`1.495`** | **`1.521`** | **`1.701`** | **`668.75`** | **`4.38× / 4.30×`** | **`0.489`** (`0.009 / 0.480`, **`-92.5%`**) | **`32.73%`** (`-67.25 pp`) | `0 KiB / 0` |
| **1080p RGB888 (`host`) → `640×640` Letterbox** | CPU | `3.687` | `3.920` | `3.963` | `4.141` | `255.10` | `1.00×` | `3.919` (`3.912 / 0.008`) | `99.98%` | `0 KiB / 0` |
| | RGA (`H->H`) | `9.459` | `10.442` | `10.421` | `12.447` | `95.76` | `0.38× / 0.38×` | `6.532` (`0.004 / 6.528`, `+66.7%`) | `62.55%` (`-37.43 pp`) | `0 KiB / 0` |

### 3.2 RGA vs CPU 像素精度与安全回退验收

| 测试场景 | 对比字节数 | `MAE` | `max_diff` | `border_max_diff` | `letterbox_match` | `rga_runs / fallbacks` |
|---|---:|---:|---:|---:|---|---|
| `1080p NV12 -> 640×640 Letterbox` | `1,228,800` | **`0.2746`** | `4` | **`0`** | `true` | `500 / 0` |
| `720p NV12 -> 224×224 Stretch` | `150,528` | **`0.7008`** | `4` | **`0`** | `true` | `500 / 0` |
| `1080p RGB888 -> 640×640 Letterbox` | `1,228,800` | **`0.1055`** | **`1`** | **`0`** | `true` | `500 / 0` |

- **精度完全对齐**：RGB 缩放 `MAE` 仅 `0.11`（最大单像素差 `1`）；NV12（BT.601 Limited Range）`MAE < 0.71`、最大差 `4`；Letterbox 填充区与几何信息全部 `border_max_diff == 0`、`letterbox_match == true`。
- **硬件约束前置校验与安全回退**：`RgaPreprocessor` 在提交硬件前校验尺寸 `[2, 8192]`、单次 `16×` 缩比上限、NHWC 输出、4 字节对齐、RGB888 3 字节整除 stride、NV12 偶数行偏移以及 RGA2_PRO 不支持的混合轴缩放方向（一轴缩小+另一轴放大）。`--preprocess auto` 时自动安全回退 `CpuPreprocessor`（含 DMA-BUF 输入临时 `mmap` + `DMA_BUF_IOCTL_SYNC` 读回）；`--preprocess rga` 或目标为 DMA-BUF `Tensor` 时严格返回 `Unsupported`，禁止静默降级。

### 3.3 关键工程发现：RGA 必须与 DMA-BUF 配合使用

对比表中第 1 组与第 3 组揭示了嵌入式硬件加速的一条关键规律：
1. **NV12 视频流上 RGA 优势显著**：CPU 做 NV12→RGB 色彩转换与双线性缩放高度算力密集（`16.67 ms`），即使输出仍落在 Host 内存（`RGA D->H`），RGA 仍达成 **`3.68× ~ 4.38×`** 加速并将每帧 CPU 时间砍掉 **`88.5% ~ 92.5%`**。
2. **大尺寸 RGB Host 内存走 RGA 出现性能倒挂**：1080p `RGB888` 体积为 `6.22 MB`（是 NV12 的 `2×`），CPU 仅需 `3.92 ms`；但 `RGA (H->H)` 的内核态 `sys` 时间飙升至 **`6.528 ms/帧`**（用户态仅 `0.004 ms/帧`），总延迟反而达到 `10.442 ms`（仅 `0.38×`）。根因在于 `importbuffer_virtualaddr` 对大块普通用户态内存反复执行页锁、IOMMU 映射与缓存刷洗。
3. **切到全链路 DMA-BUF（`RGA D->D`）彻底消除倒挂**：当输出 `Tensor` 同样采用 DMA-BUF（第 4 节 `step5_ab` 的 `dma` 路径），`1080p NV12 -> 640×640` 预处理进一步从 `4.56 ms` 降至 **`2.85 ms`**（全锁频下 `2.54 ms`，且 1080p `RGB/BGR/RGBA/NV12` 全部收敛到 `2.54 ~ 2.56 ms`、CPU 仅 `0.43 ms/帧`）。

---

## 4. B2 vs B3 端到端链路对比：DMA-BUF 输入零拷贝与原生输出

复现命令（`1080p NV12` DMA 输入，每组预热 20 帧 + 正式 1,000 帧）：

```bash
# MobileNetV1: B2 (copy+float) vs B3a (dma+float) vs B3 (dma+native)
taskset -c 4-7 ./build/release/step5_ab mobile nv12 copy float  1000 ./benchmarks/b2_mobilenet_1080p_nv12_rga_copy_float.json
sleep 3
taskset -c 4-7 ./build/release/step5_ab mobile nv12 dma  float  1000 ./benchmarks/b3_mobilenet_1080p_nv12_rga_dma_float.json
sleep 3
taskset -c 4-7 ./build/release/step5_ab mobile nv12 dma  native 1000 ./benchmarks/b3_mobilenet_1080p_nv12_rga_dma_native.json

# YOLOv8n: 四路正交消融 (B2 / B3a / B2b / B3)
taskset -c 4-7 ./build/release/step5_ab yolo nv12 copy float  1000 ./benchmarks/b2_yolov8n_1080p_nv12_rga_copy_float.json
sleep 3
taskset -c 4-7 ./build/release/step5_ab yolo nv12 dma  float  1000 ./benchmarks/b3_yolov8n_1080p_nv12_rga_dma_float.json
sleep 3
taskset -c 4-7 ./build/release/step5_ab yolo nv12 copy native 1000 ./benchmarks/b2_yolov8n_1080p_nv12_rga_copy_native.json
sleep 3
taskset -c 4-7 ./build/release/step5_ab yolo nv12 dma  native 1000 ./benchmarks/b3_yolov8n_1080p_nv12_rga_dma_native.json
```

### 4.1 MobileNetV1（1080p NV12，小输出 `Float16`，1,000 轮，NPU `950 MHz`）

| 指标 | B2：`copy + float`（基线） | **B3a：`dma + float`** | B3：`dma + native` |
|---|---:|---:|---:|
| DMA 绑定次数 / 每帧 `inputs_set` | `0 / 1` | **`1 / 0`** | **`1 / 0`** |
| 输出缓冲 (`output_bytes`) | `4,004 B` (`Float32`) | `4,004 B` (`Float32`) | **`2,002 B` (`Float16`, `-50%`)** |
| 预处理 Mean / Min (ms) | `2.980 / 2.217` | **`2.746 / 2.036`** | `2.759 / 2.056` |
| 推理 Mean / Min (ms) | `3.033 / 2.366` | **`2.778 / 2.258`** | `2.781 / 2.246` |
| 后处理 Mean / Min (ms) | `0.028 / 0.009` | **`0.029 / 0.008`** | `0.077 / 0.021` |
| **整帧 Mean / Min (ms)** | `6.041 / 4.660` | **`5.553 / 4.402`** | `5.617 / 4.399` |
| 整帧 P50 / P99 (ms) | `5.567 / 7.813` | `5.711 / 6.690` (`P99 -14.4%`) | `5.772 / 6.753` (`P99 -13.6%`) |
| **墙钟吞吐 (`wall_fps`)** | `165.45 FPS` | **`180.04 FPS (+8.8%)`** | `177.94 FPS (+7.6%)` |
| **CPU 耗时 ms/帧 (`user / sys`)** | `1.592` (`0.507 / 1.084`) | **`1.130 (-29.0%)`** (`0.341 / 0.789`) | `1.189 (-25.3%)` (`0.350 / 0.840`) |
| 进程 CPU 占比 (`cpu_usage_pct`) | `26.33%` | **`20.34%` (`-5.99 pp`)** | `21.16%` (`-5.17 pp`) |
| `VmRSS` / `open_fds` 差值 | `0 KiB / 0` | `0 KiB / 0` | `0 KiB / 0` |
| Top-1 预测结果一致性 | `id=156, 0.973145` | `id=156, 0.973145`（完全一致） | `id=156, 0.973145`（完全一致） |

**MobileNetV1 分析**：
- **DMA-BUF 输入零拷贝贡献核心收益**：在 `1080p NV12` 流水线上，开启 `dma` 后整帧吞吐提升 **`+8.8%`**（`165.45 → 180.04 FPS`）、P99 延迟压低 **`-14.4%`**（`7.813 → 6.690 ms`），每帧 CPU 耗时减少 **`-29.0%`**。
- **小输出模型不必盲目强制 `native`**：MobileNetV1 输出仅 `1,001` 个元素（`4,004 → 2,002 B`），当前可移植标量版 `HalfToFloat()`（基于 `std::ldexp`）在后处理多花约 `~0.013 ~ 0.049 ms`，略微抵消 `2 KB` 传输收益，使 `dma + float` 略快于 `dma + native`。这印证了 EdgeFlow 保留 `--output-mode <float|native>` 按模型输出规模灵活配置的正确性。

---

### 4.2 YOLOv8n（1080p NV12，大输出 9 分支 `INT8`，1,000 轮四路消融，NPU `950 MHz`）

| 指标 | B2：`copy + float`（基线） | B3a：`dma + float`（仅零拷贝） | B2b：`copy + native`（仅 INT8） | B3：`dma + native`（全量） |
|---|---:|---:|---:|---:|
| DMA 绑定次数 / 每帧 `inputs_set` | `0 / 1` | **`1 / 0`** | `0 / 1` | **`1 / 0`** |
| 输出缓冲 (`output_bytes`) | `4,872,000 B` (`4.65 MiB`) | `4,872,000 B` (`4.65 MiB`) | **`1,218,000 B` (`1.16 MiB`, `-75%`)** | **`1,218,000 B` (`1.16 MiB`, `-75%`)** |
| 预处理 Mean / Min (ms) | `4.561 / 3.776` | **`2.848 / 2.443`** | `4.561 / 3.836` | **`2.942 / 2.448`** |
| 推理 Mean / Min (ms) | `22.932 / 18.863` | `22.332 / 18.559` | **`20.659 / 16.063`** | `24.014` / **`16.361`** |
| 后处理 Mean / Min / P99 (ms) | `1.040 / 0.797 / 1.361` | `1.064 / 0.792 / 1.674` | `0.660` / **`0.452`** / `2.280` | `0.893` / **`0.454`** / **`2.317`** |
| **整帧 Min (ms)**（反映满频上限） | `24.445` | `22.605 (-7.5%)` | `20.941 (-14.3%)` | **`19.735 (-19.3%)`** |
| **整帧 Mean / P50 / P99 (ms)** | `28.532 / 28.537 / 30.586` | `26.243 / 26.125 / 33.236` | **`25.880 / 25.440`** / `34.446` | `27.848 / 27.706 / 32.901` |
| **墙钟吞吐 (`wall_fps`)** | `35.05 FPS` | `38.10 FPS (+8.7%)` | **`38.64 FPS (+10.2%)`** | `35.91 FPS (+2.5%)`（见 4.3 节） |
| **CPU 耗时 ms/帧 (`user / sys`)** | `9.724` (`6.391 / 3.333`) | `7.700 (-20.8%)` (`6.000` / **`1.700`**) | **`6.905 (-29.0%)`** (**`3.178`** / `3.727`) | `6.993 (-28.1%)` (`3.792 / 3.201`) |
| **进程 CPU 占比 (`cpu_usage_pct`)** | `34.08%` | `29.34%` | `26.68%` | **`25.11%`（全场最低）** |
| **峰值内存 (`peak_vm_hwm_kib`)** | `28,376 KiB` (`27.7 MiB`) | `24,268 KiB` (`23.7 MiB`) | `24,812 KiB` (`24.2 MiB`) | **`21,436 KiB` (`20.9 MiB`, `-6.78 MiB`)** |
| `VmRSS` / `open_fds` 差值 | `0 KiB / 0` | `0 KiB / 0` | `0 KiB / 0` | **`0 KiB / 0`** |
| 检测结果一致性（5 目标） | 基准（4 person + 1 bus） | 类别/分数/坐标 `0.000000` | 分数差 `0`，最大坐标差 `0.000061 px` | 分数差 `0`，最大坐标差 `0.000061 px` |

---

### 4.3 现象归因：默认调频下 `dma + native` 最小帧最快（`19.74 ms`），为何均值反高于单项？

观察上表最后两列可以看到非常清晰的两条证据：
1. **单开两项各自精准打击不同热点**：
   - 仅开 `dma`（B3a）：`sys` 内核态时间直接腰斩（`3.333 → 1.700 ms`，`-49.0%`），预处理省 `1.713 ms`，FPS `+8.7%`；
   - 仅开 `native`（B2b）：`user` 用户态时间直接腰斩（`6.391 → 3.178 ms`，`-50.3%`），输出缓冲缩减 `75%`，后处理 `min` 从 `0.797 → 0.452 ms`，FPS `+10.2%`。
2. **双开（B3）触发了内核 DVFS 节能降频反噬**：
   - B3 的 **`frame.min = 19.735 ms`**（比基线快 `4.710 ms` / `-19.3%`，等效峰值 `50.7 FPS`），`VmHWM`（`21.4 MiB`）与 `cpu_usage_pct`（`25.11%`）均为全场最低；
   - 但纯 CPU 执行的 `postprocess` 在 B3 中呈现 **`min = 0.454 ms` vs `p95 = 2.284 ms` / `p99 = 2.317 ms`**——首尾落差高达 **`5.10×`**，精确对应 RK3576 A72 大核 `policy4` 的最高/最低频比 **`2208 MHz / 408 MHz = 5.41×`**；
   - 原因是 DMA + INT8 将每帧 CPU 占空比压低并把输出内存读写带宽砍掉 `75%` 后，在系统默认 `schedutil`（CPU）+ `dmc`（DDR）策略下，内核反而把大核压至 `408 MHz`、DDR 压至 `534 MHz`，反向拉长了 `ioctl` 与推理等待耗时。

---

### 4.4 全锁频正交消融补充验证（隔离 DVFS 后的纯代码收益）

为彻底剥离 CPU `schedutil` 与 DDR `dmc` 降频干扰，我们在同台 RK3576 上锁定全频点（`A72 = 2208 MHz`、`A53 = 2016 MHz`、`DDR = 2736 MHz`、`NPU = 950 MHz core0`，逐组审计内核 `time_in_state` / `trans_stat` 确认 0 次掉频，每组 5,000 轮）执行了补充消融对照：

| 测试组（`1080p NV12 -> YOLOv8n`，全锁频 5,000 轮） | 预处理 (ms) | 推理 (ms) | 后处理 (ms) | 整帧 Mean / P99 (ms) | **实测 FPS** | 相对 Step 4 | **CPU ms/帧 (`user / sys`)** | CPU 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A72 · Step 3：`CPU + copy + float` | `16.295` | `19.207` | `0.820` | `36.322 / 37.31` | `27.53` | `-35.5%` | `22.488` (`21.38 / 1.11`) | `+189.0%` |
| A72 · Step 4：`RGA + copy + float`（基线） | `3.949` | `18.650` | `0.835` | `23.434 / 24.97` | **`42.67`** | 基线 | `7.781` (`5.00 / 2.78`) | 基线 |
| A72 · Step 5a：`RGA + dma + float` | **`2.620`** | `17.878` | `0.821` | `21.319 / 22.97` | **`46.90`** | **`+9.9%`** | `6.070` (`4.67` / **`1.40`**) | `-22.0%` |
| A72 · Step 5b：`RGA + copy + native` | `3.978` | **`16.408`** | **`0.473`** | `20.859 / 22.13` | **`47.94`** | **`+12.4%`** | `5.027` (**`2.29`** / `2.74`) | `-35.4%` |
| **A72 · Step 5 全量：`RGA + dma + native`** | **`2.605`** | **`15.732`** | **`0.478`** | **`18.814 / 20.16`** | **`53.15`** | **`+24.6%`** | **`3.333`** (**`2.08 / 1.25`**) | **`-57.2%`** |
| A53 小核 · `RGA + copy + float` | `4.274` | `20.466` | `3.185` | `27.926 / —` | `35.81` | 基线 | `11.799` (`8.64 / 3.16`) | 基线 |
| **A53 小核 · `RGA + dma + native`** | **`2.824`** | **`16.865`** | **`1.187`** | **`20.875 / —`** | **`47.90`** | **`+33.8%`** | **`5.572`** (`3.79 / 1.78`) | **`-52.8%`** |

> 说明：本表为锁定系统 `performance` 调频策略后的专项消融补充数据，用于排除默认节能策略导致的均值失真，与第 4.2 节默认调频可复现基线互为印证。

核心结论：
1. **两项优化严格正交且收益可叠加**：消除 DVFS 干扰后，单独开启 DMA 节省 `2.115 ms`，单独开启 INT8 节省 `2.575 ms`（理论和 `4.690 ms`），合体实测节省 **`4.620 ms`**（仅差 `0.070 ms`），相对 Step 4 RGA 基线 **`+24.6% FPS` / `-57.2% CPU`**，相对 Step 3 纯 CPU 基线 **`+93.1% FPS` / `-85.2% CPU`**。
2. **A53 小核反超优化前 A72 大核**：全量优化后，A53 小核端到端跑出 **`47.90 FPS`**，反超优化前 A72 大核的 `42.67 FPS`（`+12.3%`）；其中纯 INT8 后处理在 A53 上提速 **`4.99×`**（`3.210 → 0.643 ms`），证明视觉预处理+推理调度可下放小核运行，将大核释放给上层业务。

---

## 5. RKNN `2.0.0b0` DMA-BUF 兼容性实测与工程约束

通过板端独立探针 [`tests/hardware/step5_probe.cpp`](../tests/hardware/step5_probe.cpp) 与交替换槽回归测试 [`tests/hardware/test_step5.cpp`](../tests/hardware/test_step5.cpp)，实测锁定了 `librknnrt.so 2.0.0b0` + 驱动 `v0.9.7` 下的 5 条关键运行时行为与防御措施：

1. **外部 DMA-BUF 必须已 `mmap`**：传 `virt_addr = nullptr` 调用 `rknn_create_mem_from_fd` 虽返回非空句柄，但随后的 `rknn_set_io_mem` 必报 **`rc = -4` (`RKNN_ERR_MALLOC_FAIL`)**（MobileNetV1 与 YOLOv8n 均复现）。EdgeFlow 在 `AcquireDmaTensor()` 与 `RknnContext::BindInput()` 中强制拦截未映射的 DMA-BUF `Tensor`。
2. **`set_io_mem` 后原生输入查询维度变异**：首次调用 `rknn_set_io_mem` + `rknn_run` 之后，`RKNN_QUERY_NATIVE_NHWC_INPUT_ATTR` 会从 `NHWC INT8 1×224×224×3`（或 `1×640×640×3`）变异为 5 维 `NHWC UINT8 1×1×224×224×3`。`RknnContext::BindInput()` 仅在首次绑定（`!binding_`）时校验底层紧凑步长，后续换槽由 `RunTensors` 逐次校验逻辑张量。
3. **外部 FD 所有权与析构逆序安全**：实测 `rknn_destroy_mem(ctx, mem)` **不会关闭**外部 DMA-BUF FD（`fcntl(fd, F_GETFD) >= 0`）。`RknnContext::InputBinding` 持有 `std::shared_ptr<void> owner` 保活缓冲池槽位，在 `RknnContext::Reset()` 中严格先销毁 `binding_` 再调用 `rknn_destroy()`，彻底避免释放顺序反转导致的悬空引用或误回收。
4. **混合零拷贝输入 + 预分配原生输出稳定可用**：`rknn_set_io_mem` 输入与 `rknn_outputs_get(want_float=0, is_prealloc=1)` 紧凑逻辑输出可稳定协同工作；已实测同一上下文不允许不重载模型直接从 DMA 输入切回 Host 输入（`RknnContext::RunTensors` 显式返回 `Unsupported`）。
5. **连续换槽与私有 `ioctl` 探测确认**：
   - `edgeflow_step5_tests --stress` 对 MobileNetV1 与 YOLOv8n 各执行 **1,000 次换槽重绑**（含预热共 `1,020` 帧 / `1,014` 次绑定），两模型均满足 **`open_fds_delta == 0`、`vm_rss_delta_kib == 0`**，且全部原生输出与 Host 基准**逐字节一致**。
   - `strace` 观察到每帧 `rknn_run` 会对外部 DMA FD 探测一次 Rockchip 私有 `DMA_BUF_IOCTL_SYNC_PARTIAL`（`ENOTTY`），标准 `/dev/dma_heap/system` 不支持后 SDK 自动回退标准全量同步，不影响正确性与句柄回收。

---

## 6. 自动化测试套件与四组合回归矩阵

P2 在原有 5 套测试基础上新增预处理、缓冲池、DMA-BUF、RGA 与零拷贝 5 套测试，全开状态下共 **10 套 CTest**：

| 测试套件 | 核心覆盖内容 | 启用条件 |
|---|---|---|
| `edgeflow_version` | CLI 版本（`0.3.0`）、Git 提交、RKNN/RGA 后端开关输出 | 始终 |
| `edgeflow_unit_tests` | 核心工具、SHA-256、进程探针、通用 `Benchmark`、YOLOv8 Float32 & 原生 `Int8` DFL 解码、外部 DMA `Tensor` 生命周期校验、`HalfToFloat`/`ReadScores` | 始终 |
| `edgeflow_preprocess_tests` | `FrameDesc`/`Frame` 布局与边界、`ComputeLetterboxInfo`、`MapDetectionsToOriginal`、`CpuPreprocessor`（4 格式/NHWC/NCHW/对齐 stride/快路径）与 `ComputePixelError` | 始终 |
| `edgeflow_buffer_pool_tests` | `ScopedFd` RAII、有界 `BufferPool`（上限拦截、FIFO 淘汰、best-fit 复用、多线程并发、池先于句柄析构安全） | 始终 |
| `edgeflow_dma_buf_tests` | `/dev/dma_heap/system` 分配/`mmap`/`ScopedDmaBufSync`、DMA `BufferPool` 复用与零 FD/RSS 泄漏 | 始终（无设备跳过硬件段） |
| `edgeflow_cli_tests` | `infer`（`--preprocess`/`--resize`/`--zero-copy`/`--output-mode`、跨分辨率分类/检测原图反算、奇数宽回退与严格拒绝）及 `bench preprocess`/`bench rknn` 端到端 JSON 回归 | 始终（按开关裁剪） |
| `edgeflow_fault_injection_tests` | 加载/运行时故障风暴与 `open_fds_delta == 0` 验收 | 始终 |
| `edgeflow_rknn_tests` | RK3576 真实 NPU 加载、SHA-256、推理与 `is_prealloc=1` 输出缓冲原地复用 | `WITH_RKNN=ON` |
| `edgeflow_rga_tests` | RGA vs CPU 多格式精度对照、DMA-BUF 直通、6 类约束回退与 Host/DMA 各 1,000 次零泄漏 | `WITH_RGA=ON` |
| `edgeflow_step5_tests` | 双模型 DMA 零拷贝交替帧、上下文移动、换槽重绑、原生输出逐字节一致与逆序释放（`--stress` 支持 1,000 次换槽压测） | `WITH_RKNN=ON && WITH_RGA=ON` |

### `v0.3.0` 构建回归矩阵（板端 4 组合 + CI 离线双关）

| 构建配置 | `EDGEFLOW_WITH_RKNN` | `EDGEFLOW_WITH_RGA` | 预期 CTest 套件数 |
|---|---|---|---|
| **Release** (`cmake --preset release`) | `ON` | `ON` | `10 / 10`（无硬件 `SKIP`） |
| **Debug** (`cmake --preset debug`) | `ON` | `ON` | `10 / 10`（无硬件 `SKIP`） |
| **No-RKNN** (`-DEDGEFLOW_WITH_RKNN=OFF`) | `OFF` | `ON` | `8 / 8` |
| **No-RGA** (`-DEDGEFLOW_WITH_RGA=OFF`) | `ON` | `OFF` | `8 / 8` |
| **CI Offline**（GitHub Actions `x86_64`） | `OFF` | `OFF` | `7 / 7` + `clang-format-18` 零违规 |

---

## 7. P2（`v0.3.0`）验收结论与 P3 演进方向

### P2 验收清单

- [x] **统一帧与预处理契约落地**：实现 `Frame`（`RGB888/BGR888/RGBA8888/NV12`、`Host/DmaBuf`）、`CpuPreprocessor` 与 `RgaPreprocessor`，支持任意分辨率图像推理与 Letterbox 原图坐标精确反算。
- [x] **有界缓冲池与 DMA-BUF 基础设施落地**：实现 `ScopedFd`、`DmaBufAllocator` 与线程安全有界 `BufferPool`，覆盖 Host/DMA-BUF 双后端并验证异常路径零 FD/RSS 泄漏。
- [x] **RGA 硬件预处理精度与回退闭环**：RGB 缩放 `MAE = 0.11`、NV12 `MAE <= 0.70`、`border_max_diff == 0`，不满足硬件约束时按策略安全回退 CPU 或明确拒绝。
- [x] **DMA-BUF 零拷贝输入与原生量化输出落地**：实测打通 `rknn_create_mem_from_fd` + `rknn_set_io_mem` + `want_float = 0`，YOLOv8n 输出缓冲缩减 `75%`（`4.65 → 1.16 MiB`），全锁频下相对 RGA 基线 `+24.6% FPS` / `-57.2% CPU`（相对 CPU 基线 `+93.1% FPS` / `-85.2% CPU`），1,000 次换槽零泄漏且逐字节一致。
- [x] **基准归档与文档完备**：归档 3 份预处理 JSON 与 7 份 B2/B3 端到端 JSON 至 `benchmarks/`，完成本报告及 `v0.3.0` 收官准备。

### 下一阶段演进方向（P3：异步调度、背压与双核 NPU 并发）

1. **双上下文双核 NPU 并发调度（`CORE_0` + `CORE_1`）**：基于 `rknn_dup_context`（共享权重控制 3.8 GiB 内存上限）与有界 MPMC 请求队列（可配置背压策略与优雅退出），把 RK3576 双核 NPU 算力与 P2 省下的大量 CPU 预算转化为多路高吞吐（B4/B5 基线）。
2. **预处理与后处理微优化（候选）**：
   - 在 `AutoPreprocessor` 中结合源内存类型与格式智能选路（如大尺寸 RGB Host 避免 `RGA H->H` 倒挂）；
   - 为 AArch64 补充硬件 `__fp16` 转换快路径替代 `HalfToFloat` 的标量 `std::ldexp`，消除 MobileNetV1 `Float16` 原生输出约十几微秒的微弱开销；
   - 强化 RGA 源/目标同 DMA-BUF 不同 `dup` FD 的 `fstat(st_dev, st_ino)` 别名防重叠检查。
