# 02 - RK3576 RKNN 压测基线与 P1 验收报告（v0.2.0）

本文档归档 EdgeFlow `v0.2.0`（P1 阶段 `edge-rknn` 收官版本）在 KickPi RK3576 开发板上的 **10,000 次长稳推理压测基线**、**NPU 频点对比**、**YOLOv8n 多输出检测模型兼容性与性能分析**，以及 **故障注入与零泄漏验收结果**。

---

## 1. 测试环境与测量口径

| 项目 | 实测信息 |
|---|---|
| 开发板 / 架构 | KickPi RK3576 (`rockchip,rk3576-evb1-v10`, `aarch64`, 8 核 CPU, 双核 NPU) |
| 系统与内核 | Ubuntu 24.04.3 LTS, Linux `6.1.75` |
| 物理内存 | `3897.9 MiB` |
| RKNN Runtime | `/lib/librknnrt.so` `2.0.0b0 (35a6907d79@2024-03-24T10:31:14)` |
| RKNPU 内核驱动 | `v0.9.7`（节点 `/dev/dri/renderD129` 普通用户读写正常） |
| NPU Devfreq 频点 | `/sys/class/devfreq/27700000.npu`，默认策略 `rknpu_ondemand`，支持 `300 / 400 / 500 / 600 / 700 / 800 / 900 / 950 MHz` |
| 编译器与构建配置 | `g++ 13.3.0`, CMake `Release` 预设 (`-O3`, Ninja) |
| 单次计时范围 | `RknnBackend::Run`（`rknn_inputs_set` + `rknn_run` + `rknn_outputs_get(want_float=1)` + `Tensor::FromBytes` 输出拷贝 + `rknn_outputs_release`），不含磁盘读图与 JPEG 解码 |
| 资源监控方式 | 预热结束后采集 `/proc/self/status`（`VmRSS` / `VmHWM`）与 `/proc/self/fd`（扣除采样器自身 `dirfd`），压测结束后计算有符号差值 |

---

## 2. 归档原始 JSON 基线清单

| 基线文件 | 模型 | 输入 | 预热 / 正式轮数 | `core_mask` | NPU 频率 |
|---|---|---|---:|---|---:|
| [`benchmarks/b1_mobilenet_v1_10k_300.json`](../benchmarks/b1_mobilenet_v1_10k_300.json) | `mobilenet_v1.rknn` | `dog_224x224.jpg` | `20 / 10000` | `auto` | `300 MHz` |
| [`benchmarks/b1_mobilenet_v1_10k_950.json`](../benchmarks/b1_mobilenet_v1_10k_950.json) | `mobilenet_v1.rknn` | `dog_224x224.jpg` | `20 / 10000` | `auto` | `950 MHz` |
| [`benchmarks/b2_yolov8n_200_auto.json`](../benchmarks/b2_yolov8n_200_auto.json) | `yolov8n.rknn` | `bus.jpg` (`640×640`) | `20 / 200` | `auto` | `300 MHz` |
| [`benchmarks/b2_yolov8n_200_core01.json`](../benchmarks/b2_yolov8n_200_core01.json) | `yolov8n.rknn` | `bus.jpg` (`640×640`) | `20 / 200` | `0_1` | `300 MHz` |

---

## 3. MobileNetV1 万次长稳压测（`300 MHz` vs `950 MHz`）

- **模型路径**：`/usr/share/model/RK3576/mobilenet_v1.rknn`
- **模型 SHA-256**：`bc66943ea85ec0dd8a04da22c4276bfc8a4c6fe24f5ea8be7a1e5c3c22c8259d`
- **输入 / 输出**：`input [1, 224, 224, 3] UInt8` → `MobilenetV1/Predictions/Reshape_1 [1, 1001] Float32`

复现命令：

```bash
./build/release/edgeflow bench rknn \
  --model /usr/share/model/RK3576/mobilenet_v1.rknn \
  --input /usr/share/model/dog_224x224.jpg \
  --core-mask auto \
  --warmup 20 \
  --runs 10000 \
  --output ./benchmarks/local-mobilenet.json
```

### 3.1 实测性能与稳定性对比

| 指标 | `300 MHz`（低频基线） | `950 MHz`（满频基线） | 对比变化 |
|---|---:|---:|---:|
| 模型加载耗时 (`model_load_ms`) | `95.93 ms` | `96.37 ms` | 基本一致 |
| 总墙钟耗时 (`total_wall_ms`, 10,000 次) | `53,178.48 ms` | `30,227.66 ms` | **-43.2%** |
| Min (ms) | `4.593` | `2.338` | -49.1% |
| Mean (ms) | `5.315` | `3.021` | -43.2% |
| **P50 (ms)** | **`5.192`** | **`2.848`** | **-45.1% (1.82× 提速)** |
| P95 (ms) | `6.104` | `3.872` | -36.6% |
| **P99 (ms)** | **`6.224`** | **`4.008`** | **-35.6%** |
| Max (ms) | `11.288` | `10.242` | 偶发系统调度尖峰 |
| **墙钟吞吐 (`wall_throughput_fps`)** | **`188.05 FPS`** | **`330.82 FPS`** | **+75.9%** |
| 延迟估算吞吐 (`latency.throughput_fps`) | `188.14 FPS` | `331.05 FPS` | 与墙钟误差 `< 0.1%` |
| 进程 `VmRSS`（前 → 后 / Delta） | `15,432 → 15,432 KiB` (`0`) | `15,424 → 15,424 KiB` (`0`) | **零内存增长** |
| 进程 `VmHWM` 峰值 | `18,636 KiB` (`18.2 MiB`) | `18,628 KiB` (`18.2 MiB`) | 稳定可控 |
| 打开文件描述符 `open_fds`（前 → 后 / Delta） | `13 → 13` (`0`) | `13 → 13` (`0`) | **零 FD 泄漏** |
| NPU 温度（前 → 中 → 后） | `38.8 → 42.5 → 43.5 °C` | `38.8 → 45.3 → 46.2 °C` | 温控宽松，无降频 |
| SoC 温度（前 → 中 → 后） | `39.8 → 42.5 → 42.5 °C` | `38.8 → 44.4 → 45.3 °C` | 温控宽松 |

### 3.2 关键分析
1. **长稳零泄漏达标**：两组 10,000 次连续推理（累计 20,000 次）均无异常中断，`vm_rss_delta_kib == 0`、`open_fds_delta == 0`，证明 `RknnContext` 的 `OutputReleaseGuard` RAII 释放路径与 `Tensor` 内存管理在长周期压力下稳定可靠。
2. **频率与固定开销比例**：NPU 频率从 `300 MHz` 提高到 `950 MHz`（`3.17×`），吞吐提升 `1.76×`（`188 → 331 FPS`），未呈严格线性说明小模型单帧耗时中，用户态输入/输出拷贝与驱动 ioctl 往返已占可观比例，后续 P2 阶段通过 **DMA-BUF 零拷贝（`rknn_set_io_mem`）** 仍有明显优化空间。
3. **压测框架开销极低**：`wall_throughput_fps` 与 `latency.throughput_fps` 偏差仅约 `0.05% ~ 0.07%`，中点采集 sysfs 遥测与外层统计循环几乎不污染延迟数据。

---

## 4. YOLOv8n 多输出检测模型兼容性与基准验证

### 4.1 模型属性与运行时兼容性
- **模型路径**：`./models/yolov8n.rknn`（适配 RK3576 + `librknnrt.so 2.0.0b0` 的 9 分支 INT8 量化模型，大二进制文件已通过 `.gitignore` 排除出 Git）
- **模型 SHA-256**：`d11a916b23b962c270d0b0fe7d9acd74e9e955dd9c01909e40adf5561f0d9840`
- **输入张量**：`images`，`[1, 640, 640, 3]` `NHWC`，原生 `INT8`（`zp=-128, scale=0.00392157`），应用层输入 `UInt8` RGB
- **输出张量（9 分支 NCHW，原生 `INT8`）**：按 `80×80 / 40×40 / 20×20` 三个检测尺度各输出 3 个分支——DFL 回归框 `[1, 64, H, W]`、80 类置信度 `[1, 80, H, W]`、`score_sum` 辅助预筛 `[1, 1, H, W]`，合计 **`1,218,000` 个元素**（按 `Float32` 计每帧约 **`4.65 MiB`**）。

### 4.2 端到端检测精度验证（`models/bus.jpg`）
运行命令（`--task auto` 自动识别 9 分支检测模型）：

```bash
./build/release/edgeflow infer --model ./models/yolov8n.rknn --input ./models/bus.jpg
# 可视化画框验证（使用板端自带 Cairo + GdkPixbuf，零额外依赖）
python3 ./scripts/draw_detections.py \
  --model ./models/yolov8n.rknn \
  --input ./models/bus.jpg \
  --output ./models/bus_det.jpg
```

在默认阈值（`--conf-thres 0.25 --iou-thres 0.45`）下稳定检出 5 个目标，且通过 `scripts/draw_detections.py` 回画到原图目视核验，检测框与公交车及 4 名行人像素级贴合：

```text
---- Detections (5) ----
0.863941 - person (id=0) [211.3, 241.6, 282.9, 507.3]
0.856193 - person (id=0) [109.5, 235.8, 225.3, 536.5]
0.856193 - bus (id=5) [100.0, 136.6, 552.1, 456.0]
0.848444 - person (id=0) [476.7, 223.4, 560.2, 521.4]
0.280362 - person (id=0) [80.3, 326.6, 116.2, 513.8]
```

同时回归确认 MobileNetV1 单输出 2D 分类模型（`dog_224x224.jpg`）在 `--task auto` 下仍自动路由至 `Top-5` 分类模式，输出与 `v0.1.0` 基线完全一致。

### 4.3 `core_mask = auto` vs `core_mask = 0_1` 实测对比（200 轮）

复现命令：

```bash
./build/release/edgeflow bench rknn \
  --model ./models/yolov8n.rknn \
  --input ./models/bus.jpg \
  --core-mask auto --warmup 20 --runs 200 \
  --output ./benchmarks/b2_yolov8n_200_auto.json

./build/release/edgeflow bench rknn \
  --model ./models/yolov8n.rknn \
  --input ./models/bus.jpg \
  --core-mask 0_1 --warmup 20 --runs 200 \
  --output ./benchmarks/b2_yolov8n_200_core01.json
```

| 指标 | `core_mask = auto` | `core_mask = 0_1` | 备注 |
|---|---:|---:|---|
| 模型加载耗时 (`model_load_ms`) | `109.05 ms` | `116.82 ms` | 含全量内存读取与 SHA-256 计算 |
| 总墙钟耗时 (`total_wall_ms`, 200 次) | `9,193.10 ms` | `8,947.90 ms` | -2.7% |
| Min (ms) | `35.768` | `35.080` | - |
| Mean (ms) | `45.949` | `44.727` | -2.7% |
| **P50 (ms)** | **`44.593`** | **`42.986`** | **-3.6%** |
| P95 (ms) | `59.120` | `56.438` | -4.5% |
| **P99 (ms)** | **`61.339`** | **`59.404`** | **-3.2%** |
| Max (ms) | `61.739` | `61.336` | - |
| **墙钟吞吐 (`wall_throughput_fps`)** | **`21.76 FPS`** | **`22.35 FPS`** | **+2.7%** |
| NPU 频率（前 / 中 / 后） | `300 / 300 / 300 MHz` | `300 / 300 / 300 MHz` | `rknpu_ondemand` 未升频 |
| NPU 温度（前 → 后） | `37.9 → 40.7 °C` | `40.7 → 40.7 °C` | 温升轻微 |
| 进程 `VmRSS` / `VmHWM` / Delta | `31,440 / 31,440 KiB` (`0`) | `31,440 / 31,440 KiB` (`0`) | **零内存增长**（~30.7 MiB） |
| `open_fds` / Delta | `26` (`0`) | `26` (`0`) | **零 FD 泄漏** |

### 4.4 性能瓶颈定位与后续 P2/P3 优化方向
YOLOv8n 当前实测 P50 约 `43 ~ 45 ms`，且单上下文双核 `0_1` 仅提升 `3.6%`，由实测数据可明确归因于以下三点：
1. **NPU 停留在最低频 `300 MHz`**：在默认 `rknpu_ondemand` 策略下，单帧里 CPU 侧工作占比偏高导致 NPU 占空比不足，未触发升频至 `950 MHz`（超过 3 倍频差）。
2. **大输出反量化与重复拷贝开销（当前最大瓶颈）**：YOLOv8n 的 9 个输出共 `1,218,000` 个元素（是 MobileNetV1 的 **1,200 倍**）。当前 `RknnContext` 固定使用 `want_float = 1` + `is_prealloc = 0`，每帧都会在 CPU 上反量化生成约 **4.65 MiB** 的 `Float32` 缓冲，随后 `Tensor::FromBytes` 再分配并 `memcpy` 一次，且每轮循环释放重建。
3. **单上下文双核协同收益有限**：对轻量级 `yolov8n`，单上下文切分到双核（`0_1`）受限于算子同步与 CPU 拷贝占比，收益有限；高吞吐场景应采用 **P3 双上下文各绑单核（`CORE_0` + `CORE_1`）并行流水线**。

> **P2 / P3 优化清单**：
> - P2：支持 `want_float = 0` 原生量化输出（在检测后处理中先按量化 `score_sum` / 置信度阈值过滤，仅对命中的极少数网格反量化），并引入输出缓冲复用与 **DMA-BUF + `rknn_set_io_mem` 零拷贝**；
> - P2：接入 `librga` IM2D 硬件缩放与色彩空间转换，打破输入图分辨率必须与模型严格一致的限制；
> - P3：双上下文分别绑定 `CORE_0` / `CORE_1`，对比单上下文 `0_1` 与双上下文并发的吞吐与 P99 延迟曲线。

---

## 5. 自动化测试与故障注入验收

在 `Release` 预设下执行全量 `ctest --preset release`，**5/5 测试套件 100% 通过**：

| 测试套件 | 验证覆盖内容 | 结果 |
|---|---|---|
| `edgeflow_version` | CLI 版本与构建标识输出 | Passed |
| `edgeflow_unit_tests` | `Status`、设备探针 JSON、JPEG 解码、Top-K、分位延迟统计、`Tensor` 分配校验、`MockBackend` 多输出与强异常保证、FIPS 180-4 SHA-256、`ProcessProbe` `/proc/self` 采样与 `pipe` 双句柄精确差值、`RunBenchmark` JSON 报告、`ComputeIoU` / `NonMaxSuppression` / `DecodeYoloV8`（6/9 分支 DFL 与单输出布局） | Passed |
| `edgeflow_cli_tests` | 全部子命令帮助、非法/重复参数拦截（`--sha256`、`--task`、`--conf-thres`、`--iou-thres`、`bench rknn`）、板端 `mobilenet_v1` 分类兼容与 `yolov8n + bus.jpg` 检测端到端回归 | Passed |
| `edgeflow_fault_injection_tests` | 连续 100 轮加载故障风暴（不存在文件、目录路径、空文件、损坏魔数模型触发 `rknn_init` 失败、非法/篡改 SHA-256）+ 100 轮运行时故障风暴（错误尺寸、空张量、输入输出自别名、中途失败后 `Reset` 重载），断言全程无崩溃、无 double-free、**`open_fds_delta == 0`** | Passed |
| `edgeflow_rknn_tests` | RK3576 真实硬件上下文加载、张量属性查询、SHA-256 校验、推理执行与 `core_mask` 切换 | Passed |

---

## 6. P1（`v0.2.0`）验收结论

- [x] `Tensor`、`ModelConfig`、`IInferenceBackend` 统一抽象落地，`RknnBackend` 与无硬件 `MockBackend` 双实现通过离线/板端测试。
- [x] 模型加载单次读盘 SHA-256 完整性校验、进程 `VmRSS / VmHWM / open_fds` 泄漏探针落地。
- [x] `edgeflow bench rknn` 产出标准 JSON 压测报告，完成 RK3576 连续 **10,000 次**推理验证（`300 MHz` / `950 MHz`），零内存增长、零句柄泄漏。
- [x] 完成 `librknnrt.so 2.0.0b0` 对 `yolov8n.rknn` 多输出检测模型的兼容性验证，实现 DFL 边框解码、NMS 后处理、`infer --task` 自动识别与可视化画框脚本。
- [x] 故障注入与 5 套 CTest 全量通过，具备发布 `v0.2.0` 与切入 P2（RGA 预处理 + BufferPool + DMA-BUF 零拷贝）的条件。
