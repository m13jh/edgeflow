# EdgeFlow

面向 Rockchip RK3576 等嵌入式 Linux 边缘设备的轻量级 C++17 AI 推理运行时与诊断工具（当前版本：`v0.4.0`）。

## 核心特性（v0.4.0）

- **纯 YAML 配置驱动与静态校验 (`validate`)**：CLI 统一收敛为 `version` / `doctor` / `validate` / `infer` / `bench`，支持键白名单拼写检查、严格类型/范围校验与跨字段冲突拦截，内置 6 份开箱可用的 YAML 预设配置。
- **异步并发调度器与双核 NPU 池 (`InferenceScheduler` / `BoundedQueue`)**：实现单调不可逆请求状态机、4 级优先级有界 MPMC 队列与 4 种背压策略（`block` / `reject` / `drop_oldest` / `drop_newest`）、`CancelToken` 排队期实时取消/过期淘汰、Watchdog + `RknnCircuitBreaker` 双层熔断、优雅退出（`Drain` / `CancelQueued`）与 `RknnBackend::CreatePool`（`rknn_dup_context` 共享权重 / `dual_init`）。
- **RKNN `2.5.0` 隔离运行时与 ARM NEON 输出零拷贝**：默认优先链接 `third_party/rknn/lib/<arch>/librknnrt.so`（`2.5.0`，RUNPATH 隔离、不覆盖系统库），支持原生 `INT8 NC1HWC2` 输出预绑定（`--bind-native-outputs` / `model.bind_native_outputs: true`）与 ARM64 NEON 16×16 字节转置还原 `NCHW`，RK3576 上 4 Worker 双核并发 YOLOv8n 达 **`178.25 FPS`**。
- **板端健康诊断 (`doctor`)**：探测内存、NPU/RGA/MPP/DMA-BUF 设备节点读写权限、温区温度、NPU 频率与模型可读性，输出标准 JSON。
- **统一推理抽象 (`IInferenceBackend` / `Tensor`)**：解耦通用张量、模型配置与后端能力，提供真实 `RknnBackend`（RAII 封装 `rknn_context` 与 `PrimaryHandle` 销毁顺序保障，SDK 头文件严格 `PRIVATE` 隔离）与无硬件可测的 `MockBackend`，原生支持多输出模型、`is_prealloc = 1` 输出原地复用、原生量化输出（`output_mode: native` / `want_float = 0`）与 NPU 绑核（`core_mask` / `core_masks`）。
- **RGA 硬件预处理与 CPU 回退 (`IPreprocessor`)**：支持 `RGB888 / BGR888 / RGBA8888 / NV12` 与 `Stretch / Letterbox` 缩放及原图检测框精确反算；基于 `librga` IM2D 加速（`1080p NV12 -> 640×640` 加速约 `5–7×`），不满足对齐/缩放硬件约束时按策略自动回退 `CpuPreprocessor` 或显式拒绝。
- **有界缓冲池与 DMA-BUF 零拷贝**：实现 `ScopedFd`、`/dev/dma_heap/system` 分配器（`mmap` + `DMA_BUF_IOCTL_SYNC`）与线程安全有界 `BufferPool`；支持 RGA 直写 DMA-BUF `Tensor` 并经 `rknn_create_mem_from_fd` + `rknn_set_io_mem` 零拷贝送入 NPU（`model.zero_copy: true`）。
- **模型完整性与资源泄漏监控**：支持单次读盘的零 TOCTOU 模型 SHA-256 校验（`model.sha256`），内置 Linux `/proc/self` 进程 `VmRSS` / `VmHWM` / `open_fds` 与 CPU 占比探针。
- **分类与目标检测推理 (`infer`)**：支持 `postprocess.task`（`auto` / `classify` / `detect`）自动识别图像分类（Top-K）与 YOLOv8 目标检测（兼容 Rockchip 6/9 分支 DFL 与原生单输出布局 + INT8 域阈值预筛 + NMS），支持任意分辨率输入并附带无头可视化画框脚本 [`scripts/draw_detections.py`](scripts/draw_detections.py)。
- **全链路压测与背压评估 (`bench`)**：按 YAML 中 `bench.target` 统一分发 `rknn`（单上下文万次长稳）、`preprocess`（CPU vs RGA 延迟与像素误差 MAE / Max Diff）与 `scheduler`（多路并发持续吞吐、三段式 Burst 洪峰、Goodput、突发恢复耗时与优先级隔离），输出自包含环境快照的 JSON 报告。
- **跨平台可测性与故障注入**：支持 `-DEDGEFLOW_WITH_RKNN=OFF -DEDGEFLOW_WITH_RGA=OFF` 脱离硬件在任意主机编译运行离线单测、调度器故障注入（含真实 `SIGTERM` 优雅退出）与 Mock 压测。

## 目录结构

```text
edgeflow/
├── apps/                 # CLI 入口 (edgeflow: version / doctor / validate / infer / bench)
├── benchmarks/           # RK3576 归档 JSON 压测基线与对照程序 (native_rknn_bench / step5_ab / worker_scaling_bench)
├── configs/              # YAML 预设配置文件 (infer / bench) 与板端环境基线快照
├── docs/                 # 配置使用指南、性能报告、并发探针复盘与调度器验收文档
├── include/edgeflow/     # 公共头文件 (core / backend / preprocess / postprocess / scheduler / metrics)
├── scripts/              # 设备盘点、基准对比与检测结果画框脚本 (draw_detections.py)
├── src/                  # 模块实现 (core / backend/{rknn,mock} / preprocess/{cpu,rga} / postprocess / scheduler / telemetry)
├── tests/                # 自动化测试 (unit / fault_injection / hardware / integration)
└── third_party/rknn/     # 锁定的 RKNN C API 头文件 (v2.5.0) 与本地隔离运行时库目录
```

## 环境依赖

- Linux（AArch64 板端或 x86_64 主机）
- CMake >= 3.20，Ninja，支持 C++17 的编译器（GCC 13+ / Clang）
- `libjpeg` 与 `yaml-cpp` 开发库（Ubuntu：`libjpeg-dev libyaml-cpp-dev`）
- 板端启用 RKNN 时：默认（`EDGEFLOW_USE_BUNDLED_RKNN=ON`）优先链接 `third_party/rknn/lib/<arch>/librknnrt.so`（`2.5.0`，RUNPATH 隔离、不触碰系统库）；缺失或关闭该开关时回退系统预装 `/usr/lib/librknnrt.so`（`2.0.0b0`）
- 板端启用 RGA 时需系统预装 `librga` 与 `/usr/include/rga/im2d.h`（`1.10.1`）
- 检测结果画框脚本可选依赖：系统自带 `python3-cairo` + `GdkPixbuf`（或 `Pillow`）

## 快速构建与测试

### 1. 板端构建（默认启用 RKNN + RGA）

```bash
# Release 构建与全量测试（测性能请使用 Release）
cmake --preset release
cmake --build --preset release
ctest --preset release

# Debug 构建与测试
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

### 2. 无硬件环境构建（关闭 RKNN 与 RGA）

```bash
cmake -S . -B build/offline -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DEDGEFLOW_WITH_RKNN=OFF -DEDGEFLOW_WITH_RGA=OFF
cmake --build build/offline
ctest --test-dir build/offline --output-on-failure
```

## CLI 使用示例

EdgeFlow 采用纯 YAML 配置驱动，命令行仅保留 5 个子命令（`version` / `doctor` / `validate` / `infer` / `bench`），完整字段说明与编写示例见 [YAML 配置与 CLI 使用指南](docs/config-reference.md)。

```bash
# 查看版本、Git 提交与后端开关
./build/release/edgeflow version

# 离线静态校验 YAML 配置（检查语法、拼写、范围与跨字段约束）
./build/release/edgeflow validate -c configs/infer_yolov8n.yaml

# 输出板端设备与环境 JSON 诊断报告（可选 -c 检查指定配置中的模型）
./build/release/edgeflow doctor
./build/release/edgeflow doctor -c configs/infer_yolov8n.yaml

# 图像分类推理（MobileNetV1）
./build/release/edgeflow infer -c configs/infer_mobilenet.yaml

# YOLOv8 目标检测推理（RGA Letterbox + DMA-BUF 零拷贝 + 原生 INT8 输出）
./build/release/edgeflow infer -c configs/infer_yolov8n.yaml

# 一键将 YOLOv8 检测框画回原图保存
python3 ./scripts/draw_detections.py \
  --config ./configs/infer_yolov8n.yaml \
  --input  ./models/bus.jpg \
  --output ./models/bus_det.jpg

# CPU vs RGA 预处理压测（1080p NV12 DMA-BUF -> 640x640 Letterbox）
./build/release/edgeflow bench -c configs/bench_preprocess_1080p_nv12.yaml

# RKNN 单上下文万次长稳压测
./build/release/edgeflow bench -c configs/bench_rknn_mobilenet.yaml

# RK3576 双核并发调度压测（持续吞吐 / 三段式 Burst 洪峰）
./build/release/edgeflow bench -c configs/bench_scheduler_b5_4w.yaml
./build/release/edgeflow bench -c configs/bench_scheduler_burst.yaml
```

## 退出码约定

| 退出码 | 含义 |
|---:|---|
| `0` | 执行成功（`validate` 通过、`doctor` 关键设备与模型检查通过） |
| `1` | 配置文件/模型/输入缺失、后端编译开关未启用、设备不可访问或推理/压测失败 |
| `2` | 命令行参数错误、YAML 语法错误或配置字段/约束校验失败 |

## 性能基线与文档

- [YAML 配置与 CLI 使用指南（参数全表与编写示例）](docs/config-reference.md)
- [01 - RK3576 硬件与 MobileNetV1 推理基线（v0.1.0）](docs/01-baseline.md)
- [02 - RK3576 RKNN 压测基线与 P1 验收报告（v0.2.0）](docs/02-rknn-benchmark.md)
- [03 - EdgeFlow 与原生 RKNN C API 公平性能对比报告](docs/03-native-vs-edgeflow.md)
- [04 - RK3576 RGA 硬件预处理与 DMA-BUF 零拷贝性能报告（v0.3.0）](docs/04-rga-dmabuf-benchmark.md)
- [05 - RK3576 双核 NPU / RGA 并发探针与内核崩溃事故复盘（P3 Step 0）](docs/05-rk3576-concurrency-probe.md)
- [08 - RK3576 多路并发调度器设计与验收（v0.4.0）](docs/08-rk3576-scheduler.md)
- [09 - P3 双核 NPU 吞吐与背压压测报告（v0.4.0）](docs/09-p3-dual-npu-backpressure-benchmark.md)
