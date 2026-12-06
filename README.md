# EdgeFlow

面向 Rockchip RK3576 等嵌入式 Linux 边缘设备的轻量级 C++17 AI 推理运行时与诊断工具（当前版本：`v0.2.0`）。

## 核心特性（v0.2.0）

- **板端健康诊断 (`doctor`)**：探测内存、NPU/RGA/MPP/DMA-BUF 设备节点读写权限、温区温度、NPU 频率与模型可读性，输出标准 JSON。
- **统一推理抽象 (`IInferenceBackend` / `Tensor`)**：解耦通用张量、模型配置与后端能力，提供真实 `RknnBackend`（RAII 封装 `rknn_context`，SDK 头文件严格 `PRIVATE` 隔离）与无硬件可测的 `MockBackend`，原生支持多输出模型与 NPU 绑核（`core_mask`）。
- **模型完整性与资源泄漏监控**：支持单次读盘的零 TOCTOU 模型 SHA-256 校验（`--sha256`），内置 Linux `/proc/self` 进程 `VmRSS` / `VmHWM` / `open_fds` 泄漏探针。
- **分类与目标检测推理 (`infer`)**：支持 `--task <auto|classify|detect>` 自动识别图像分类（Top-K）与 YOLOv8 目标检测（兼容 Rockchip 6/9 分支 DFL 与原生单输出布局 + NMS），并提供无头可视化画框脚本 [`scripts/draw_detections.py`](scripts/draw_detections.py)。
- **硬件性能与长稳压测 (`bench rknn`)**：支持合成张量或真实图像输入、预热与万次长稳压测、NPU `core_mask` 切换，输出包含 P50/P95/P99、墙钟吞吐、RSS/FD 差值与温频遥测的标准 JSON 报告。
- **跨平台可测性与故障注入**：支持 `-DEDGEFLOW_WITH_RKNN=OFF` 脱离硬件在任意主机编译运行离线单测与故障注入测试。

## 目录结构

```text
edgeflow/
├── apps/                 # CLI 入口 (edgeflow: version / doctor / infer / bench)
├── benchmarks/           # RK3576 归档 JSON 压测基线
├── configs/              # 板端环境基线快照 (device-report.json)
├── docs/                 # 基线与性能验收文档 (01-baseline.md / 02-rknn-benchmark.md)
├── include/edgeflow/     # 公共头文件 (core / backend / postprocess / metrics)
├── scripts/              # 设备盘点与检测结果画框脚本 (draw_detections.py)
├── src/                  # 模块实现 (core / backend/{rknn,mock} / postprocess / telemetry)
├── tests/                # 自动化测试 (unit / fault_injection / hardware / integration)
└── third_party/rknn/     # 锁定的 RKNN C API 头文件 (2.0.0b0)
```

## 环境依赖

- Linux（AArch64 板端或 x86_64 主机）
- CMake >= 3.20，Ninja，支持 C++17 的编译器（GCC 13+ / Clang）
- `libjpeg` 开发库（Ubuntu：`libjpeg-dev`）
- 板端启用 RKNN 时需系统预装 `/lib/librknnrt.so`（`2.0.0b0`）
- 检测结果画框脚本可选依赖：系统自带 `python3-cairo` + `GdkPixbuf`（或 `Pillow`）

## 快速构建与测试

### 1. 板端构建（默认启用 RKNN）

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

### 2. 无硬件环境构建（关闭 RKNN）

```bash
cmake -S . -B build/norknn -G Ninja -DCMAKE_BUILD_TYPE=Debug -DEDGEFLOW_WITH_RKNN=OFF
cmake --build build/norknn
ctest --test-dir build/norknn --output-on-failure
```

## CLI 使用示例

```bash
# 查看版本、Git 提交与后端开关
./build/release/edgeflow version

# 输出板端设备与环境 JSON 诊断报告
./build/release/edgeflow doctor

# 图像分类推理（--task auto 自动识别单输出 2D 分类模型，带 SHA-256 校验与 100 次统计）
./build/release/edgeflow infer \
  --model /usr/share/model/RK3576/mobilenet_v1.rknn \
  --input /usr/share/model/dog_224x224.jpg \
  --warmup 10 --runs 100 --topk 5

# YOLOv8 目标检测推理（--task auto 自动识别 6/9 分支或单输出 3D 检测模型）
./build/release/edgeflow infer \
  --model ./models/yolov8n.rknn \
  --input ./models/bus.jpg \
  --conf-thres 0.25 --iou-thres 0.45

# 一键将 YOLOv8 检测框画回原图保存
python3 ./scripts/draw_detections.py \
  --model ./models/yolov8n.rknn \
  --input ./models/bus.jpg \
  --output ./models/bus_det.jpg

# RKNN 硬件压测（10,000 次长稳测试并导出 JSON 报告）
./build/release/edgeflow bench rknn \
  --model /usr/share/model/RK3576/mobilenet_v1.rknn \
  --input /usr/share/model/dog_224x224.jpg \
  --core-mask auto --warmup 20 --runs 10000 \
  --output ./benchmarks/local-mobilenet.json
```

## 退出码约定

| 退出码 | 含义 |
|---:|---|
| `0` | 执行成功（`doctor` 关键设备与模型检查通过） |
| `1` | 设备不可访问、模型缺失/损坏/SHA-256 不匹配或推理/压测失败 |
| `2` | 命令行参数错误 |

## 性能基线与文档

- [01 - RK3576 硬件与 MobileNetV1 推理基线（v0.1.0）](docs/01-baseline.md)
- [02 - RK3576 RKNN 压测基线与 P1 验收报告（v0.2.0）](docs/02-rknn-benchmark.md)
- [03 - EdgeFlow 与原生 RKNN C API 公平性能对比报告](docs/03-native-vs-edgeflow.md)
