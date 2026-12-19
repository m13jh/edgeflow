# EdgeFlow YAML 配置与 CLI 使用指南

EdgeFlow 采用**纯 YAML 配置驱动**的命令行模式，所有推理、预处理、调度与压测参数统一写在配置文件中，命令行只负责选择子命令并传入 `-c <config.yaml>`。

---

## 1. CLI 子命令与退出码

### 子命令一览

| 命令 | 说明 |
| --- | --- |
| `edgeflow version` | 查看版本、Git 提交、构建类型、目标架构与 `RKNN` / `RGA` 编译开关 |
| `edgeflow doctor [-c <yaml>]` | 输出设备节点、内存、温度、频率与模型可读性 JSON 报告；省略 `-c` 检查默认模型，传入 `-c` 检查配置中的 `model.path` |
| `edgeflow validate -c <yaml>` | 离线静态校验 YAML 语法、字段拼写、数值范围和跨字段约束，不打开硬件和模型文件 |
| `edgeflow infer -c <yaml>` | 运行单图分类或目标检测推理（要求配置包含 `infer:` 段） |
| `edgeflow bench -c <yaml>` | 运行基准测试，按配置内 `bench.target` 自动分发到 `rknn` / `preprocess` / `scheduler` |

`-c` 支持以下三种写法（各子命令同样支持 `-h` / `--help`）：

```bash
./build/release/edgeflow validate -c configs/infer_yolov8n.yaml
./build/release/edgeflow validate --config configs/infer_yolov8n.yaml
./build/release/edgeflow validate --config=configs/infer_yolov8n.yaml
```

### 退出码约定

| 退出码 | 含义 |
| ---: | --- |
| `0` | 执行成功（`validate` 通过、`doctor` 关键设备与模型健康、推理/压测正常完成） |
| `1` | 配置文件或模型/输入文件不存在、IO 错误、后端编译开关未启用（`RKNN=OFF`/`RGA=OFF`）、设备不可访问或运行失败 |
| `2` | CLI 参数错误、YAML 语法错误、未知字段（拼写错误）、类型/范围错误或跨字段约束冲突 |

---

## 2. 内置预设配置

仓库 `configs/` 目录下已提供 6 份开箱可用的配置模板，可直接校验、运行或复制修改：

| 预设文件 | 场景 | 用途 |
| --- | --- | --- |
| [`configs/infer_mobilenet.yaml`](../configs/infer_mobilenet.yaml) | `infer` | MobileNetV1 图像分类推理（`stretch` + `float`） |
| [`configs/infer_yolov8n.yaml`](../configs/infer_yolov8n.yaml) | `infer` | YOLOv8n 目标检测（RGA Letterbox + DMA-BUF 零拷贝 + 原生 INT8） |
| [`configs/bench_rknn_mobilenet.yaml`](../configs/bench_rknn_mobilenet.yaml) | `bench/rknn` | RKNN 单上下文万次长稳延迟压测 |
| [`configs/bench_preprocess_1080p_nv12.yaml`](../configs/bench_preprocess_1080p_nv12.yaml) | `bench/preprocess` | `1920x1080 NV12 DMA-BUF -> 640x640` CPU vs RGA 对照压测 |
| [`configs/bench_scheduler_b5_4w.yaml`](../configs/bench_scheduler_b5_4w.yaml) | `bench/scheduler` | RK3576 双核 4 Worker 持续吞吐压测（`dup` + `zero_copy` + `bind_native_outputs`） |
| [`configs/bench_scheduler_burst.yaml`](../configs/bench_scheduler_burst.yaml) | `bench/scheduler` | 三段式 Burst 洪峰背压（`drop_oldest`）+ `deadline_ms` + 高优隔离压测 |

推荐先用 `validate` 检查，再运行实际任务：

```bash
./build/release/edgeflow validate -c configs/infer_yolov8n.yaml
./build/release/edgeflow infer    -c configs/infer_yolov8n.yaml
./build/release/edgeflow bench    -c configs/bench_scheduler_b5_4w.yaml
```

配合可视化画框脚本（可直接传 YAML 配置）：

```bash
python3 ./scripts/draw_detections.py \
  --config ./configs/infer_yolov8n.yaml \
  --input  ./models/bus.jpg \
  --output ./models/bus_det.jpg
```

---

## 3. YAML 基本规则与场景识别

### 3.1 顶层结构

一个 EdgeFlow 配置文件最大允许 `1 MiB`，顶层只允许以下 7 个键：

```yaml
version: 1      # 必填, 固定为 1
model: ...      # 模型与推理后端参数
preprocess: ... # 预处理、源图与目标图参数
postprocess: ...# 分类 / 检测后处理参数
scheduler: ...  # 多 Worker 调度器与背压参数
infer: ...      # 单图推理参数 (与 bench 互斥)
bench: ...      # 基准压测参数 (与 infer 互斥)
```

EdgeFlow 根据顶层段自动判定场景：

- 写了 `infer:` 段 -> 识别为 **`infer`**
- 写了 `bench:` 段 -> 按 `bench.target` 识别为 **`bench/rknn`**、**`bench/preprocess`** 或 **`bench/scheduler`**
- `infer:` 和 `bench:` 都没写 -> 识别为 **`doctor`**（仅检查设备和 `model.path`）

### 3.2 语法与类型注意事项

- **未知字段直接报错**：任何节中拼错字段名（如把 `conf_threshold` 写成 `conf_thres`）都会按 `文件:行号: 字段名: unknown field` 报错并返回退出码 `2`。
- **布尔值不要加引号**：必须写 `true` 或 `false`，不接受 `"true"`、`yes`、`no`、`1`。
- **数字不要加引号**：整数和浮点数必须写纯数字（如 `runs: 100`、`conf_threshold: 0.25`），不接受 `"100"`、`.nan`、`.inf`，无符号整数字段不接受负数或前导 `+`。
- **`core_mask` 兼容数字与字符串**：写 `core_mask: 0` 或 `core_mask: "0"` 均可；在列表里推荐统一加引号，如 `core_masks: ["0", "1"]`。
- **路径相对目录**：配置文件中的相对路径（如 `./models/yolov8n.rknn`）相对当前执行命令的工作目录解析。

---

## 4. 全量参数参考

### 4.1 `model` 段

| 参数 | 类型 | 允许值 / 范围 | 默认值 | 适用场景 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `model.path` | string | 文件路径；省略或 `""` 使用默认值 | `/usr/share/model/RK3576/mobilenet_v1.rknn`（`mock` 模式为空 `""`） | `doctor`, `infer`, `bench/rknn`, `bench/scheduler` | RKNN 模型路径 |
| `model.sha256` | string | 64 位十六进制（不区分大小写）；省略或 `""` 跳过 | `""` | `infer`, `bench/rknn`, `bench/scheduler` | 模型完整性校验（单次读盘防 TOCTOU） |
| `model.backend` | enum | `rknn` \| `mock` | `infer` / `bench/rknn` 为 `rknn`；`bench/scheduler` 在启用 RKNN 时默认 `rknn`，否则 `mock` | `infer`, `bench/rknn`, `bench/scheduler` | `infer` 与 `bench/rknn` 仅允许 `rknn`；`mock` 用于无硬件调度压测 |
| `model.core_mask` | enum | `auto` \| `0` \| `1` \| `0_1` | `auto` | `bench/rknn` | 单上下文 NPU 绑核；多 Worker 场景使用 `scheduler.core_masks` |
| `model.output_mode` | enum | `float` \| `native` | `infer` 默认 `float`；`bench/scheduler` 默认 `native` | `infer`, `bench/scheduler` | `float` 输出 FP32；`native` 保留模型原生量化输出（更快） |
| `model.zero_copy` | bool | `true` \| `false` | `false` | `infer`, `bench/scheduler` | 开启 RGA 直写 DMA-BUF 并零拷贝送入 NPU |
| `model.bind_native_outputs` | bool | `true` \| `false` | `false` | `bench/scheduler` | 预绑定 RKNN 原生输出 DMA-BUF 零拷贝（需同时开启 `rknn` + `native` + `zero_copy`） |
| `model.run_timeout_ms` | uint64 | `[0, 600000]`（ms） | `5000` | `bench/scheduler` | 单次 NPU 执行超时时间；`0` 表示不设超时 |

### 4.2 `preprocess` 段

| 参数 | 类型 | 允许值 / 范围 | 默认值 | 适用场景 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `preprocess.backend` | enum | `auto` \| `rga` \| `cpu` | `infer` 默认 `auto`；`bench/scheduler` 在非 mock 且可用 RGA（或要求 `zero_copy`/`dmabuf`）时默认 `rga`，否则 `cpu` | `infer`, `bench/scheduler` | `auto` 优先使用 RGA，不满足硬件条件时回退 CPU（`zero_copy=true` 时禁止回退） |
| `preprocess.resize` | enum | `auto` \| `stretch` \| `letterbox` | `infer` / `bench/scheduler` 默认 `auto`；`bench/preprocess` 默认 `letterbox`（仅允许 `stretch` \| `letterbox`） | `infer`, `bench/preprocess`, `bench/scheduler` | `auto` 按任务自动选择：分类 `stretch`，检测 `letterbox` |
| `preprocess.src.width` | uint32 | `[2, 8192]` | `1920` | `bench/preprocess`, `bench/scheduler` | 合成源图宽度（`nv12` 必须为偶数） |
| `preprocess.src.height` | uint32 | `[2, 8192]` | `1080` | `bench/preprocess`, `bench/scheduler` | 合成源图高度（`nv12` 必须为偶数） |
| `preprocess.src.format` | enum | `rgb888` \| `bgr888` \| `rgba8888` \| `nv12` | `bench/preprocess` 默认 `rgb888`；`bench/scheduler` 默认 `nv12` | `bench/preprocess`, `bench/scheduler` | 合成源图像素格式 |
| `preprocess.src.memory` | enum | `host` \| `dmabuf` | `bench/preprocess` 默认 `host`；`bench/scheduler` 在非 mock + RGA 启用且非 CPU 预处理时默认 `dmabuf`，否则 `host` | `bench/preprocess`, `bench/scheduler` | 源帧内存类型；`dmabuf` 必须配合 RGA 使用 |
| `preprocess.dst.width` | uint32 | `[2, 8192]` | `640` | `bench/preprocess` | 预处理目标宽度（`infer` 和 `scheduler` 自动从模型输入张量获取） |
| `preprocess.dst.height` | uint32 | `[2, 8192]` | `640` | `bench/preprocess` | 预处理目标高度 |
| `preprocess.dst.format` | enum | `rgb888` \| `bgr888` | `rgb888` | `bench/preprocess` | 预处理目标像素格式 |

### 4.3 `postprocess` 段

| 参数 | 类型 | 允许值 / 范围 | 默认值 | 适用场景 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `postprocess.task` | enum | `auto` \| `classify` \| `detect` | `auto` | `infer` | `auto` 根据输出张量自动识别分类（单输出 2D）或 YOLOv8 检测（6/9 分支或单输出 3D） |
| `postprocess.topk` | size_t | `[1, 1000]` | `5` | `infer` | 分类任务打印 Top-K 类别数 |
| `postprocess.conf_threshold` | float | `(0.0, 1.0]`（严格大于 0） | `0.25` | `infer` | 检测任务置信度阈值 |
| `postprocess.iou_threshold` | float | `[0.0, 1.0]` | `0.45` | `infer` | 检测任务 NMS IoU 阈值 |

### 4.4 `scheduler` 段

| 参数 | 类型 | 允许值 / 范围 | 默认值 | 适用场景 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `scheduler.npu_mode` | enum | `core0_1` \| `dual_core` \| `auto` | `dual_core` | `bench/scheduler` | `dual_core` 交替绑核 `0`/`1`，`core0_1` 绑双核融合 `0_1`，`auto` 由驱动调度；**与 `core_masks` 互斥** |
| `scheduler.workers` | size_t | `[1, 32]` | `core0_1` 时默认 `1`，其余默认 `2` | `bench/scheduler` | 推理 Worker 线程数；**与 `core_masks` 互斥** |
| `scheduler.core_masks` | list[enum] | 长度 `1..32`，每项为 `auto` \| `0` \| `1` \| `0_1` | 按 `npu_mode` 和 `workers` 自动展开 | `bench/scheduler` | 显式指定每个 Worker 的核掩码，例如 `["0", "1"]`；**与 `npu_mode`、`workers` 互斥** |
| `scheduler.context_mode` | enum | `dup` \| `dual_init` | `dup` | `bench/scheduler` | `dup` 复用权重 (`rknn_dup_context`，更省内存)，`dual_init` 每个 Worker 独立 `rknn_init` |
| `scheduler.queue_size` | size_t | `[1, 65536]` | `16` | `bench/scheduler` | 有界等待队列容量 |
| `scheduler.backpressure` | enum | `block` \| `reject` \| `drop_oldest` \| `drop_newest` | `block` | `bench/scheduler` | 队满背压策略：阻塞 / 拒绝 / 丢弃最旧帧（实时视频流推荐）/ 丢弃最新帧 |
| `scheduler.deadline_ms` | uint64 | `[0, 600000]`（ms） | `0` | `bench/scheduler` | 单请求 SLA 截止时间；`0` 表示关闭，超期自动取消并统计 Goodput |

### 4.5 `infer` 段

| 参数 | 类型 | 允许值 / 范围 | 默认值 | 适用场景 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `infer.input` | string | 非空 JPEG 文件路径 | **必填** | `infer` | 输入 JPEG 图片路径 |
| `infer.warmup` | size_t | `[0, 10000000]` | `0` | `infer` | 预热推理轮数（不计入耗时统计） |
| `infer.runs` | size_t | `[1, 10000000]` | `1` | `infer` | 正式推理轮数；`>1` 时打印 Min/Mean/P50/P95/P99/Max 与 FPS |

### 4.6 `bench` 段

| 参数 | 类型 | 允许值 / 范围 | 默认值 | 适用场景 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `bench.target` | enum | `rknn` \| `preprocess` \| `scheduler` | **必填** | `bench/*` | 基准测试目标 |
| `bench.input` | string | 可选 JPEG 路径；省略或 `""` 使用合成输入 | `""` | `bench/rknn`, `bench/preprocess` | `bench/preprocess` 下与 `preprocess.src` 的宽高/格式互斥；禁止与 `bench.output` 指向同一文件 |
| `bench.output` | string | 可选 JSON 文件路径；省略或 `""` 打印到 stdout | `""` | `bench/*` | JSON 压测报告保存路径 |
| `bench.backends` | enum | `both` \| `cpu` \| `rga` | `both` | `bench/preprocess` | 参与对照测试的预处理后端 |
| `bench.warmup` | size_t | `[0, 10000000]` | `20` | `bench/*` | 预热轮数或预热请求数 |
| `bench.runs` | size_t | `[1, 10000000]` | `bench/rknn` 默认 `10000`；`bench/preprocess` 默认 `200` | `bench/rknn`, `bench/preprocess` | 正式计时迭代次数 |
| `bench.requests` | size_t | `[1, 10000000]` | `1000` | `bench/scheduler` (`sustained`) | 持续压测总请求数 |
| `bench.workload` | enum | `sustained` \| `burst` | `sustained` | `bench/scheduler` | 压测负载类型：持续稳态或三段式洪峰 |
| `bench.streams` | size_t | `[1, 64]` | `4` | `bench/scheduler` | 并发生产者流数 |
| `bench.inflight` | size_t | `[0, 1024]` | `4` | `bench/scheduler` | 单流最大在途请求数（`0` 表示不限在途数） |
| `bench.high_priority_pct` | uint32 | `[0, 50]`（%） | `0` | `bench/scheduler` | 高优先级请求占比 |
| `bench.burst.steady_fps` | double | `(0.0, 100000.0]` | `60.0` | `bench/scheduler` (`burst`) | 稳态阶段总注入帧率（FPS） |
| `bench.burst.burst_fps` | double | `(0.0, 100000.0]`，且 `>= steady_fps` | `240.0` | `bench/scheduler` (`burst`) | 洪峰阶段总注入帧率（FPS） |
| `bench.burst.steady_ms` | uint64 | `[1, 3600000]`（ms） | `2000` | `bench/scheduler` (`burst`) | 洪峰前稳态时长 |
| `bench.burst.burst_ms` | uint64 | `[1, 3600000]`（ms） | `3000` | `bench/scheduler` (`burst`) | 洪峰持续时长 |
| `bench.burst.recovery_ms` | uint64 | `[1, 3600000]`（ms） | `2000` | `bench/scheduler` (`burst`) | 洪峰后恢复观察时长 |
| `bench.mock.delay_us` | uint64 | `[0, 10000000]`（us） | `1000` | `bench/scheduler` (`mock`) | Mock 后端模拟单次推理耗时 |
| `bench.mock.dst_size` | uint32 | `[16, 2048]` | `224` | `bench/scheduler` (`mock`) | Mock 后端模拟输入边长（`dst_size x dst_size`） |

---

## 5. 跨字段约束速查

以下组合会在 `validate` / 运行前直接被拦截（返回退出码 `2`）：

1. **`infer` 与 `bench` 互斥**：同一份配置不能同时写 `infer:` 和 `bench:`。
2. **`zero_copy` / `dmabuf` 依赖 RGA**：`model.zero_copy: true` 或 `preprocess.src.memory: dmabuf` 不能搭配 `preprocess.backend: cpu`（或在 `bench/preprocess` 中搭配 `bench.backends: cpu`）。
3. **`bind_native_outputs` 三条件**：`model.bind_native_outputs: true` 必须同时满足 `model.backend: rknn`、`model.output_mode: native`、`model.zero_copy: true`。
4. **`core_masks` 与 `npu_mode`/`workers` 互斥**：在 `scheduler` 中要么用 `npu_mode` + `workers`，要么用显式 `core_masks` 列表。
5. **`nv12` 必须为偶尺寸**：当 `preprocess.src.format: nv12` 时，`width` 和 `height` 必须都是偶数。
6. **`bench/preprocess` 真实图片与合成尺寸互斥**：同时写 `bench.input` 和 `preprocess.src` 的 `width`/`height`/`format` 会报错（单独设置 `preprocess.src.memory` 允许）。
7. **洪峰速率合法性**：`workload: burst` 时必须满足 `burst_fps >= steady_fps`。
8. **防覆盖输入文件**：`bench.input` 与 `bench.output` 指向同一个文件时直接拒绝。

---

## 6. 典型场景配置示例

### 6.1 最小单图推理配置（`infer`）

只写必填项，其余全部走默认值（默认模型 `/usr/share/model/RK3576/mobilenet_v1.rknn`，`task: auto`，`runs: 1`）：

```yaml
version: 1
infer:
  input: /usr/share/model/dog_224x224.jpg
```

运行：

```bash
./build/release/edgeflow infer -c my_infer.yaml
```

### 6.2 仅用于设备与指定模型体检（`doctor`）

```yaml
version: 1
model:
  path: ./models/yolov8n.rknn
```

运行（也可直接把任意 `infer` / `bench` 配置文件传给 `doctor -c`，它会自动提取里面的 `model.path`）：

```bash
./build/release/edgeflow doctor -c my_doctor.yaml
./build/release/edgeflow doctor -c configs/infer_yolov8n.yaml
```

### 6.3 无硬件主机离线调度压测（`bench/scheduler` + `mock`）

在没有 RK3576 NPU/RGA 的开发机或 CI 环境（`EDGEFLOW_WITH_RKNN=OFF -DEDGEFLOW_WITH_RGA=OFF`）下即可直接运行：

```yaml
version: 1
model:
  backend: mock

preprocess:
  backend: cpu
  src:
    width: 640
    height: 480
    format: rgb888
    memory: host

scheduler:
  workers: 2
  queue_size: 16
  backpressure: drop_oldest
  deadline_ms: 50

bench:
  target: scheduler
  workload: sustained
  streams: 4
  inflight: 4
  warmup: 10
  requests: 500
  mock:
    delay_us: 1000
    dst_size: 224
  output: /tmp/mock_sched.json
```

运行：

```bash
./build/offline/edgeflow validate -c mock_sched.yaml
./build/offline/edgeflow bench    -c mock_sched.yaml
```

---

## 7. 常见报错排查

| 报错示例 | 原因与改法 |
| --- | --- |
| `my.yaml:4: postprocess.conf_thres: unknown field` | 字段名拼错，应改为 `conf_threshold` |
| `my.yaml:5: model.zero_copy: expected true or false` | 布尔值加了引号或写了 `yes`/`no`，改为不带引号的 `true` / `false` |
| `my.yaml:7: infer.runs: invalid number` | 数字加了引号、写了小数或负数，改为正整数（如 `runs: 10`） |
| `edgeflow bench: config has no 'bench' section (scenario: infer)` | 把 `infer` 配置文件传给了 `edgeflow bench`，换用 `edgeflow infer -c` 或包含 `bench:` 段的配置 |
| `edgeflow infer: RGA preprocess backend is disabled (EDGEFLOW_WITH_RGA=OFF)` | 当前二进制关闭了 RGA 编译开关，把 `preprocess.backend` 改为 `cpu` 且 `zero_copy: false`，或使用板端构建的二进制 |
