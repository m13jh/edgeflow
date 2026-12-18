# P3 Step 3 · RK3576 双核异步推理验收

基于 `b9eb6af`（验收日期：2026-12-18）。先读 [Step 0 板端事故记录](05-rk3576-concurrency-probe.md)，再从 [集成测试](../tests/hardware/test_scheduler_rknn.cpp) 的 `Pipeline`、`Batch` 和 `TestSafeTrip` 看实际组装。

## 一条请求如何使用两个池

```text
上游 Frame（Host 或 DMA） → BoundedQueue → Worker i
                                      ↓
                                 RGA 同步写入
                                      ↓  归还上游 Frame
                        Worker i 固定 DMA Tensor / FD
                                      ↓  首次 Run 绑定，随后复用
                          RKNN context i → 原生 Host 输出
                                      ↓
                              Finish → 回调 / future
```

1. [CreatePool](../src/backend/rknn/rknn_backend.cpp) 默认选择 `{"0","1"}`。`context_mode=dup` 共享权重，`dual_init` 分别初始化。显式池配置的 `context_mode`、`run_timeout_ms` 优先于 `model_config.backend_options`。多核池拒绝同时提供单个 `core_mask`；单核池若提供此选项，会使用该值。
2. [LoadGroup](../src/backend/rknn/rknn_context.cpp) 将模型读入一次，在该缓冲上校验 SHA-256。全部 `rknn_init` 或 `rknn_dup_context` 完成后才查主上下文的属性，分发描述，再由后端绑核。单体接口 `DupFrom` 只允许新鲜、未绑核、从未尝试推理的单体主上下文，池内上下文禁止继续复制。不要在同一上下文上并发调用加载、复制、绑核、运行或重置。
3. [SchedulerConfig](../include/edgeflow/scheduler/scheduler.h) 默认保留 Host。给每个 Worker 传入独立后端与 `RgaPreprocessor({false})`，把 `input_memory_type` 设为 `MemoryType::DmaBuf`。输入限单路 `UInt8`、`NHWC`、`batch=1`、三通道。外部池需启用 DMA 映射且至少有 `N` 个可用槽，否则启动失败。省略外部池时调度器按 `N × 输入张量字节数` 建池。
4. 每个 Worker 一直拥有固定输入槽。预处理结束立即放下请求中的 `Frame`，其他持有者也放下后，上游才能复用输入帧。零拷贝覆盖 RGA 输出到 RKNN 输入，原生输出仍由 RKNN 写回 Host 张量。
5. [Shutdown](../src/scheduler/scheduler.cpp) 等待工作、清理和巡检线程结束，清空输入，倒序销毁各 Worker，最后释放池。绑定对象在销毁设备内存时仍持有 DMA owner；共享 `PrimaryHandle` 保证子上下文先于主句柄销毁。

## 超时与熔断

| 情况 | 可观察结果 |
|---|---|
| 排队中过期 | `TimedOut` 终态，计入 `timed_out` |
| 已进入推理后超时 | `Failed` 终态并携带 `TimedOut`，丢弃输出，计入 `failed` 和 `backend_timeouts` |
| 熔断时仍在排队，默认 Abort | `Failed(Unavailable)` |
| 熔断后的新提交 | `Submit` 同步返回 `Unavailable`，`SubmitFuture` 返回就绪的失败结果 |
| 显式关闭并取消队列 | 未熔断时保持 `Cancelled` |

- 硬件层默认 `run_timeout_ms=1500`。设为 `0` 关闭自然返回后的耗时判断；设备异常仍可熔断。`rknn_run(ctx, nullptr)` 不向内核注入短超时。
- 调度层默认 `infer_timeout=0ms`，不启动 Watchdog。设为正值时，巡检间隔为超时的四分之一，限制在 10～250 ms。进入后端前还会检查其他 Worker 的在途时间。超时可以先停止新提交、清空排队项，但不能抢占已经进入驱动的调用；关闭仍须等后端返回。
- `trip_on_timeout` 与 `trip_on_unavailable` 控制后端返回的错误码。连续 `RuntimeError`/`IoError` 的阈值默认 `0`，成功会清零；预处理错误不计入后端故障。`on_trip` 在锁外调用，推荐仅做快速通知和拉起同组硬件熔断器。熔断后排查原因，显式关闭，重建整组恢复。
- `1 ms` 是安全验证专用参数。测试只等待正常推理返回后检查耗时。两个 Worker 可能都已进入驱动，因此检查 1～2 个运行超时、其余 `Unavailable`，并检查队列中有请求在首次超时任务交付前就已失败。禁止复现 6 秒内核 `job abort`。

## 板端定位到的 RGA 边界

测试使用两种内容不同的 1920×1080 NV12 合成图。两份 Host 参考由单线程 RGA 和独立 RKNN 上下文生成，校验两者不同后释放参考上下文。并发时各生产者按提交的图案和 `trace_id` 逐一核对原生输出的类型、形状及字节。

在本板 `1080p NV12 DMA → 224×224 RGB DMA` 的 Letterbox 路径上，有效区 `224×126`，上下各填 49 行。无保护并发时双路比对会出现偶发像素差异（剥离 NPU 直接读回 RGA 输出亦可复现，单路无差异）。

[针对性保护](../src/preprocess/rga/rga_preprocessor.cpp) 仅串行化这个尺寸与存储组合的 RGA 调用，不改像素布局，不启用 CPU 回退。端到端回归 100 帧零差异。默认分类采用 Stretch，检测采用 640×640 Letterbox，两个常规路径仍然并发。

## 重跑命令

在 `edgeflow` 仓库根目录执行。构建使用本地 SDK 和系统运行库，未替换系统库，未调整频率策略。

```bash
cmake -S . -B build/offline-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DEDGEFLOW_WITH_RKNN=OFF -DEDGEFLOW_WITH_RGA=OFF
cmake --build build/offline-debug --parallel 3
ctest --test-dir build/offline-debug --output-on-failure
nm -uC build/offline-debug/libedgeflow_core.a | grep -iE 'rknn|rga|im2d|importbuffer'

cmake --preset release
cmake --build --preset release --parallel 3
ctest --preset release --stop-on-failure --output-on-failure
dmesg -T | tail -n 50
```

要单独查看吞吐和资源数据，可用 `ctest --preset release -R '^edgeflow_scheduler_rknn_tests$' -V`。缺少模型或设备访问权限时该项会返回 `77`。遇到真实设备超时或内核异常立即停止后续板端测试并检查日志。

## 本次验收记录（2026-12-18）

板端 Release 全量 CTest **13/13 通过**，无跳过，耗时 `33.40 s`。关闭 RKNN、RGA 的离线 Debug 构建 **9/9 通过**，耗时 `2.14 s`。用 `nm -uC` 检查离线核心库 `libedgeflow_core.a`，无任何 RKNN / RGA 导入符号。运行前后内核日志 `dmesg -T` 均为 `1,283` 行、零差异，无新增 RKNPU、RGA 或 Oops 错误。

两个生产者分别最多保持 4 帧在途，DMA 输入预热 8 帧，正式计时 100 帧。墙钟包含并发提交、预处理、推理、取结果和逐字节比对，不含模型加载、构造源图和业务后处理。各双核模式还分别验证了 100 帧 Host 输入。下表是本次实测值，频率、调度和温度会影响复测结果。

| 模型 | Worker | 预处理均值 ms | 后端均值 ms | 墙钟 FPS | 对单核加速比 |
|---|---|---:|---:|---:|---:|
| MobileNetV1 | 单核 | 2.774 | 5.051 | 126.51 | 1.00 |
| MobileNetV1 | 双核 `dup` | 2.594 | 4.997 | 258.42 | 2.04 |
| MobileNetV1 | 双核 `dual_init` | 2.663 | 5.057 | 255.64 | 2.02 |
| YOLOv8n | 单核 | 3.721 | 38.038 | 23.77 | 1.00 |
| YOLOv8n | 双核 `dup` | 3.785 | 37.893 | 47.35 | 1.99 |
| YOLOv8n | 双核 `dual_init` | 3.715 | 37.264 | 48.41 | 2.04 |

YOLOv8n 达到 45～50 FPS 的预期。MobileNetV1 因每个 Worker 顺序执行预处理与推理，按本次双核 `dup` 均值估算，`2 × 1000 / (2.594 + 4.997) ≈ 263.5 FPS`（与实测 `258.42 FPS` 吻合）；进一步提升需要研究预处理与推理流水线重叠，同时重新验证固定绑定与输入复用时机。

- `MobileNetV1` 组加载的 `VmRSS` 增量为 `9,056 KiB`（`dup`）与 `13,464 KiB`（`dual_init`），`dup` 共享权重节省 `4,408 KiB`。
- 所有成功路径逐字节匹配。每个 Worker 仅绑定 DMA 一次，CPU 回退为零，`Shutdown` 后输入池占用为零。专门的 `224 Letterbox` DMA 回归 `100/100` 通过。
- `16` 帧 `YOLOv8n` 安全熔断中，`2` 个在途请求自然返回后报告超时，`14` 个快速返回 `Unavailable`；两层熔断均打开，后续提交在 `< 1 ms` 内被拒绝。
- `MobileNetV1` 双核预热两轮，再连续建池、推理、逆序关闭十轮：`FD` 净增 `0`，线程数 `1 → 1`，`VmRSS` 增量 `68 KiB`。
