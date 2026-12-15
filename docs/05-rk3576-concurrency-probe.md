# 05 - RK3576 双核 NPU / RGA 并发探针与内核崩溃事故复盘（P3 Step 0）

本文档记录 EdgeFlow P3 Step 0 在 KickPi RK3576 开发板上针对 **双核 NPU 并发（`rknn_dup_context` / `RKNN_FLAG_SHARE_WEIGHT_MEM` / `dual_init`）**、**DMA-BUF 零拷贝并发** 与 **双线程并发 `librga`** 的硬件探测实测结论，同时完整复盘了探针初版运行期间触发的 **Linux 内核 `kmalloc-256` SLUB 堆破坏（Oops #1–#13）整板死机事故**，沉淀为 P3 异步并发调度器的架构硬约束与工程红线。

---

## 1. 测试环境与探针目标

| 项目 | 实测信息 |
|---|---|
| 开发板 / 架构 | KickPi RK3576 (`rockchip,rk3576-evb1-v10`, `aarch64`, 4×A72 + 4×A53, 双核 RKNPU, 双核 RGA2_PRO) |
| 系统与内核 | Ubuntu 24.04.3 LTS, Linux `6.1.75 #21 SMP`（`/proc/sys/kernel/panic = 0`, `panic_on_oops = 0`） |
| 物理内存 | `3.8 GiB`（+ `4.0 GiB` Swap） |
| RKNN Runtime & 驱动 | `/usr/lib/librknnrt.so` `2.0.0b0 (35a6907d79@2024-03-24T10:31:14)`, 内核 `rknpu v0.9.7 (20240424)`（IOMMU enabled） |
| RGA 硬件与运行库 | `/usr/lib/aarch64-linux-gnu/librga.so.2.1.0`, `rga_api 1.10.1_[0]`, 内核 `rga v1.3.4`（`27920000.rga` / `27930000.rga`） |
| 测试模型 | `mobilenet_v1.rknn`（`/usr/share/model/RK3576/mobilenet_v1.rknn`, `1.6.2b0`, 4.46 MiB）<br>`yolov8n.rknn`（`models/yolov8n.rknn`, `2.0.0b0`, 4.88 MiB, 9 分支 INT8） |
| 探针程序 | [`tests/hardware/p3_probe.cpp`](../tests/hardware/p3_probe.cpp)（Release `-O3`，支持分项开关与严格 fail-fast） |

### 需锁定的 5 个底层事实

1. **Fact 1**：`rknn_dup_context`（及 `RKNN_FLAG_SHARE_WEIGHT_MEM`）在 `2.0.0b0` 下对 MobileNetV1 / YOLOv8n 是否成功，对比独立 `dual_init` 节省多少 `VmRSS` 与初始化耗时；
2. **Fact 2**：双上下文分别绑定 `RKNN_NPU_CORE_0` / `RKNN_NPU_CORE_1` 双线程并发 `rknn_run` 是否稳定、无结果串扰及实际吞吐加速比；
3. **Fact 3**：`dup` 上下文配合 `rknn_create_mem_from_fd` + `rknn_set_io_mem` + `want_float = 0` 是否与 Host 参考输出逐字节一致、换槽重绑及双核并发是否正常；
4. **Fact 4**：先销毁 `primary` 再使用 `dup` 的生命周期边界与风险约束；
5. **Fact 5**：双线程并发调用 `librga`（`importbuffer_fd` + `imfillArray` + `improcess`）是否线程安全、共享 `src FD` 是否无串扰，以及双核 RGA2 是否真并行还是驱动级串行化。

---

## 2. 事故复盘：探针初版导致开发板内核级崩溃（Oops #1–#13）

### 2.1 事故现象

初次运行未分项的一体化 `p3_probe` 时，开发板在运行约 20–30 秒后失去 SSH / IDE 远程响应并彻底不可用；重启后 `dmesg` 显示根分区 SD 卡经历了非正常关机恢复，且 `systemd-pstore` 归档了完整的内核转储：

- `EXT4-fs (mmcblk1p6): 3 orphan inodes deleted` / `recovery complete`
- `systemd-journald: File .../system.journal corrupted or uncleanly shut down, renaming and replacing.`
- `rk806 1-0023: ON: 0x40 OFF:0x0`（无正常关机源，死机后复位/重新上电恢复）
- `/var/lib/systemd/pstore/dmesg-ramoops-0` 与 `dmesg-ramoops-1`（记录了末期 `Oops #10` ~ `#13`）

### 2.2 根因取证链（`pstore/ramoops` + `journalctl` + 二进制反汇编）

#### 证据一：`pstore` 末期转储暴露内核 `kmalloc-256` SLUB 堆链表被毒化

`/var/lib/systemd/pstore/dmesg-ramoops-{0,1}` 中的 `Oops #10` ~ `#13`（受害进程为 `sshd`、`ps`）全部死在完全同一条指令：

```text
Unable to handle kernel paging request at virtual address ffffffc00f39dc60  (CPU 5)
Unable to handle kernel paging request at virtual address ffffffc00f3b5c60  (CPU 7)
Internal error: Oops: 0000000096000007 [#10..#13] SMP
pc : __kmem_cache_alloc_node+0x80/0x1cc
Code: f100007f fa4018a4 54000980 b9402a60 (f86068a2)   // ldr x2, [x5, x0]
x19: ffffff80c0002300 (struct kmem_cache * -> kmalloc-256)
x0 : 0000000000000080 (freelist pointer offset = 128 B)
x5 : ffffffc00f39dbe0 / ffffffc00f3b5be0 (已 unmap 的 vmalloc/线程栈地址, pte = 0)
```

- 无辜进程申请 129–256 B 内核对象（`do_seccomp` `0xe0`、`kernfs_fop_open` `0x98`、`alloc_ucounts` `0x90`）落入 `kmalloc-256` 时，从受损 freelist 读到已 unmap 的 `vmalloc` 地址直接页错误；
- 由于内核默认 `panic_on_oops = 0`，系统没有立即重启，而是让中毒的 `kmalloc-256` 持续击杀每一个新建 SSH 会话和系统命令，最终整板失联。

#### 证据二：`journalctl -k` 还原 `Oops #1` 与前序 NPU 驱动超时

回查上次启动的内核日志（`journalctl -b 9f062d70... -k`），完整还原了第一现场：

```text
18:07:59 kernel: RKNPU: job: 000000002388fee6, ... commit elapse time: 6215946us, timeout: 6000000us
18:07:59 kernel: RKNPU: job: 00000000999b83d3, ... commit elapse time: 6216118us, timeout: 6000000us
18:07:59 kernel: RKNPU:         core 0 irq status: 0x0, raw status: 0x30000000, require mask: 0x300, task counter: 0x1
18:07:59 kernel: RKNPU:         core 1 irq status: 0x0, raw status: 0x30000000, require mask: 0x300, task counter: 0x1
18:07:59 kernel: RKNPU: job commit failed
18:07:59 kernel: RKNPU: soft reset, num: 4
18:07:59 kernel: RKNPU: job abort, flags: 0x0, ret: -22, elapsed time: 107425us
...（1 秒后第 2 轮再次双核同时 6 秒超时 → soft reset, num: 4 → job abort, ret: -22）...
18:08:10 kernel: Internal error: Oops: 0000000096000007 [#1] SMP
18:08:10 kernel: CPU: 7 PID: 99171 Comm: p3_probe
18:08:10 kernel: x22: 00000000000000e8 (232 B == sizeof(struct rknpu_job), 落入 kmalloc-256)
18:08:10 kernel: Call trace:
                 __kmem_cache_alloc_node+0x80/0x1cc
                 kmalloc_trace+0x50/0x10c
                 rknpu_submit_ioctl+0x78/0x924
                 __rknpu_submit_ioctl+0x44/0x84
18:08:11 kernel: Internal error: Oops: 0000000096000007 [#2] SMP (PID: 99180 Comm: p3_probe)
```

#### 证据三：反汇编初版 `p3_probe` 定位触发顺序 Bug

对初版二进制的 `RunConcurrencyChild` 反汇编显示其实际调用顺序为：

1. `rknn_init(&ctx0)`
2. **先在 `ctx0` 上执行两次 `RunHostOnce`（`rknn_inputs_set` + `rknn_run` + `rknn_outputs_get`）计算参考输出**
3. **之后才调用 `rknn_dup_context(&ctx0, &ctx1)`**
4. 分别绑定 `CORE_0` / `CORE_1` 启动双线程并发；且工作线程在 `rknn_run` 返回错误后仅累加 `rc_errors++` 而**没有立即中止循环**。

### 2.3 根因总结（双因素叠加）

1. **直接诱因（用户态顺序误用）**：在 `librknnrt 2.0.0b0` 上，首次 `rknn_run` 会在上下文内部懒初始化/绑定运行态；**先 `rknn_run` 再 `rknn_dup_context`** 会使 `ctx0` 与 `ctx1` 共享冲突的内部运行状态，双核一并发即触发 6 秒硬件死锁超时（`raw status: 0x30000000`）。
2. **崩溃放大器（内核驱动 UAF Bug + 缺少 fail-fast）**：板端内核 `rknpu v0.9.7` 在双核超时后的 `rknpu_job_abort()` + `soft reset` 清理路径存在已知的 `struct rknpu_job`（`0xe8 = 232 B` → `kmalloc-256`）释放后写入/链表破坏 Bug。初版探针首次超时后未中止，连续触发第 2 轮超时与第 3 轮 `rknpu_submit_ioctl`，彻底毒化全局 `kmalloc-256` 并诱发全板连环 Oops。

### 2.4 工程防护铁律（P3 强制规范）

1. **初始化顺序铁律**：`rknn_dup_context(&primary, &dup)` **必须在 `rknn_init(&primary)` 之后立即调用**，严禁在 `primary` 已执行过 `rknn_run`、`rknn_inputs_set`、`rknn_set_io_mem` 或 `rknn_set_core_mask` 之后再 `dup`。
2. **销毁顺序铁律**：必须先停止所有推理工作线程，销毁全部 `dup` 上下文（及关联的 `rknn_tensor_mem`），**最后才允许 `rknn_destroy(primary)`**。
3. **超时保护铁律**：由于 `rknpu v0.9.7` 的 `job abort` 路径存在内核堆破坏隐患，任何硬件测试/探针在单次 `rknn_run` 返回异常或耗时显著异常（如 `> 1.5s`）时必须 **立刻 fail-fast 停止提交新任务** 并检查 `dmesg`；生产调度器如检测到 NPU 硬件超时，应立即熔断告警而非高频盲目重试。
4. **运行库版本策略**：在正确顺序下当前 `/usr/lib/librknnrt.so`（`2.0.0b0`）已实测完全稳定，**不覆盖系统预装库**，确保与已有 `yolov8n.rknn`（`2.0.0b0`）、`mobilenet_v1.rknn`（`1.6.2b0`）及 P1/P2 基准口径完全一致；未来若评估新版 `librknnrt.so`，须通过 `LD_LIBRARY_PATH` 隔离验证。

---

## 3. 五大底层事实实测数据（修正顺序 + 分项 fail-fast 版）

修正初始化顺序（先在独立临时上下文算出 `refA`/`refB` 并销毁，再 `rknn_init` → 立刻 `rknn_dup_context` → `rknn_set_core_mask`）并拆分为分项命令行后，按风险从低到高逐项实测，**全部测试结束后 `dmesg` 零新增 NPU/RGA/内核错误**。

### 复现命令

```bash
BIN=./build/release/p3_probe
$BIN --fact mem
$BIN --fact single-core --iters 20
$BIN --fact rga --iters 100
$BIN --fact dual-init-concur --model both --iters 50
$BIN --fact dma-dual --model both --iters 50
$BIN --fact share-weight-concur --model both --iters 50
$BIN --fact dma-share --model both --iters 50
$BIN --fact dup-concur --model both --iters 50
$BIN --fact dma-dup --model both --iters 50
```

### 3.1 Fact 1：内存与初始化耗时对比（fork 隔离，单线程顺序推理后采样）

| 模型 | 上下文模式 | 初始化耗时 `c0 / c1` (ms) | 仅初始化后 `VmRSS` 增量 | 推理后 `VmRSS` 增量 | 相对 `dual_init` 节省 `VmRSS` | `RKNN_QUERY_MEM_SIZE` (`c0 / c1` DMA) |
|---|---|---:|---:|---:|---:|---|
| **MobileNetV1** (`w=4.26 MiB`, `int=2.06 MiB`) | `single` | `17.65 / —` | `11,952 KiB` | `12,964 KiB` (`12.66 MiB`) | — | `6.47 MiB / —` |
| | **`dup_context`** | **`13.98 / 3.81`** | `14,328 KiB` | **`15,496 KiB` (`15.13 MiB`)** | **`4,420 KiB` (`4.32 MiB`)** | `6.47 / 6.61 MiB`\* |
| | `share_weight` | `13.65 / 7.19` | `14,472 KiB` | `15,640 KiB` (`15.27 MiB`) | `4,276 KiB` (`4.18 MiB`) | `6.47 / 2.20 MiB` |
| | `dual_init` | `14.71 / 21.55` | `18,748 KiB` | `19,916 KiB` (`19.45 MiB`) | 基线 | `6.47 / 6.47 MiB` |
| **YOLOv8n** (`w=3.23 MiB`, `int=4.30 MiB`) | `single` | `31.46 / —` | `14,908 KiB` | `20,736 KiB` (`20.25 MiB`) | — | `9.01 MiB / —` |
| | **`dup_context`** | **`25.87 / 13.38`** | `21,148 KiB` | **`29,772 KiB` (`29.07 MiB`)** | **`3,512 KiB` (`3.43 MiB`)** | `9.01 / 10.41 MiB`\* |
| | `share_weight` | `21.89 / 13.64` | `21,376 KiB` | `30,004 KiB` (`29.30 MiB`) | `3,280 KiB` (`3.20 MiB`) | `9.01 / 5.73 MiB` |
| | `dual_init` | `22.09 / 18.35` | `24,660 KiB` | `33,284 KiB` (`32.50 MiB`) | 基线 | `9.01 / 9.01 MiB` |

> \*注：`rknn_dup_context` 的 `c1` 在 `RKNN_QUERY_MEM_SIZE` 中把共享权重也计入 `total_dma_allocated_size` 统计字段，但进程真实物理内存 `VmRSS` 增量实测比 `dual_init` 少 **4.32 MiB**（MobileNetV1）/ **3.43 MiB**（YOLOv8n），与模型权重体积吻合，确认权重已物理共享；二次初始化耗时也更快（MobileNetV1 `3.81 ms` vs `21.55 ms`）。

### 3.2 前置单核健康验证（单线程顺序，`20` 轮/核）

| 模型 | `CORE_0` Mean / FPS | `CORE_1` Mean / FPS | `CORE_0_1` Mean / FPS | 三核输出逐字节一致 |
|---|---:|---:|---:|:---:|
| **MobileNetV1** | `5.56 ms` / `179.76 FPS` | `5.07 ms` / `197.13 FPS` | `3.50 ms` / `285.91 FPS` | **YES** (`hash=3e39985c1ea42fd`) |
| **YOLOv8n** | `33.14 ms` / `30.17 FPS` | `34.15 ms` / `29.28 FPS` | `38.24 ms` / `26.15 FPS` | **YES** (`hash=d8d1fb264b457f0e`) |

> 关键发现：`CORE_0` 与 `CORE_1` 各自独立运行完全正常且结果逐字节一致；但对 YOLOv8n，单上下文绑双核（`CORE_0_1`）因跨核算子切分与同步开销反而比单核慢（`26.15` vs `30.17 FPS`），必须走双上下文各绑单核才能释放双核吞吐。

### 3.3 Fact 2：双线程并发 `CORE_0 + CORE_1`（Host 输入，50×2 = 100 轮）

| 模式 | 模型 | 1T 基线 (FPS) | 2T 并发吞吐 (FPS) | 加速比 | 错误 / 结果串扰 |
|---|---|---:|---:|---:|:---:|
| **`dup_context`（`init→dup`）** | MobileNetV1 | `198.30` | **`395.14`** | **`1.99×`** | **`0 / 0`** |
| | YOLOv8n | `29.64` | **`48.50`** | **`1.64×`** | **`0 / 0`** |
| **`RKNN_FLAG_SHARE_WEIGHT_MEM`** | MobileNetV1 | `203.26` | **`390.36`** | **`1.92×`** | **`0 / 0`** |
| | YOLOv8n | `24.55`\* | **`48.74`** | **`1.99×`** | **`0 / 0`** |
| **`dual_init`（独立双 `rknn_init`）** | MobileNetV1 | `204.16` | **`393.40`** | **`1.93×`** | **`0 / 0`** |
| | YOLOv8n | `29.73` | **`47.74`** | **`1.61×`** | **`0 / 0`** |

> \*注：测试在默认 `rknpu_ondemand` 动态调频下执行，YOLOv8n 单线程基线受瞬时频点波动影响在 `24.5–30 FPS` 之间，但三组 2T 并发稳态吞吐高度一致（**`47.7–48.7 FPS`**），相对单上下文 `CORE_0_1`（`26.15 FPS`）提升 **`+85%`**。

### 3.4 Fact 3：DMA-BUF 零拷贝输入 + `want_float = 0`（50×2 = 100 轮）

| 模式 | 模型 | 顺序 `bind A` / `rebind B` 逐字节一致 | 2T 并发 DMA 吞吐 (FPS) | 错误 / 串扰 | 释放后外部 FD 完好 |
|---|---|:---:|---:|:---:|:---:|
| **`dup_context`** | MobileNetV1 | **YES / YES** | **`406.27`** | **`0 / 0`** | **YES** |
| | YOLOv8n | **YES / YES** | **`49.71`** | **`0 / 0`** | **YES** |
| **`share_weight`** | MobileNetV1 | **YES / YES** | **`407.57`** | **`0 / 0`** | **YES** |
| | YOLOv8n | **YES / YES** | **`50.01`** | **`0 / 0`** | **YES** |
| **`dual_init`** | MobileNetV1 | **YES / YES** | **`386.54`** | **`0 / 0`** | **YES** |
| | YOLOv8n | **YES / YES** | **`50.66`** | **`0 / 0`** | **YES** |

### 3.5 Fact 4：先销毁 `primary` 再用 `dup`（生命周期约束）

- **测试策略**：鉴于第 2 节已实证 `rknpu v0.9.7` 一旦触发硬件/IOMMU 异常进入 `job abort` 即存在破坏内核 `kmalloc-256` 堆的高风险，本次未在生产开发板上主动执行“先毁 `primary` 再向 NPU 提交 `dup` 任务”的破坏性用例（探针中已加 `--allow-unsafe` 显式保护）。
- **架构锁定结论**：直接将该约束固化为 C++ RAII / 所有权不变量——上下文池统一持有 `primary` 与全部 `dup` 句柄，析构顺序硬编码保证 **先 `join` 所有 worker 线程 → 再销毁全部 `dup` → 最后销毁 `primary`**，并且严禁将破坏性逆序销毁用例放入自动化回归测试。

### 3.6 Fact 5：双线程并发 `librga`（`1920×1080 NV12 DMA -> 640×640 RGB888 Letterbox DMA`）

| 测试项 | 规模 | 墙钟耗时 (ms) | 吞吐 (FPS) | 加速比 | 错误 / 字节不一致 |
|---|---:|---:|---:|---:|:---:|
| 1T 基线 | `100` 轮 | `298.44` (`2.98 ms/帧`) | `335.07` | `1.00×` | `0 / 0` |
| **2T 并发吞吐（独立 `src FD`）** | `100 × 2` | `282.80` | **`707.21`** | **`2.11×`（真双核并行）** | **`0 / 0`** |
| **2T 正确性（独立 `src FD`）** | `50 × 2` | `207.02` | — | — | **`0 / 0`（逐字节一致）** |
| **2T 正确性（共享同一 `src FD`）** | `50 × 2` | `210.03` | — | — | **`0 / 0`（逐字节一致）** |

> 结论：RK3576 上 `librga 1.10.1` + 内核 `rga v1.3.4`（双 RGA2 核 `27920000.rga` / `27930000.rga`）**完全线程安全且无驱动级串行化**，双线程并发可吃满双核预处理吞吐（**`707 FPS`**），P3 预处理阶段无需在应用层加全局大锁。

---

## 4. P3 架构决策结论与 Step 0 验收

### 最终技术选型（`rknn_dup_context` 通过，无需触发降级预案）

1. **NPU 多上下文策略**：主路径直接采用 **`rknn_dup_context`**（在当前 `2.0.0b0` 下 100% 稳定、省权重内存、二次创建快），代码层严格执行 **`init → dup → set_core_mask → run`** 与 **`destroy(dup) → destroy(primary)`** 两条硬约束；同时可在 `ModelConfig::backend_options` 中保留独立 `dual_init` 作为可选配置项，便于未来切换不同芯片/驱动版本。
2. **零拷贝与预处理并发**：P3 推理管线可放心地让多个预处理线程无锁并发调用 `RgaPreprocessor`（`2.11×` 真并行），直接输出到各自槽位的 DMA-BUF `Tensor`，交由绑定 `CORE_0` / `CORE_1` 的双 NPU worker 零拷贝执行推理。
3. **运行库版本**：保持系统预装 `/usr/lib/librknnrt.so`（`2.0.0b0`）不动，延续 P1/P2 同一测试口径。

### Step 0 验收清单

- [x] **P2 微收尾**：清理重复文件 `benchmarks/prep-1080p-nv12-dmabuf.json`，更新 [`README.md`](../README.md) 至 `v0.3.0`，同步项目路线图 P2 勾选状态。
- [x] **安全分项硬件探针落地**：实现 [`tests/hardware/p3_probe.cpp`](../tests/hardware/p3_probe.cpp) 并接入 `CMakeLists.txt`（支持分项执行 + 严格 fail-fast + `--allow-unsafe` 防护）。
- [x] **内核崩溃事故闭环**：通过 `pstore/ramoops` + `journalctl` + 反汇编彻底定位 `rknn_dup_context` 顺序误用与 `rknpu 0.9.7` `job abort` UAF 机制，完成修复验证（全量测试 `dmesg` 零报错）。
- [x] **5 大硬件事实全部锁定**：产出本报告，确认 P3 无需降级即可采用 `rknn_dup_context` + DMA-BUF 零拷贝 + 双核并发 RGA 架构。
