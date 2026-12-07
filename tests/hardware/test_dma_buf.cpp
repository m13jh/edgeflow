#include "edgeflow/core/buffer_pool.h"
#include "edgeflow/core/dma_buf.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/status.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

// 轻量断言宏: Release 模式下也不会被 NDEBUG 屏蔽
#define CHECK(expr)                                               \
    do {                                                          \
        if (!(expr)) {                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ \
                      << "  CHECK(" #expr ") failed\n";           \
            ++g_failures;                                         \
        }                                                         \
    } while (0)

bool HasBoardDmaHeap() noexcept {
    return ::access(edgeflow::DmaBufAllocator::kDefaultHeapPath, R_OK | W_OK) == 0;
}

/**
 * 刷新 Linux 内核 CONFIG_SPLIT_RSS_COUNTING 的线程本地 RSS 缓存 (task->rss_stat -> mm->rss_stat)。
 *
 * 在 SMP Linux (如 RK3576 6.1) 上，内核将当前线程的缺页 RSS 增量暂存在 task_struct::rss_stat 中，
 * 直到累计达到 TASK_RSS_EVENTS_THRESH (64) 次页事件或执行实质性的 munmap (tlb_finish_mmu -> sync_mm_rss)
 * 才同步到 /proc/self/status 读取的 mm->rss_stat。若采样 before 前未刷新，进程启动或冷代码页延迟记账的
 * 几十~数百 KiB RssFile 会在测试循环中途刷入，造成 +4~328 KiB 假阳性抖动。
 * 对单个 4 KiB 匿名页写入 1 字节后立即 munmap，可无条件触发内核 sync_mm_rss，不残留任何内存或 FD。
 */
void FlushKernelRssCounters() noexcept {
    const long page_size_raw = ::sysconf(_SC_PAGESIZE);
    const std::size_t page_size = (page_size_raw > 0) ? static_cast<std::size_t>(page_size_raw) : 4096U;
    void* page = ::mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) {
        return;
    }
    *static_cast<volatile std::uint8_t*>(page) = 1;
    (void)::munmap(page, page_size);
}

edgeflow::Status CollectSyncedProcessSample(edgeflow::ProcessSample& out) {
    FlushKernelRssCounters();
    return edgeflow::ProcessProbe::CollectSelf(out);
}

/**
 * 采集基准快照: 先预采一次让 ProcessProbe 内部 opendir/ifstream 缓冲在当前堆水位下完成首次缺页，
 * 再刷新内核 task->rss_stat 并采集 before，消除采样器自身跨 4 KiB 堆页边界造成的假阳性抖动。
 */
edgeflow::Status CollectBaselineProcessSample(edgeflow::ProcessSample& out) {
    edgeflow::ProcessSample warmup{};
    const edgeflow::Status status = edgeflow::ProcessProbe::CollectSelf(warmup);
    if (!status.ok()) {
        return status;
    }
    return CollectSyncedProcessSample(out);
}

/**
 * 执行一次完整的裸 DMA-BUF 分配 / 映射 / cache sync / 读写校验 / 释放流程
 */
bool RunDmaBufAllocatorCycle(
    const edgeflow::DmaBufAllocator& allocator,
    int iter,
    std::size_t buf_bytes
) {
    using namespace edgeflow;

    DmaBuf buf;
    const Status alloc_st = allocator.Allocate(buf_bytes, buf, /*map_immediately=*/true);
    CHECK(alloc_st.ok());
    if (!alloc_st.ok()) {
        return false;
    }
    CHECK(buf.Valid());
    CHECK(buf.Fd() >= 0);
    CHECK(buf.SizeBytes() == buf_bytes);
    CHECK(buf.IsMapped());
    CHECK(buf.Data() != nullptr);

    // 重复 Map 必须幂等
    void* const mapped_ptr = buf.Data();
    CHECK(buf.Map().ok());
    CHECK(buf.Data() == mapped_ptr);

    // CPU 写入前/后做 cache 同步 (使用 ScopedDmaBufSync)
    const std::uint8_t pattern = static_cast<std::uint8_t>((iter * 29 + 7) & 0xFF);
    {
        ScopedDmaBufSync write_sync;
        CHECK(ScopedDmaBufSync::Begin(buf, DmaBufSyncMode::Write, write_sync).ok());
        auto* bytes = static_cast<std::uint8_t*>(buf.Data());
        std::memset(bytes, pattern, buf_bytes);
        bytes[0] = static_cast<std::uint8_t>(pattern ^ 0x55U);
        bytes[buf_bytes - 1] = static_cast<std::uint8_t>(pattern ^ 0xAAU);
        CHECK(write_sync.End().ok());
        CHECK(write_sync.End().ok()); // 幂等
    }

    // CPU 读回前/后做 cache 同步
    CHECK(buf.SyncStart(DmaBufSyncMode::Read).ok());
    const auto* bytes = static_cast<const std::uint8_t*>(std::as_const(buf).Data());
    CHECK(bytes[0] == static_cast<std::uint8_t>(pattern ^ 0x55U));
    CHECK(bytes[buf_bytes / 2] == pattern);
    CHECK(bytes[buf_bytes - 1] == static_cast<std::uint8_t>(pattern ^ 0xAAU));
    CHECK(buf.SyncEnd(DmaBufSyncMode::Read).ok());
    return true;
}

/**
 * 执行一次完整的延迟映射 + 上限拒绝 + FIFO 淘汰 + 池销毁流程
 */
void RunDmaBufPoolBoundsEvictionTeardown(std::size_t slot_bytes) {
    using namespace edgeflow;

    BufferPoolConfig cfg;
    cfg.backend = BufferBackend::DmaBuf;
    cfg.max_slots = 3;
    cfg.max_bytes = 3 * slot_bytes;
    cfg.map_dma_buf = false; // 测试按需延迟映射

    BufferPool pool;
    CHECK(BufferPool::Create(cfg, pool).ok());

    BufferHandle h1;
    BufferHandle h2;
    BufferHandle h3;
    CHECK(pool.Acquire(slot_bytes, h1).ok());
    CHECK(pool.Acquire(slot_bytes, h2).ok());
    CHECK(pool.Acquire(slot_bytes, h3).ok());

    // 延迟映射前 Data() 必须为 nullptr, 显式 Map() 后可读写与 sync
    CHECK(h1.DmaFd() >= 0 && h1.Data() == nullptr);
    CHECK(h1.Map().ok());
    CHECK(h1.Data() != nullptr);
    CHECK(h1.SyncStart(DmaBufSyncMode::ReadWrite).ok());
    std::memset(h1.Data(), 0x7E, slot_bytes);
    CHECK(h1.SyncEnd(DmaBufSyncMode::ReadWrite).ok());

    // 超过 max_slots / max_bytes 上限必须拒绝
    BufferHandle h4;
    CHECK(pool.Acquire(slot_bytes, h4).code() == ErrorCode::RuntimeError);
    CHECK(!h4.Valid());

    // 全部归还后申请 512 KiB, 触发淘汰 2 个旧 256 KiB DMA-BUF 槽位
    h1.Release();
    h2.Release();
    h3.Release();
    CHECK(pool.Stats().in_use_slots == 0 && pool.Stats().idle_slots == 3);

    BufferHandle big;
    CHECK(pool.Acquire(2 * slot_bytes, big).ok());
    CHECK(big.Valid() && big.DmaFd() >= 0);
    CHECK(big.Map().ok() && big.Data() != nullptr);
    CHECK(big.SyncStart(DmaBufSyncMode::Write).ok());
    std::memset(big.Data(), 0x3C, 2 * slot_bytes);
    CHECK(big.SyncEnd(DmaBufSyncMode::Write).ok());
    CHECK(pool.Stats().in_use_slots == 1 && pool.Stats().idle_slots == 1);
    CHECK(pool.Stats().current_bytes == 3 * slot_bytes);
    CHECK(pool.Stats().peak_bytes == 3 * slot_bytes);
}

/**
 * 1. 板端 1,000 次裸 DmaBufAllocator 分配 / 映射 / cache sync / 读写校验 / 释放，
 *    经 ProcessProbe 验证 open_fds_delta == 0 且 vm_rss_delta_kib == 0
 */
void TestDmaBufAllocator1000CyclesZeroLeak() {
    using namespace edgeflow;

    constexpr int kIterations = 1000;
    constexpr std::size_t kBufBytes = 256 * 1024; // 256 KiB

    // 同路径预热 + ScopedDmaBufSync 重复 Begin 拦截验证:
    // 确保所有用到的 .text 代码页与 libc/procfs 缓冲在 before 采样前已全部常驻，避免冷启动 RssFile +4 KiB 假阳性
    {
        DmaBufAllocator warmup_alloc;
        CHECK(DmaBufAllocator::Open(warmup_alloc).ok());
        DmaBuf guard_buf;
        CHECK(warmup_alloc.Allocate(kBufBytes, guard_buf, /*map_immediately=*/true).ok());
        ScopedDmaBufSync sync_guard;
        CHECK(ScopedDmaBufSync::Begin(guard_buf, DmaBufSyncMode::Write, sync_guard).ok());
        CHECK(
            ScopedDmaBufSync::Begin(guard_buf, DmaBufSyncMode::Read, sync_guard).code() ==
            ErrorCode::InvalidArgument
        );
        CHECK(sync_guard.End().ok());
        CHECK(RunDmaBufAllocatorCycle(warmup_alloc, 0, kBufBytes));
    }
    ProcessSample before{};
    CHECK(CollectBaselineProcessSample(before).ok());

    {
        DmaBufAllocator allocator;
        CHECK(DmaBufAllocator::Open(allocator).ok());
        CHECK(allocator.IsOpen());
        CHECK(allocator.HeapPath() == DmaBufAllocator::kDefaultHeapPath);

        for (int iter = 0; iter < kIterations; ++iter) {
            if (!RunDmaBufAllocatorCycle(allocator, iter, kBufBytes)) {
                break;
            }
        }
    }

    ProcessSample after{};
    CHECK(CollectSyncedProcessSample(after).ok());
    const ProcessDelta delta = ProcessProbe::ComputeDelta(before, after);
    std::cout << "[INFO] DmaBufAllocator " << kIterations << " cycles: "
              << "open_fds_delta=" << delta.open_fds_delta
              << ", vm_rss_delta_kib=" << delta.vm_rss_delta_kib
              << ", peak_vm_hwm_kib=" << delta.peak_vm_hwm_kib << '\n';
    CHECK(delta.open_fds_delta == 0);
    CHECK(delta.vm_rss_delta_kib == 0);
}

/**
 * 执行一次完整的 BufferPool(DmaBuf) 复用 / cache sync / 读写校验 / RAII 归还流程
 */
bool RunDmaBufPoolReuseCycle(
    edgeflow::BufferPool& pool,
    int iter,
    std::size_t slot_bytes,
    int expected_fd,
    void* expected_ptr
) {
    using namespace edgeflow;

    BufferHandle handle;
    const Status st = pool.Acquire(slot_bytes, handle);
    CHECK(st.ok());
    if (!st.ok()) {
        return false;
    }
    CHECK(handle.Valid());
    CHECK(handle.DmaFd() == expected_fd);
    CHECK(handle.Data() == expected_ptr);
    CHECK(handle.SizeBytes() == slot_bytes);
    CHECK(handle.CapacityBytes() == slot_bytes);

    const std::uint8_t tag = static_cast<std::uint8_t>((iter * 13 + 3) & 0xFF);
    CHECK(handle.SyncStart(DmaBufSyncMode::Write).ok());
    auto* ptr = static_cast<std::uint8_t*>(handle.Data());
    std::memset(ptr, tag, slot_bytes);
    CHECK(handle.SyncEnd(DmaBufSyncMode::Write).ok());

    CHECK(handle.SyncStart(DmaBufSyncMode::Read).ok());
    CHECK(ptr[0] == tag && ptr[slot_bytes / 2] == tag && ptr[slot_bytes - 1] == tag);
    CHECK(handle.SyncEnd(DmaBufSyncMode::Read).ok());
    return true;
}

/**
 * 2. 板端 DmaBuf BufferPool 1,000 次借出 / 映射 / sync / 读写 / RAII 归还，
 *    验证稳态 100% 复用、有界上限拒绝、延迟映射、空闲淘汰以及全量销毁零泄漏
 */
void TestDmaBufBufferPool1000CyclesAndTeardownZeroLeak() {
    using namespace edgeflow;

    constexpr int kIterations = 1000;
    constexpr std::size_t kSlotBytes = 256 * 1024; // 256 KiB

    // 2.1 稳态 1,000 次复用零增长验收
    {
        BufferPoolConfig cfg;
        cfg.backend = BufferBackend::DmaBuf;
        cfg.max_slots = 4;
        cfg.max_bytes = 4 * 1024 * 1024; // 4 MiB
        cfg.map_dma_buf = true;

        BufferPool pool;
        CHECK(BufferPool::Create(cfg, pool).ok());

        // 预热 1 次分配 + 1 次同路径复用, 使池复用快路径与循环体代码页在 before 采样前全部常驻
        int first_fd = -1;
        void* first_ptr = nullptr;
        {
            BufferHandle warmup_handle;
            CHECK(pool.Acquire(kSlotBytes, warmup_handle).ok());
            CHECK(warmup_handle.Valid());
            CHECK(warmup_handle.Backend() == BufferBackend::DmaBuf);
            first_fd = warmup_handle.DmaFd();
            first_ptr = warmup_handle.Data();
            CHECK(first_fd >= 0 && first_ptr != nullptr);
            CHECK(warmup_handle.SyncStart(DmaBufSyncMode::Write).ok());
            std::memset(first_ptr, 0x11, kSlotBytes);
            CHECK(warmup_handle.SyncEnd(DmaBufSyncMode::Write).ok());
        }
        CHECK(RunDmaBufPoolReuseCycle(pool, 0, kSlotBytes, first_fd, first_ptr));
        const std::size_t reuse_hits_before = pool.Stats().reuse_hits;
        CHECK(reuse_hits_before == 1);

        ProcessSample before{};
        CHECK(CollectBaselineProcessSample(before).ok());

        for (int iter = 0; iter < kIterations; ++iter) {
            if (!RunDmaBufPoolReuseCycle(pool, iter, kSlotBytes, first_fd, first_ptr)) {
                break;
            }
        }

        ProcessSample after{};
        CHECK(CollectSyncedProcessSample(after).ok());
        const ProcessDelta delta = ProcessProbe::ComputeDelta(before, after);
        const BufferPoolStats stats = pool.Stats();

        std::cout << "[INFO] BufferPool(DmaBuf) " << kIterations << " reuse cycles: "
                  << "alloc_count=" << stats.alloc_count
                  << ", reuse_hits=" << stats.reuse_hits
                  << ", in_use_slots=" << stats.in_use_slots
                  << ", idle_slots=" << stats.idle_slots
                  << ", open_fds_delta=" << delta.open_fds_delta
                  << ", vm_rss_delta_kib=" << delta.vm_rss_delta_kib << '\n';

        CHECK(stats.alloc_count == 1);
        CHECK(stats.reuse_hits - reuse_hits_before == static_cast<std::size_t>(kIterations));
        CHECK(stats.in_use_slots == 0);
        CHECK(stats.idle_slots == 1);
        CHECK(stats.current_bytes == kSlotBytes);
        CHECK(stats.peak_bytes == kSlotBytes);
        CHECK(delta.open_fds_delta == 0);
        CHECK(delta.vm_rss_delta_kib == 0);
    }

    // 2.2 延迟映射 + 上限拒绝 + FIFO 淘汰 + 池全量销毁（含 heap fd 与所有 dmabuf fd 释放）零泄漏
    {
        // 同路径预热 1 轮, 避免延迟映射/淘汰/销毁路径的冷代码页在 before..after 之间触发缺页
        RunDmaBufPoolBoundsEvictionTeardown(kSlotBytes);

        ProcessSample before{};
        CHECK(CollectBaselineProcessSample(before).ok());

        RunDmaBufPoolBoundsEvictionTeardown(kSlotBytes);

        ProcessSample after{};
        CHECK(CollectSyncedProcessSample(after).ok());
        const ProcessDelta delta = ProcessProbe::ComputeDelta(before, after);
        std::cout << "[INFO] BufferPool(DmaBuf) bounds+eviction+teardown: "
                  << "open_fds_delta=" << delta.open_fds_delta
                  << ", vm_rss_delta_kib=" << delta.vm_rss_delta_kib << '\n';
        CHECK(delta.open_fds_delta == 0);
        CHECK(delta.vm_rss_delta_kib == 0);
    }
}

/**
 * 3. 板端多线程 DmaBuf BufferPool 并发压测与句柄零泄漏验证
 */
void TestDmaBufPoolConcurrentZeroFdLeak() {
    using namespace edgeflow;

    constexpr std::size_t kMaxSlots = 4;
    constexpr std::size_t kMaxBytes = 2 * 1024 * 1024;
    constexpr int kWorkers = 4;
    constexpr int kItersPerWorker = 100;
    constexpr std::size_t kBufBytes = 128 * 1024;

    ProcessSample before{};
    CHECK(ProcessProbe::CollectSelf(before).ok());

    {
        BufferPoolConfig cfg;
        cfg.backend = BufferBackend::DmaBuf;
        cfg.max_slots = kMaxSlots;
        cfg.max_bytes = kMaxBytes;
        cfg.map_dma_buf = true;

        BufferPool pool;
        CHECK(BufferPool::Create(cfg, pool).ok());

        std::atomic<int> errors{ 0 };
        std::atomic<std::size_t> ok_count{ 0 };
        std::vector<std::thread> workers;
        workers.reserve(kWorkers);

        for (int tid = 0; tid < kWorkers; ++tid) {
            workers.emplace_back([&, tid]() {
                for (int iter = 0; iter < kItersPerWorker; ++iter) {
                    BufferHandle handle;
                    const Status st = pool.Acquire(kBufBytes, handle);
                    if (!st.ok()) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    if (!handle.Valid() || handle.DmaFd() < 0 || handle.Data() == nullptr) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    const std::uint8_t tag = static_cast<std::uint8_t>(((tid + 1) * 19 + iter) & 0xFF);
                    if (!handle.SyncStart(DmaBufSyncMode::Write).ok()) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    auto* ptr = static_cast<std::uint8_t*>(handle.Data());
                    std::memset(ptr, tag, kBufBytes);
                    if (!handle.SyncEnd(DmaBufSyncMode::Write).ok()) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    if (!handle.SyncStart(DmaBufSyncMode::Read).ok()) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    if (ptr[0] != tag || ptr[kBufBytes - 1] != tag) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (!handle.SyncEnd(DmaBufSyncMode::Read).ok()) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    ok_count.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }

        for (auto& w : workers) {
            w.join();
        }

        CHECK(errors.load() == 0);
        CHECK(ok_count.load() == static_cast<std::size_t>(kWorkers * kItersPerWorker));
        const BufferPoolStats stats = pool.Stats();
        CHECK(stats.in_use_slots == 0);
        CHECK(stats.alloc_count <= kMaxSlots);
        CHECK(stats.alloc_count + stats.reuse_hits == ok_count.load());
        CHECK(stats.peak_bytes <= kMaxBytes);
    }

    ProcessSample after{};
    CHECK(ProcessProbe::CollectSelf(after).ok());
    const ProcessDelta delta = ProcessProbe::ComputeDelta(before, after);
    CHECK(delta.open_fds_delta == 0);
}

} // namespace

int main() {
    if (!HasBoardDmaHeap()) {
        std::cout << "[SKIP] DMA heap device unavailable or inaccessible: "
                  << edgeflow::DmaBufAllocator::kDefaultHeapPath
                  << "; skipped on-board DMA-BUF hardware checks\n";
        return 0;
    }

    TestDmaBufAllocator1000CyclesZeroLeak();
    TestDmaBufBufferPool1000CyclesAndTeardownZeroLeak();
    TestDmaBufPoolConcurrentZeroFdLeak();

    if (g_failures == 0) {
        std::cout << "[PASS] all edgeflow_dma_buf_tests passed\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " check(s) failed\n";
    return 1;
}
