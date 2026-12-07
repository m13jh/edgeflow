#include "edgeflow/core/buffer_pool.h"
#include "edgeflow/core/dma_buf.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/scoped_fd.h"
#include "edgeflow/core/status.h"
#include "edgeflow/preprocess/frame.h"

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <memory>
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

bool IsFdClosed(int fd) noexcept {
    errno = 0;
    return ::fcntl(fd, F_GETFD) == -1 && errno == EBADF;
}

bool IsFdOpen(int fd) noexcept {
    return ::fcntl(fd, F_GETFD) != -1;
}

template <typename T>
void MoveAssignSelf(T& value) noexcept {
    T* alias = &value;
    value = std::move(*alias);
}

/**
 * 1. 测试 ScopedFd 构造、移动语义、自重置、Release 与析构自动关闭
 */
void TestScopedFdLifecycleAndMoveSemantics() {
    using namespace edgeflow;

    // 默认构造与负值归一化
    {
        ScopedFd empty;
        CHECK(!empty.Valid());
        CHECK(!static_cast<bool>(empty));
        CHECK(empty.Get() == -1);
        CHECK(empty.Release() == -1);
        empty.Reset();
        empty.Reset(-42);
        CHECK(!empty.Valid());

        ScopedFd neg(-7);
        CHECK(!neg.Valid());
        CHECK(neg.Get() == -1);
    }

    // 使用 pipe 构造真实 FD 验证生命周期与移动语义
    ProcessSample proc_before{};
    CHECK(ProcessProbe::CollectSelf(proc_before).ok());
    {
        int fds1[2] = { -1, -1 };
        CHECK(::pipe(fds1) == 0);
        if (fds1[0] < 0 || fds1[1] < 0) {
            return;
        }
        const int raw_r1 = fds1[0];
        const int raw_w1 = fds1[1];

        ScopedFd r1(raw_r1);
        ScopedFd w1(raw_w1);
        CHECK(r1.Valid() && static_cast<bool>(r1) && r1.Get() == raw_r1);
        CHECK(w1.Valid() && static_cast<bool>(w1) && w1.Get() == raw_w1);

        // 自 Reset 不得误关自身
        r1.Reset(raw_r1);
        CHECK(r1.Valid() && r1.Get() == raw_r1 && IsFdOpen(raw_r1));

        // 移动构造
        ScopedFd r1_moved(std::move(r1));
        CHECK(!r1.Valid() && r1.Get() == -1);
        CHECK(r1_moved.Valid() && r1_moved.Get() == raw_r1 && IsFdOpen(raw_r1));

        // 自移动赋值不得误关自身
        MoveAssignSelf(r1_moved);
        CHECK(r1_moved.Valid() && r1_moved.Get() == raw_r1 && IsFdOpen(raw_r1));

        // 移动赋值先关闭旧 FD 再接管新 FD
        int fds2[2] = { -1, -1 };
        CHECK(::pipe(fds2) == 0);
        if (fds2[0] < 0 || fds2[1] < 0) {
            return;
        }
        const int raw_r2 = fds2[0];
        const int raw_w2 = fds2[1];
        ScopedFd r2(raw_r2);
        ScopedFd w2(raw_w2);

        r1_moved = std::move(r2);
        CHECK(!r2.Valid() && r2.Get() == -1);
        CHECK(r1_moved.Valid() && r1_moved.Get() == raw_r2);
        CHECK(IsFdClosed(raw_r1));
        CHECK(IsFdOpen(raw_r2));

        // Release 交出所有权但不关闭
        const int detached = w2.Release();
        CHECK(detached == raw_w2);
        CHECK(!w2.Valid() && w2.Get() == -1);
        CHECK(IsFdOpen(raw_w2));
        {
            ScopedFd adopter(detached);
            CHECK(adopter.Valid() && adopter.Get() == raw_w2);
        }
        CHECK(IsFdClosed(raw_w2));

        // Reset(-1) 立即关闭并幂等
        w1.Reset();
        CHECK(!w1.Valid() && IsFdClosed(raw_w1));
        w1.Reset();
        CHECK(!w1.Valid());
    }

    // 批量创建并析构 32 组 pipe, 验证 FD 零泄漏
    for (int i = 0; i < 32; ++i) {
        int pair[2] = { -1, -1 };
        CHECK(::pipe(pair) == 0);
        ScopedFd a(pair[0]);
        ScopedFd b(pair[1]);
        CHECK(a.Valid() && b.Valid());
    }
    ProcessSample proc_after{};
    CHECK(ProcessProbe::CollectSelf(proc_after).ok());
    const ProcessDelta delta = ProcessProbe::ComputeDelta(proc_before, proc_after);
    CHECK(delta.open_fds_delta == 0);
}

/**
 * 2. 测试 DmaBuf / ScopedDmaBufSync / DmaBufAllocator 的离线错误路径与移动语义
 */
void TestDmaBufOfflineErrorPaths() {
    using namespace edgeflow;

    // 空 DmaBuf 状态与操作拦截
    {
        DmaBuf empty;
        CHECK(!empty.Valid());
        CHECK(empty.Fd() == -1);
        CHECK(empty.SizeBytes() == 0);
        CHECK(!empty.IsMapped());
        CHECK(empty.Data() == nullptr);
        CHECK(std::as_const(empty).Data() == nullptr);

        CHECK(empty.Map().code() == ErrorCode::RuntimeError);
        CHECK(empty.SyncStart(DmaBufSyncMode::Read).code() == ErrorCode::RuntimeError);
        CHECK(empty.SyncEnd(DmaBufSyncMode::Write).code() == ErrorCode::RuntimeError);
        empty.Unmap();
        empty.Reset();
        CHECK(!empty.Valid());

        ScopedDmaBufSync guard;
        CHECK(guard.End().ok());
        CHECK(ScopedDmaBufSync::Begin(empty, DmaBufSyncMode::ReadWrite, guard).code() == ErrorCode::RuntimeError);
        CHECK(guard.End().ok());
    }

    // 未打开或错误路径下的 DmaBufAllocator
    ProcessSample proc_before{};
    CHECK(ProcessProbe::CollectSelf(proc_before).ok());
    {
        DmaBufAllocator alloc;
        CHECK(!alloc.IsOpen());
        CHECK(alloc.HeapPath().empty());
        alloc.Reset();

        DmaBuf buf;
        CHECK(alloc.Allocate(4096, buf).code() == ErrorCode::RuntimeError);
        CHECK(!buf.Valid());

        CHECK(DmaBufAllocator::Open(alloc, "").code() == ErrorCode::InvalidArgument);
        CHECK(!alloc.IsOpen());

        CHECK(
            DmaBufAllocator::Open(alloc, "/dev/dma_heap/edgeflow_nonexistent_heap_99999").code() ==
            ErrorCode::NotFound
        );
        CHECK(!alloc.IsOpen());

        // 打开 /dev/null 模拟非 dma_heap 设备节点: Open 成功, Allocate 必须返回对应错误且不污染 out
        CHECK(DmaBufAllocator::Open(alloc, "/dev/null").ok());
        CHECK(alloc.IsOpen());
        CHECK(alloc.HeapPath() == "/dev/null");

        CHECK(alloc.Allocate(0, buf).code() == ErrorCode::InvalidArgument);
        CHECK(alloc.Allocate(4096, buf).code() == ErrorCode::IoError);
        CHECK(!buf.Valid());

        // 再次 Open 失败时不得破坏原已打开的 allocator
        CHECK(
            DmaBufAllocator::Open(alloc, "/dev/dma_heap/edgeflow_nonexistent_heap_99999").code() ==
            ErrorCode::NotFound
        );
        CHECK(alloc.IsOpen());
        CHECK(alloc.HeapPath() == "/dev/null");

        // 移动构造、移动赋值与 Reset
        DmaBufAllocator moved(std::move(alloc));
        CHECK(!alloc.IsOpen() && alloc.HeapPath().empty());
        CHECK(moved.IsOpen() && moved.HeapPath() == "/dev/null");

        DmaBufAllocator assigned;
        assigned = std::move(moved);
        CHECK(!moved.IsOpen() && moved.HeapPath().empty());
        CHECK(assigned.IsOpen() && assigned.HeapPath() == "/dev/null");

        assigned.Reset();
        CHECK(!assigned.IsOpen() && assigned.HeapPath().empty());
    }
    ProcessSample proc_after{};
    CHECK(ProcessProbe::CollectSelf(proc_after).ok());
    CHECK(ProcessProbe::ComputeDelta(proc_before, proc_after).open_fds_delta == 0);
}

/**
 * 3. 测试 Host BufferPool 配置校验、复用命中、best-fit 选择、移动语义与统计指标
 */
void TestHostBufferPoolConfigAndReuse() {
    using namespace edgeflow;

    // 非法配置拦截
    {
        BufferPool pool;
        BufferPoolConfig cfg;
        cfg.backend = BufferBackend::Host;
        cfg.max_slots = 0;
        cfg.max_bytes = 1024;
        CHECK(BufferPool::Create(cfg, pool).code() == ErrorCode::InvalidArgument);
        CHECK(!pool.IsInitialized());

        cfg.max_slots = 4;
        cfg.max_bytes = 0;
        CHECK(BufferPool::Create(cfg, pool).code() == ErrorCode::InvalidArgument);

        cfg.backend = BufferBackend::DmaBuf;
        cfg.max_bytes = 1024;
        cfg.dma_heap_path.clear();
        CHECK(BufferPool::Create(cfg, pool).code() == ErrorCode::InvalidArgument);

        cfg.backend = static_cast<BufferBackend>(99);
        cfg.dma_heap_path = DmaBufAllocator::kDefaultHeapPath;
        CHECK(BufferPool::Create(cfg, pool).code() == ErrorCode::InvalidArgument);

        // 未初始化池拦截与安全空操作
        BufferHandle h;
        CHECK(pool.Acquire(64, h).code() == ErrorCode::RuntimeError);
        CHECK(!h.Valid() && !static_cast<bool>(h));
        CHECK(h.Map().code() == ErrorCode::RuntimeError);
        CHECK(h.SyncStart(DmaBufSyncMode::Read).code() == ErrorCode::RuntimeError);
        CHECK(h.SyncEnd(DmaBufSyncMode::Write).code() == ErrorCode::RuntimeError);
        CHECK(h.DmaFd() == -1 && h.Data() == nullptr && h.SizeBytes() == 0 && h.CapacityBytes() == 0);
        const BufferPoolStats empty_stats = pool.Stats();
        CHECK(empty_stats.alloc_count == 0 && empty_stats.reuse_hits == 0);
        CHECK(empty_stats.in_use_slots == 0 && empty_stats.idle_slots == 0);
        CHECK(empty_stats.current_bytes == 0 && empty_stats.peak_bytes == 0);
        pool.TrimIdle();
        pool.Reset();
    }

    // 正常 Host 池复用、移动语义与统计
    BufferPoolConfig cfg;
    cfg.backend = BufferBackend::Host;
    cfg.max_slots = 4;
    cfg.max_bytes = 4096;

    BufferPool pool;
    CHECK(BufferPool::Create(cfg, pool).ok());
    CHECK(pool.IsInitialized());

    BufferHandle h1;
    CHECK(pool.Acquire(0, h1).code() == ErrorCode::InvalidArgument);
    CHECK(!h1.Valid());
    CHECK(pool.Stats().alloc_count == 0);

    CHECK(pool.Acquire(512, h1).ok());
    CHECK(h1.Valid() && static_cast<bool>(h1));
    CHECK(h1.Backend() == BufferBackend::Host);
    CHECK(h1.SizeBytes() == 512);
    CHECK(h1.CapacityBytes() == 512);
    CHECK(h1.Data() != nullptr && std::as_const(h1).Data() == h1.Data());
    CHECK(h1.DmaFd() == -1);
    CHECK(h1.Map().ok());
    CHECK(h1.SyncStart(DmaBufSyncMode::Write).ok());
    CHECK(h1.SyncEnd(DmaBufSyncMode::Write).ok());

    void* const first_ptr = h1.Data();
    std::memset(first_ptr, 0x5A, 512);

    {
        const BufferPoolStats s = pool.Stats();
        CHECK(s.alloc_count == 1);
        CHECK(s.reuse_hits == 0);
        CHECK(s.in_use_slots == 1);
        CHECK(s.idle_slots == 0);
        CHECK(s.current_bytes == 512);
        CHECK(s.peak_bytes == 512);
    }

    // BufferHandle 移动构造 / 移动赋值期间不得提前或重复归还
    BufferHandle h2(std::move(h1));
    CHECK(!h1.Valid() && h1.SizeBytes() == 0 && h1.CapacityBytes() == 0 && h1.Data() == nullptr);
    CHECK(h2.Valid() && h2.Data() == first_ptr && h2.SizeBytes() == 512);
    CHECK(pool.Stats().in_use_slots == 1 && pool.Stats().idle_slots == 0);

    MoveAssignSelf(h2);
    CHECK(h2.Valid() && h2.Data() == first_ptr);

    BufferHandle h3;
    h3 = std::move(h2);
    CHECK(!h2.Valid() && h3.Valid() && h3.Data() == first_ptr);
    CHECK(pool.Stats().in_use_slots == 1 && pool.Stats().idle_slots == 0);

    // 显式归还并验证幂等
    h3.Release();
    h3.Release();
    CHECK(!h3.Valid());
    {
        const BufferPoolStats s = pool.Stats();
        CHECK(s.alloc_count == 1);
        CHECK(s.reuse_hits == 0);
        CHECK(s.in_use_slots == 0);
        CHECK(s.idle_slots == 1);
        CHECK(s.current_bytes == 512);
        CHECK(s.peak_bytes == 512);
    }

    // 再次借出相同尺寸: 精确复用同一地址
    BufferHandle h4;
    CHECK(pool.Acquire(512, h4).ok());
    CHECK(h4.Data() == first_ptr);
    CHECK(h4.SizeBytes() == 512 && h4.CapacityBytes() == 512);
    {
        const BufferPoolStats s = pool.Stats();
        CHECK(s.alloc_count == 1);
        CHECK(s.reuse_hits == 1);
        CHECK(s.in_use_slots == 1);
        CHECK(s.idle_slots == 0);
        CHECK(s.current_bytes == 512);
        CHECK(s.peak_bytes == 512);
    }

    // 归还后借出更小尺寸: 复用 512B 槽位, SizeBytes=200, CapacityBytes=512
    h4.Release();
    BufferHandle h5;
    CHECK(pool.Acquire(200, h5).ok());
    CHECK(h5.Data() == first_ptr);
    CHECK(h5.SizeBytes() == 200);
    CHECK(h5.CapacityBytes() == 512);
    CHECK(pool.Stats().alloc_count == 1 && pool.Stats().reuse_hits == 2);

    // 同时借出第二个更大槽位 1024B, 全部归还后测试 best-fit 选择
    BufferHandle h6;
    CHECK(pool.Acquire(1024, h6).ok());
    void* const big_ptr = h6.Data();
    CHECK(big_ptr != first_ptr);
    CHECK(pool.Stats().alloc_count == 2);
    CHECK(pool.Stats().current_bytes == 1536);
    CHECK(pool.Stats().peak_bytes == 1536);

    // 先归还大槽位, 再归还小槽位, 确保 best-fit 不是靠顺序碰巧命中
    h6.Release();
    h5.Release();
    CHECK(pool.Stats().idle_slots == 2);

    BufferHandle best_small;
    CHECK(pool.Acquire(300, best_small).ok());
    CHECK(best_small.Data() == first_ptr);
    CHECK(best_small.SizeBytes() == 300 && best_small.CapacityBytes() == 512);

    BufferHandle best_big;
    CHECK(pool.Acquire(800, best_big).ok());
    CHECK(best_big.Data() == big_ptr);
    CHECK(best_big.SizeBytes() == 800 && best_big.CapacityBytes() == 1024);

    // 对已有有效句柄再次 Acquire 覆盖: 成功后旧槽位自动归还
    CHECK(pool.Acquire(128, best_small).ok());
    CHECK(pool.Stats().in_use_slots == 2 && pool.Stats().idle_slots == 1);

    best_small.Release();
    best_big.Release();
    CHECK(pool.Stats().in_use_slots == 0 && pool.Stats().idle_slots == 3);

    // TrimIdle 释放所有空闲槽位, 保留历史峰值和累计计数
    const std::size_t peak_before_trim = pool.Stats().peak_bytes;
    pool.TrimIdle();
    {
        const BufferPoolStats s = pool.Stats();
        CHECK(s.in_use_slots == 0);
        CHECK(s.idle_slots == 0);
        CHECK(s.current_bytes == 0);
        CHECK(s.peak_bytes == peak_before_trim);
        CHECK(s.alloc_count == 3);
    }

    // BufferPool 移动语义
    BufferPool moved_pool(std::move(pool));
    CHECK(!pool.IsInitialized());
    CHECK(moved_pool.IsInitialized());
    CHECK(moved_pool.Stats().peak_bytes == peak_before_trim);
}

/**
 * 4. 测试有界上限拒绝 (max_slots / max_bytes) 与 FIFO 空闲槽位淘汰
 */
void TestHostBufferPoolBoundsAndEviction() {
    using namespace edgeflow;

    // 4.1 槽位数上限拒绝
    {
        BufferPoolConfig cfg;
        cfg.backend = BufferBackend::Host;
        cfg.max_slots = 3;
        cfg.max_bytes = 4096;

        BufferPool pool;
        CHECK(BufferPool::Create(cfg, pool).ok());

        BufferHandle h1;
        BufferHandle h2;
        BufferHandle h3;
        CHECK(pool.Acquire(512, h1).ok());
        CHECK(pool.Acquire(512, h2).ok());
        CHECK(pool.Acquire(512, h3).ok());

        // 达到 max_slots=3 时拒绝第 4 个, 且不污染统计和出参
        BufferHandle h4;
        CHECK(pool.Acquire(512, h4).code() == ErrorCode::RuntimeError);
        CHECK(!h4.Valid());
        {
            const BufferPoolStats s = pool.Stats();
            CHECK(s.alloc_count == 3);
            CHECK(s.reuse_hits == 0);
            CHECK(s.in_use_slots == 3);
            CHECK(s.idle_slots == 0);
            CHECK(s.current_bytes == 1536);
            CHECK(s.peak_bytes == 1536);
        }

        // 覆盖已有有效句柄失败时不得破坏原句柄
        void* const keep_ptr = h1.Data();
        CHECK(pool.Acquire(512, h1).code() == ErrorCode::RuntimeError);
        CHECK(h1.Valid() && h1.Data() == keep_ptr);

        // 归还 1 个槽位后可立即复用成功
        h2.Release();
        CHECK(pool.Acquire(512, h4).ok());
        CHECK(h4.Valid());
        CHECK(pool.Stats().reuse_hits == 1 && pool.Stats().in_use_slots == 3);
    }

    // 4.2 字节上限拒绝 (单次超限 + 累计超限)
    {
        BufferPoolConfig cfg;
        cfg.backend = BufferBackend::Host;
        cfg.max_slots = 8;
        cfg.max_bytes = 1024;

        BufferPool pool;
        CHECK(BufferPool::Create(cfg, pool).ok());

        BufferHandle too_big;
        CHECK(pool.Acquire(1025, too_big).code() == ErrorCode::InvalidArgument);
        CHECK(!too_big.Valid());
        CHECK(pool.Stats().alloc_count == 0 && pool.Stats().current_bytes == 0);

        BufferHandle h1;
        CHECK(pool.Acquire(600, h1).ok());

        BufferHandle h2;
        CHECK(pool.Acquire(425, h2).code() == ErrorCode::RuntimeError);
        CHECK(!h2.Valid());
        CHECK(pool.Stats().alloc_count == 1 && pool.Stats().current_bytes == 600);

        CHECK(pool.Acquire(424, h2).ok());
        CHECK(pool.Stats().alloc_count == 2);
        CHECK(pool.Stats().current_bytes == 1024);
        CHECK(pool.Stats().peak_bytes == 1024);

        BufferHandle h3;
        CHECK(pool.Acquire(1, h3).code() == ErrorCode::RuntimeError);
        CHECK(!h3.Valid());
    }

    // 4.3 空闲槽位 FIFO 淘汰: 切换分辨率/大块请求不被旧空闲小块卡死
    {
        BufferPoolConfig cfg;
        cfg.backend = BufferBackend::Host;
        cfg.max_slots = 3;
        cfg.max_bytes = 1000;

        BufferPool pool;
        CHECK(BufferPool::Create(cfg, pool).ok());

        {
            BufferHandle a;
            BufferHandle b;
            BufferHandle c;
            CHECK(pool.Acquire(300, a).ok());
            CHECK(pool.Acquire(300, b).ok());
            CHECK(pool.Acquire(300, c).ok());
            CHECK(pool.Stats().current_bytes == 900);
            CHECK(pool.Stats().peak_bytes == 900);
        }
        CHECK(pool.Stats().in_use_slots == 0 && pool.Stats().idle_slots == 3);

        // 请求 500B: 需要淘汰 2 个旧 300B 空闲槽位, 剩余 1 个 300B 空闲 + 1 个 500B 在用 = 800B <= 1000B
        BufferHandle big;
        CHECK(pool.Acquire(500, big).ok());
        CHECK(big.Valid() && big.SizeBytes() == 500 && big.CapacityBytes() == 500);
        {
            const BufferPoolStats s = pool.Stats();
            CHECK(s.in_use_slots == 1);
            CHECK(s.idle_slots == 1);
            CHECK(s.current_bytes == 800);
            CHECK(s.peak_bytes == 900);
            CHECK(s.alloc_count == 4);
        }

        // 在用 500B 时再请求 600B: 即使清空空闲也超 1000B, 必须拒绝且保持现有状态完整
        BufferHandle over;
        CHECK(pool.Acquire(600, over).code() == ErrorCode::RuntimeError);
        CHECK(!over.Valid());
        CHECK(pool.Stats().in_use_slots == 1 && pool.Stats().idle_slots == 1);
    }

    // 4.4 极大 max_slots (exceeds vector::max_size) 安全报错不崩溃
    {
        BufferPoolConfig cfg;
        cfg.backend = BufferBackend::Host;
        cfg.max_slots = std::numeric_limits<std::size_t>::max();
        cfg.max_bytes = 1024;
        BufferPool pool;
        const Status status = BufferPool::Create(cfg, pool);
        CHECK(!status.ok());
        CHECK(!pool.IsInitialized());
    }
}

/**
 * 5. 测试池先于句柄销毁的生命周期安全，以及 IntoSharedOwner + Frame::FromExternalHost 联调
 */
void TestPoolOutliveAndFrameBridge() {
    using namespace edgeflow;

    // 5.1 池先析构/Reset, 外部借出的 BufferHandle 依然安全可用且析构不崩
    {
        BufferHandle lingering;
        {
            BufferPoolConfig cfg;
            cfg.backend = BufferBackend::Host;
            cfg.max_slots = 2;
            cfg.max_bytes = 2048;

            BufferPool pool;
            CHECK(BufferPool::Create(cfg, pool).ok());
            CHECK(pool.Acquire(256, lingering).ok());
            std::memset(lingering.Data(), 0xCC, 256);
            pool.Reset();
            CHECK(!pool.IsInitialized());
        }
        CHECK(lingering.Valid());
        const auto* bytes = static_cast<const std::uint8_t*>(lingering.Data());
        CHECK(bytes != nullptr && bytes[0] == 0xCC && bytes[255] == 0xCC);
        lingering.Release();
        CHECK(!lingering.Valid());
    }

    // 5.2 空句柄 IntoSharedOwner 返回空 shared_ptr
    {
        BufferHandle empty;
        CHECK(empty.IntoSharedOwner() == nullptr);
    }

    // 5.3 借出池槽位 -> IntoSharedOwner -> Frame::FromExternalHost -> Frame 析构自动归还槽位
    {
        BufferPoolConfig cfg;
        cfg.backend = BufferBackend::Host;
        cfg.max_slots = 2;
        cfg.max_bytes = 4096;

        BufferPool pool;
        CHECK(BufferPool::Create(cfg, pool).ok());

        const FrameDesc desc{ 16, 8, PixelFormat::RGB888, 0, 0 };
        const std::size_t frame_bytes = desc.RequiredByteSize();
        CHECK(frame_bytes == 384);

        void* pooled_ptr = nullptr;
        {
            BufferHandle handle;
            CHECK(pool.Acquire(frame_bytes, handle).ok());
            pooled_ptr = handle.Data();
            const std::size_t bytes = handle.SizeBytes();
            std::shared_ptr<void> owner = handle.IntoSharedOwner();
            CHECK(!handle.Valid());
            CHECK(owner != nullptr);
            CHECK(pool.Stats().in_use_slots == 1);

            Frame frame;
            CHECK(Frame::FromExternalHost(desc, pooled_ptr, bytes, std::move(owner), frame, 12345ULL).ok());
            CHECK(frame.Validate().ok());
            CHECK(frame.IsOwned() && frame.IsWritable());
            CHECK(frame.Data() == static_cast<const std::uint8_t*>(pooled_ptr));
            frame.MutableData()[0] = 0x11;
            frame.MutableData()[frame_bytes - 1] = 0x22;
            CHECK(pool.Stats().in_use_slots == 1 && pool.Stats().idle_slots == 0);
        }

        // Frame 离开作用域后, 槽位自动归还并可被下次复用
        CHECK(pool.Stats().in_use_slots == 0 && pool.Stats().idle_slots == 1);
        BufferHandle reused;
        CHECK(pool.Acquire(frame_bytes, reused).ok());
        CHECK(reused.Data() == pooled_ptr);
        CHECK(pool.Stats().reuse_hits == 1);
    }
}

/**
 * 6. 测试多线程并发 Acquire / 读写校验 / Release / TrimIdle 线程安全与硬上限不变量
 */
void TestHostBufferPoolConcurrentStress() {
    using namespace edgeflow;

    constexpr std::size_t kMaxSlots = 4;
    constexpr std::size_t kMaxBytes = 8 * 1024;
    constexpr int kWorkers = 6;
    constexpr int kItersPerWorker = 300;
    constexpr std::size_t kSizes[4] = { 256, 512, 1024, 2048 };

    BufferPoolConfig cfg;
    cfg.backend = BufferBackend::Host;
    cfg.max_slots = kMaxSlots;
    cfg.max_bytes = kMaxBytes;

    BufferPool pool;
    CHECK(BufferPool::Create(cfg, pool).ok());

    std::atomic<std::size_t> total_ok{ 0 };
    std::atomic<std::size_t> total_rejected{ 0 };
    std::atomic<int> thread_errors{ 0 };
    std::atomic<bool> stop_trimmer{ false };

    std::thread trimmer([&]() {
        while (!stop_trimmer.load(std::memory_order_relaxed)) {
            pool.TrimIdle();
            const BufferPoolStats s = pool.Stats();
            if (s.in_use_slots + s.idle_slots > kMaxSlots ||
                s.current_bytes > kMaxBytes ||
                s.peak_bytes > kMaxBytes) {
                thread_errors.fetch_add(1, std::memory_order_relaxed);
            }
            std::this_thread::yield();
        }
    });

    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int tid = 0; tid < kWorkers; ++tid) {
        workers.emplace_back([&, tid]() {
            for (int iter = 0; iter < kItersPerWorker; ++iter) {
                const std::size_t req_size = kSizes[(static_cast<std::size_t>(tid) + static_cast<std::size_t>(iter)) % 4];
                BufferHandle handle;
                const Status st = pool.Acquire(req_size, handle);
                if (!st.ok()) {
                    if (st.code() != ErrorCode::RuntimeError) {
                        thread_errors.fetch_add(1, std::memory_order_relaxed);
                    }
                    total_rejected.fetch_add(1, std::memory_order_relaxed);
                    std::this_thread::yield();
                    continue;
                }
                if (!handle.Valid() || handle.SizeBytes() != req_size ||
                    handle.CapacityBytes() < req_size || handle.Data() == nullptr) {
                    thread_errors.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }

                // 写入本线程独占标记并校验无跨线程踩踏
                const std::uint8_t tag = static_cast<std::uint8_t>(((tid + 1) * 37 + iter) & 0xFF);
                auto* ptr = static_cast<std::uint8_t*>(handle.Data());
                std::memset(ptr, tag, req_size);
                std::this_thread::yield();
                if (ptr[0] != tag || ptr[req_size / 2] != tag || ptr[req_size - 1] != tag) {
                    thread_errors.fetch_add(1, std::memory_order_relaxed);
                }
                total_ok.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (auto& worker : workers) {
        worker.join();
    }
    stop_trimmer.store(true, std::memory_order_relaxed);
    trimmer.join();

    CHECK(thread_errors.load() == 0);
    CHECK(total_ok.load() > 0);
    CHECK(total_ok.load() + total_rejected.load() == static_cast<std::size_t>(kWorkers * kItersPerWorker));

    const BufferPoolStats final_stats = pool.Stats();
    CHECK(final_stats.in_use_slots == 0);
    CHECK(final_stats.idle_slots <= kMaxSlots);
    CHECK(final_stats.current_bytes <= kMaxBytes);
    CHECK(final_stats.peak_bytes <= kMaxBytes);
    CHECK(final_stats.alloc_count + final_stats.reuse_hits == total_ok.load());
}

} // namespace

int main() {
    TestScopedFdLifecycleAndMoveSemantics();
    TestDmaBufOfflineErrorPaths();
    TestHostBufferPoolConfigAndReuse();
    TestHostBufferPoolBoundsAndEviction();
    TestPoolOutliveAndFrameBridge();
    TestHostBufferPoolConcurrentStress();

    if (g_failures == 0) {
        std::cout << "[PASS] all edgeflow_buffer_pool_tests passed\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " check(s) failed\n";
    return 1;
}
