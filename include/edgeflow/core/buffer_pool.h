//
// 指定的 BufferPool 是按需分配, 达到上限后停止增长的缓冲池,
// 不是在 Create() 时就一次性分配所有缓冲区, 初始化阶段只预留槽位容器空间

#pragma once

#include "edgeflow/core/dma_buf.h"
#include "edgeflow/core/status.h"
#include <atomic>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>

namespace edgeflow {

// 区分 CPU 内存和 DmaBuf 内存
enum class BufferBackend {
    Host = 0, // CPU 内存
    DmaBuf    // DmaBuf 内存
};

// 定义缓冲池配置与资源上限
struct BufferPoolConfig {
    BufferBackend backend = BufferBackend::Host;                   // 内存类型
    std::size_t max_slots = 0;                                     // 最大槽位数
    std::size_t max_bytes = 0;                                     // 最大字节数
    std::string dma_heap_path = DmaBufAllocator::kDefaultHeapPath; // dma_heap 路劲
    bool map_dma_buf = true;                                       // dma 内存映射

    Status Valid() const;
};

// 记录分配, 复用和占用情况
struct BufferPoolStats {
    std::size_t alloc_count = 0;   // 向底层申请新内存的次数
    std::size_t reuse_hits = 0;    // 复用成功次数
    std::size_t in_use_slots = 0;  // 正在使用的槽位数
    std::size_t idle_slots = 0;    // 空闲的槽位数
    std::size_t current_bytes = 0; // 当前使用的总内存, 不是容量, current_bytes <= max_bytes
    std::size_t peak_bytes = 0;    // 内存峰值
};

// 前置声明, 隐藏内部实现
namespace detail {

struct Slot;
class PoolState;

} // namespace detail

class BufferPool;

// 调用方持有的独占借用句柄
class BufferHandle {
public:
    BufferHandle() noexcept;
    ~BufferHandle() noexcept;

    BufferHandle(const BufferHandle&) = delete;
    BufferHandle& operator=(const BufferHandle&) = delete;
    BufferHandle(BufferHandle&& other) noexcept;
    BufferHandle& operator=(BufferHandle&& other) noexcept;

    bool Valid() const noexcept;
    explicit operator bool() const noexcept;
    BufferBackend Backend() const noexcept;
    std::size_t SizeBytes() const noexcept;
    // 槽位占据的字节数
    std::size_t CapacityBytes() const noexcept;

    void* Data() noexcept;
    const void* Data() const noexcept;

    int DmaFd() const noexcept;
    Status Map();
    Status SyncStart(DmaBufSyncMode mode) const;
    Status SyncEnd(DmaBufSyncMode mode) const;

    void Release() noexcept;
    std::shared_ptr<void> IntoSharedOwner();

private:
    friend class BufferPool;
    std::unique_ptr<detail::Slot> slot_;    // 管理的槽位
    std::weak_ptr<detail::PoolState> pool_; // 内存池的存活状态
    std::size_t size_bytes_ = 0;            // 该槽位真实大小
};

class BufferPool {
public:
    BufferPool() noexcept = default;
    ~BufferPool() noexcept = default;

    BufferPool(const BufferPool&) = delete;
    BufferPool& operator=(const BufferPool&) = delete;
    BufferPool(BufferPool&& other) noexcept
        : state_(std::atomic_exchange(&other.state_, std::shared_ptr<detail::PoolState>{})) {}
    BufferPool& operator=(BufferPool&& other) noexcept {
        if (this != &other) {
            auto next = std::atomic_exchange(&other.state_, std::shared_ptr<detail::PoolState>{});
            std::atomic_exchange(&state_, std::move(next));
        }
        return *this;
    }

    static Status Create(const BufferPoolConfig& config, BufferPool& out);
    bool IsInitialized() const noexcept;
    Status Acquire(std::size_t size_bytes, BufferHandle& out);
    BufferPoolStats Stats() const noexcept;
    void TrimIdle() noexcept;
    void Reset() noexcept;

private:
    std::shared_ptr<detail::PoolState> state_;
};

} // namespace edgeflow