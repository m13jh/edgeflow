#include "edgeflow/core/buffer_pool.h"
#include "edgeflow/core/dma_buf.h"
#include "edgeflow/core/status.h"
#include <atomic>
#include <cassert>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace edgeflow {

/*******************BufferPoolConfig start*******************/

Status BufferPoolConfig::Valid() const {
    if (backend != BufferBackend::Host && backend != BufferBackend::DmaBuf) {
        return Status::InvalidArgument("invalid buffer backend");
    }
    if (max_slots == 0 || max_bytes == 0) {
        return Status::InvalidArgument("buffer pool limits must be positive");
    }
    if (backend == BufferBackend::DmaBuf && dma_heap_path.empty()) {
        return Status::InvalidArgument("DMA heap path is empty");
    }
    return Status::Ok();
}

namespace detail {

struct Slot {
    BufferBackend backend = BufferBackend::Host; // 内存类型
    std::size_t capacity = 0;                    // 槽位容量
    std::unique_ptr<std::uint8_t[]> host;        // CPU 内存
    DmaBuf dma;                                  // DMA 内存
    std::unique_ptr<Slot> retire_next;           // 指向下一个待销毁的 slot
};

class PoolState {
public:
    explicit PoolState(const BufferPoolConfig& config)
        : config_(config) {}

    Status Init() {
        // DmaBuf 打开相关设备
        idle_slots_.reserve(config_.max_slots);
        if (config_.backend == BufferBackend::DmaBuf) {
            return DmaBufAllocator::Open(allocator_, config_.dma_heap_path);
        }
        return Status::Ok();
    }

    // 申请内存
    Status Acquire(std::size_t size_bytes, std::unique_ptr<Slot>& out) {
        try {
            if (size_bytes == 0) {
                return Status::InvalidArgument("buffer size must be positive");
            }
            if (size_bytes > config_.max_bytes) {
                return Status::InvalidArgument("buffer size exceeds max_bytes");
            }
            // 快路径: 只持有主锁, 不经过慢路径锁, 不分配内存
            {
                // 加锁, 防止多线程下不同线程找到同一个 slot
                std::lock_guard<std::mutex> lock(mutex_);
                if (auto slot = TryReuseLocked(size_bytes)) {
                    out = std::move(slot);
                    return Status::Ok();
                }
            }
            // 防止线程 A 摘出的旧槽位尚未释放时, 线程 B 就开始新分配
            // 仅串行化摘除, 销毁, 预留阶段, 实际底层分配仍可并行
            std::unique_ptr<Slot> to_destroy;
            {
                // 保护缓冲池内部容器, 计数器和资源状态
                std::lock_guard<std::mutex> retire_lock(retire_mutex_);
                {
                    // 保护慢路径中的淘汰, 预留和实际销毁过程
                    std::lock_guard<std::mutex> lock(mutex_);
                    // 第一次释放 mutex_ 和第二次获得 mutex_ 之间, 缓冲池状态可能发生变化, 再次尝试复用
                    if (auto slot = TryReuseLocked(size_bytes)) {
                        out = std::move(slot);
                        return Status::Ok();
                    }
                    const std::size_t active_slots = in_use_slots_ + reserved_slots_;
                    const std::size_t active_bytes = in_use_bytes_ + reserved_bytes_;
                    if (
                        active_slots >= config_.max_slots ||
                        active_bytes > config_.max_bytes - size_bytes
                    ) {
                        return Status::RuntimeError("buffer pool limit reached");
                    }
                    // 无合适空闲槽位, 按 FIFO 淘汰, 直到新申请满足两个预算
                    // (1). 是否要销毁腾出空闲槽位, (2). 是否要销毁腾出空闲内存
                    while (
                        idle_slots_.size() >= config_.max_slots - active_slots ||
                        idle_bytes_ > config_.max_bytes - size_bytes - active_bytes
                    ) {
                        RetireOldestLocked(to_destroy);
                    }
                    // 有足够资源, 预留内存和槽位
                    ++reserved_slots_;
                    reserved_bytes_ += size_bytes;
                    CheckLocked();
                }
                // 主锁已释放, 先销毁被淘汰的 Host, DMA-BUF 资源
                DestroyRetired(to_destroy);
            }
            // 必须在分配前建立回滚守卫, 失败, 异常均撤销预留
            // 也可以一直持有互斥锁, 直到内存分配结束, 但这会降低并发性能
            Reservation reservation(*this, size_bytes);
            std::unique_ptr<Slot> slot;
            Status status = AllocateSlot(size_bytes, slot);
            if (!status.ok()) {
                return status;
            }
            // 底层分配成功后, 预留额度转化为正式借出额度
            reservation.Commit();
            out = std::move(slot);
            return Status::Ok();
        } catch (const std::bad_alloc&) {
            return Status::RuntimeError("out of memory");
        }
    }

    // 释放槽位
    void ReturnSlot(std::unique_ptr<Slot> slot) noexcept {
        if (!slot) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        const std::size_t capacity = slot->capacity;
        // 正在使用的 slot 和 bytes 要大于要释放的 slot 的大小
        assert(in_use_slots_ > 0 && in_use_bytes_ >= capacity);
        assert(idle_slots_.size() < idle_slots_.capacity());
        --in_use_slots_;
        in_use_bytes_ -= capacity;
        idle_bytes_ += capacity;
        idle_slots_.push_back(std::move(slot));
        CheckLocked();
    }

    // 当前内存池的使用情况
    BufferPoolStats Stats() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return { alloc_count_, reuse_hits_, in_use_slots_, idle_slots_.size(), in_use_bytes_ + idle_bytes_, peak_bytes_ };
    }

    // 释放槽位和内存
    void TrimIdle() noexcept {
        std::unique_ptr<Slot> to_destroy;
        std::lock_guard<std::mutex> retire_lock(retire_mutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            // 从尾部摘除避免逐次 erase(front) 的 O(n^2) 搬移
            while (!idle_slots_.empty()) {
                auto slot = std::move(idle_slots_.back());
                idle_slots_.pop_back();
                idle_bytes_ -= slot->capacity;
                LinkRetired(to_destroy, std::move(slot));
            }
            CheckLocked();
        }
        // 正式销毁物理内存
        DestroyRetired(to_destroy);
    }

private:
    // 只在主锁 mutex_ 内调用, 等容量时保留最早归还的槽位优先权
    std::unique_ptr<Slot> TryReuseLocked(std::size_t size_bytes) noexcept {
        auto best = idle_slots_.end();
        for (auto it = idle_slots_.begin(); it != idle_slots_.end(); ++it) {
            if (
                (*it)->capacity >= size_bytes &&
                (best == idle_slots_.end() || (*it)->capacity < (*best)->capacity)
            ) {
                best = it;
                if ((*it)->capacity == size_bytes) {
                    break;
                }
            }
        }
        // 没有找到合适的空闲槽位
        if (best == idle_slots_.end()) {
            return {};
        }
        auto slot = std::move(*best);
        idle_slots_.erase(best); // 移除对应的槽位
        idle_bytes_ -= slot->capacity;
        ++in_use_slots_;
        in_use_bytes_ += slot->capacity;
        ++reuse_hits_;
        CheckLocked();
        return slot;
    }

    // 将 Slot 插入待销毁链表
    static void
    LinkRetired(std::unique_ptr<Slot>& head, std::unique_ptr<Slot> slot) noexcept {
        slot->retire_next = std::move(head);
        head = std::move(slot);
    }

    // 淘汰最老的空闲缓冲区, 也就是链表第一个元素
    // 当 BufferPool 的槽位数量或者总字节数即将达到上限
    // 并且没有合适的空闲缓冲区可供复用时, 就可以通过这个函数淘汰旧的缓冲区
    void RetireOldestLocked(std::unique_ptr<Slot>& head) {
        assert(!idle_slots_.empty());
        auto slot = std::move(idle_slots_.front());
        idle_slots_.erase(idle_slots_.begin());
        idle_bytes_ -= slot->capacity;
        LinkRetired(head, std::move(slot));
    }

    // 逐个销毁待释放节点
    static void DestroyRetired(std::unique_ptr<Slot>& head) noexcept {
        while (head) {
            auto next = std::move(head->retire_next);
            head.reset();
            head = std::move(next);
        }
    }

    // 分配底层内存
    Status AllocateSlot(std::size_t size_bytes, std::unique_ptr<Slot>& out) {
        auto slot = std::make_unique<Slot>();
        slot->backend = config_.backend;
        slot->capacity = size_bytes;
        if (config_.backend == BufferBackend::Host) {
            slot->host.reset(new std::uint8_t[size_bytes]);
        } else {
            Status status = allocator_.Allocate(size_bytes, slot->dma, config_.map_dma_buf);
            if (!status.ok()) {
                return status;
            }
        }
        out = std::move(slot);
        return Status::Ok();
    }

    // 取消预留的数据
    void CancelReservation(std::size_t size_bytes) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        assert(reserved_slots_ > 0 && reserved_bytes_ >= size_bytes);
        --reserved_slots_;
        reserved_bytes_ -= size_bytes;
        CheckLocked();
    }

    // 提交预留状态
    void CommitReservation(std::size_t size_bytes) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        assert(reserved_slots_ > 0 && reserved_bytes_ >= size_bytes);
        --reserved_slots_;
        reserved_bytes_ -= size_bytes;
        ++in_use_slots_;
        in_use_bytes_ += size_bytes;
        ++alloc_count_;
        peak_bytes_ = std::max(peak_bytes_, in_use_bytes_ + idle_bytes_);
        CheckLocked();
    }

    class Reservation {
    public:
        Reservation(PoolState& state, std::size_t bytes) noexcept
            : state_(state), bytes_(bytes) {}
        ~Reservation() noexcept {
            if (active_) {
                state_.CancelReservation(bytes_);
            }
        }
        Reservation(const Reservation&) = delete;
        Reservation& operator=(const Reservation&) = delete;
        void Commit() noexcept {
            state_.CommitReservation(bytes_);
            active_ = false;
        }

    private:
        PoolState& state_;
        std::size_t bytes_;
        bool active_ = true;
    };

    void CheckLocked() const noexcept {
        assert(in_use_slots_ <= config_.max_slots);
        assert(reserved_slots_ <= config_.max_slots - in_use_slots_);
        assert(idle_slots_.size() <= config_.max_slots - in_use_slots_ - reserved_slots_);
        assert(in_use_bytes_ <= config_.max_bytes);
        assert(reserved_bytes_ <= config_.max_bytes - in_use_bytes_);
        assert(idle_bytes_ <= config_.max_bytes - in_use_bytes_ - reserved_bytes_);
    }

    const BufferPoolConfig config_;                 // 内存池配置
    DmaBufAllocator allocator_;                     // 内存分配器
    mutable std::mutex mutex_;                      // 保护共享数据的安全
    std::mutex retire_mutex_;                       // 保证旧资源销毁与新资源分配之间的执行顺序, 锁顺序: retire_mutex_ -> mutex_, 绝不反向
    std::vector<std::unique_ptr<Slot>> idle_slots_; // 空闲槽位
    std::size_t in_use_slots_ = 0;                  // 正在使用的槽位数
    std::size_t in_use_bytes_ = 0;                  // 正在使用的内存大小
    std::size_t idle_bytes_ = 0;                    // 空闲的内存大小
    std::size_t reserved_slots_ = 0;                // 预留的槽位数
    std::size_t reserved_bytes_ = 0;                // 预留的内存大小
    std::size_t alloc_count_ = 0;                   // 申请新内存的次数
    std::size_t reuse_hits_ = 0;                    // 复用内存的次数
    std::size_t peak_bytes_ = 0;                    // 峰值内存大小
};

} // namespace detail

/*******************BufferHandle start*******************/

BufferHandle::BufferHandle() noexcept = default;
BufferHandle::~BufferHandle() noexcept {
    Release();
}

BufferHandle::BufferHandle(BufferHandle&& other) noexcept
    : slot_(std::move(other.slot_)), pool_(std::move(other.pool_)),
      size_bytes_(std::exchange(other.size_bytes_, 0)) {}

BufferHandle& BufferHandle::operator=(BufferHandle&& other) noexcept {
    if (this != &other) {
        Release();
        slot_ = std::move(other.slot_);
        pool_ = std::move(other.pool_);
        size_bytes_ = std::exchange(other.size_bytes_, 0);
    }
    return *this;
}

bool BufferHandle::Valid() const noexcept {
    return slot_ != nullptr;
}
BufferBackend BufferHandle::Backend() const noexcept {
    return slot_ ? slot_->backend : BufferBackend::Host;
}
std::size_t BufferHandle::SizeBytes() const noexcept {
    return size_bytes_;
}
std::size_t BufferHandle::CapacityBytes() const noexcept {
    return slot_ ? slot_->capacity : 0;
}

BufferHandle::operator bool() const noexcept {
    return Valid();
}

void* BufferHandle::Data() noexcept {
    if (!slot_) {
        return nullptr;
    }
    return Backend() == BufferBackend::Host ? static_cast<void*>(slot_->host.get())
                                            : slot_->dma.Data();
}

const void* BufferHandle::Data() const noexcept {
    if (!slot_) {
        return nullptr;
    }
    return Backend() == BufferBackend::Host ? static_cast<const void*>(slot_->host.get())
                                            : std::as_const(slot_->dma).Data();
}

int BufferHandle::DmaFd() const noexcept {
    return slot_ && Backend() == BufferBackend::DmaBuf ? slot_->dma.Fd() : -1;
}

Status BufferHandle::Map() {
    if (!Valid()) {
        return Status::RuntimeError("invalid buffer handle");
    }
    return Backend() == BufferBackend::Host ? Status::Ok() : slot_->dma.Map();
}

Status BufferHandle::SyncStart(DmaBufSyncMode mode) const {
    if (!Valid()) {
        return Status::RuntimeError("invalid buffer handle");
    }
    return Backend() == BufferBackend::Host ? Status::Ok() : slot_->dma.SyncStart(mode);
}

Status BufferHandle::SyncEnd(DmaBufSyncMode mode) const {
    if (!Valid()) {
        return Status::RuntimeError("invalid buffer handle");
    }
    return Backend() == BufferBackend::Host ? Status::Ok() : slot_->dma.SyncEnd(mode);
}

void BufferHandle::Release() noexcept {
    auto slot = std::move(slot_);
    size_bytes_ = 0;
    // 原子地把 PoolState 强引用计数 +1, 拿到临时的 shared_ptr: state
    // 这保证在执行 state->ReturnSlot(...) 期间
    // 就算另一条线程正好把 BufferPool 析构了, PoolState 也不会在中途被销毁
    auto state = pool_.lock();
    pool_.reset();
    if (slot && state) {
        state->ReturnSlot(std::move(slot));
    }
}

std::shared_ptr<void> BufferHandle::IntoSharedOwner() {
    if (!Valid()) {
        return {};
    }
    return std::make_shared<BufferHandle>(std::move(*this));
}

/*******************BufferPool start*******************/

Status BufferPool::Create(const BufferPoolConfig& config, BufferPool& out) {
    try {
        Status status = config.Valid();
        if (!status.ok()) {
            return status;
        }
        auto state = std::make_shared<detail::PoolState>(config);
        status = state->Init();
        if (!status.ok()) {
            return status;
        }
        // not std::move()
        std::atomic_exchange(&out.state_, std::move(state));
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    } catch (const std::exception&) {
        return Status::InvalidArgument("max_slots exceeds container limit");
    }
}

bool BufferPool::IsInitialized() const noexcept {
    return static_cast<bool>(std::atomic_load(&state_));
}

Status BufferPool::Acquire(std::size_t size_bytes, BufferHandle& out) {
    // 即使此时有其他线程正在重置或销毁 BufferPool
    // 当前函数也能安全地拿到一个有效的 PoolState 并增加其引用计数
    // 确保在本次申请完成前底层池不会被销毁
    auto state = std::atomic_load(&state_);
    if (!state) {
        return Status::RuntimeError("buffer pool is not initialized");
    }
    BufferHandle tmp;
    // 申请内存
    Status status = state->Acquire(size_bytes, tmp.slot_);
    if (!status.ok()) {
        return status;
    }
    tmp.pool_ = state;
    tmp.size_bytes_ = size_bytes;
    out = std::move(tmp);
    return Status::Ok();
}

BufferPoolStats BufferPool::Stats() const noexcept {
    auto state = std::atomic_load(&state_);
    return state ? state->Stats() : BufferPoolStats{};
}

void BufferPool::TrimIdle() noexcept {
    auto state = std::atomic_load(&state_);
    if (state) {
        state->TrimIdle();
    }
}

void BufferPool::Reset() noexcept {
    std::atomic_exchange(&state_, std::shared_ptr<detail::PoolState>{});
}

} // namespace edgeflow