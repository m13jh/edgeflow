#pragma once

#include "edgeflow/scheduler/request.h"
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>

namespace edgeflow {

// 满队列先清理取消和过期项, 再执行选定的背压策略
enum class BackpressurePolicy {
    Block = 0,  // 等待空位, 可用 wait_deadline 限时
    Reject,     // 返回 ResourceExhausted, 调用方仍拥有请求
    DropOldest, // 跨优先级驱逐入队时间最早的请求
    DropNewest, // 接管并丢弃新请求, 返回 ResourceExhausted
};

// 丢弃原因
enum class DropReason {
    Expired = 0,   // 消息超过了生存时间
    Cancelled,     // 调用方取消
    Evicted,       // 队列或缓存已满, 按策略丢弃元素
    DroppedNewest, // 队列已满时, 直接拒收并丢弃刚进来的新元素
    QueueClosed,   // 队列关闭
};

// 回调在锁外同步执行, 多个调用线程可能同时进入, 回调自身需保证线程安全
using DropCallback = std::function<void(InferenceRequest&&, DropReason)>;

// 队列配置
struct BoundedQueueConfig {
    std::size_t capacity = 64;                              // 队列容量
    BackpressurePolicy policy = BackpressurePolicy::Reject; // 拒绝策略
    DropCallback on_drop;                                   // 拒绝后的回调函数
    std::function<SteadyTimePoint()> clock;                 // 时间

    Status Validate() const;
};

// 队列状态
struct BoundedQueueStats {
    std::size_t current_size = 0;           // 当前队列元素个数
    std::size_t peak_size = 0;              // 队列元素个数峰值
    std::uint64_t pushed_count = 0;         // 入队数
    std::uint64_t popped_count = 0;         // 出队数
    std::uint64_t rejected_count = 0;       // 拒绝数
    std::uint64_t dropped_oldest_count = 0; // 丢弃最老元素次数
    std::uint64_t dropped_newest_count = 0; // 丢弃新到来元素的次数
    std::uint64_t expired_count = 0;        // 超过截止时间而过期的元素数
    std::uint64_t cancelled_count = 0;      // 主动取消的元素数
    std::uint64_t aborted_count = 0;        // 因队列关闭, 强制中止等原因未能正常处理而被丢弃的元素数
    bool closed = false;                    // 标识当前队列是否已处于关闭状态
};

// 多生产者, 多消费者共享同一容量, 析构前须先 Close 或 Abort, 再 join 所有线程
// 线程安全的队列, 专门设计用来给多线程环境使用的
class BoundedQueue {
public:
    // 创建队列
    static Status Create(BoundedQueueConfig config, std::unique_ptr<BoundedQueue>& out);
    // 不能移动复制
    BoundedQueue(const BoundedQueue&) = delete;
    BoundedQueue& operator=(const BoundedQueue&) = delete;
    BoundedQueue(BoundedQueue&&) = delete;
    BoundedQueue& operator=(BoundedQueue&&) = delete;

    // 入队
    // 这里使用 &&, 是因为 BoundedQueue::Push()
    // 在设计上需要实现 InferenceRequest 的所有权转移, 而不是复制请求
    // std::move() 本身并不移动任何资源, 它只是进行类型转换
    // 直接使用 & 也可以, 但是使用 & 调用者就不能显示写 Push(std::move(req)), 让调用者不知道发生了移动
    Status Push(InferenceRequest&& request, std::optional<SteadyTimePoint> wait_deadline = std::nullopt);
    // 出队
    Status Pop(InferenceRequest& out, std::optional<SteadyTimePoint> wait_deadline = std::nullopt);
    // 非阻塞出队: 队列空且未关闭时返回 TimedOut, 已关闭且空时返回 Unavailable
    Status TryPop(InferenceRequest& out);
    std::size_t PurgeInactive();
    void Close(); // 关闭, 剩下的任务继续执行
    void Abort(); // 强制清空队列, 剩下的任务直接通知失败
    bool WaitAndPurgeInactive();
    void NotifyCancellation();
    // 队列状态
    BoundedQueueStats Stats() const noexcept;
    // 队列大小
    std::size_t Size() const noexcept;
    // 队列容量
    std::size_t Capacity() const noexcept;
    // 是否关闭
    bool IsClosed() const noexcept;

private:
    explicit BoundedQueue(BoundedQueueConfig config);

    // 队列内部存放的元素
    struct Entry {
        InferenceRequest request;                    // 推理请求对象
        std::uint64_t seq = 0;                       // 全局递增入队序号, 用于按优先级分组后找到最老元素
        DropReason reason = DropReason::QueueClosed; // 记录该节点被丢弃的原因
    };

    // 用链表是为了利用 std::list::splice: 把失效或被淘汰的节点转移到临时链表时
    // 只需改几个指针, O(1) 时间且零内存分配
    using Bucket = std::list<Entry>;
    // 获取当前时间
    SteadyTimePoint Now(std::unique_lock<std::mutex>& lock) const;
    // 封装条件变量的等待逻辑
    void Wait(std::condition_variable& cv, std::unique_lock<std::mutex>& lock, std::optional<SteadyTimePoint> deadline);
    // 持锁检查某个请求是否已经失效
    std::optional<DropReason> InactiveLocked(const InferenceRequest& request, SteadyTimePoint now);
    // 持锁遍历所有优先级桶, 批量清理失效请求
    std::optional<SteadyTimePoint> PurgeInactiveLocked(SteadyTimePoint now, Bucket& dropped);
    // 持锁计算下一次唤醒生产者的时间
    std::optional<SteadyTimePoint> NextWakeLocked(const InferenceRequest& request, std::optional<SteadyTimePoint> limit, SteadyTimePoint now) const;
    // 淘汰最老请求
    void EvictOldestLocked(Bucket& dropped);
    // 通知单个请求已经被丢弃
    void NotifyDrop(InferenceRequest&& request, DropReason reason) const noexcept;
    // 负责批量处理所有已经被丢弃的请求
    void FlushDropped(Bucket& dropped) const noexcept;

    const BoundedQueueConfig config_;            // 队列配置
    mutable std::mutex mutex_;                   // 互斥锁
    std::condition_variable not_full_;           // 队列未满条件变量
    std::condition_variable not_empty_;          // 队列非空条件变量
    std::array<Bucket, kPriorityCount> buckets_; // 优先级桶
    std::uint64_t next_seq_ = 0;                 // 全局唯一请求序号
    BoundedQueueStats stats_;                    // 队列状态
    std::condition_variable inactive_changed_;
};

} // namespace edgeflow