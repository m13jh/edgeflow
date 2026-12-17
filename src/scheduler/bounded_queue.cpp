#include "edgeflow/scheduler/bounded_queue.h"
#include "edgeflow/core/status.h"
#include "edgeflow/scheduler/request.h"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <mutex>
#include <new>
#include <utility>

namespace edgeflow {
namespace {

constexpr auto kPollInterval = std::chrono::milliseconds(10);

}

/************************************* BoundedQueueConfig ************************************************/
Status BoundedQueueConfig::Validate() const {
    if (capacity == 0) {
        return Status::InvalidArgument("queue capacity must be positive");
    }
    // 拒绝策略
    switch (policy) {
    case BackpressurePolicy::Block:
    case BackpressurePolicy::Reject:
    case BackpressurePolicy::DropOldest:
    case BackpressurePolicy::DropNewest:
        return Status::Ok();
    }
    return Status::InvalidArgument("invalid backpressure policy");
}

/************************************* BoundedQueue ************************************************/
BoundedQueue::BoundedQueue(BoundedQueueConfig config)
    : config_(std::move(config)) {}

// 创建队列
Status BoundedQueue::Create(BoundedQueueConfig config, std::unique_ptr<BoundedQueue>& out) {
    const Status status = config.Validate();
    if (!status.ok()) {
        return status;
    }
    try {
        out.reset(new BoundedQueue(std::move(config)));
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
}

// 入队
Status BoundedQueue::Push(InferenceRequest&& request, std::optional<SteadyTimePoint> wait_deadline) {
    // 1. 获取请求优先级
    const auto priority = static_cast<std::size_t>(request.priority);
    if (priority >= kPriorityCount) {
        return Status::InvalidArgument("invalid request priority");
    }
    // 用来临时存放本次入队过程中被清理或者淘汰的请求
    Bucket dropped;
    std::unique_lock<std::mutex> lock(mutex_);
    // 阻塞状态下 waited == true, 严格执行等待超时
    bool waited = false;
    while (true) {
        // 2. 获取当前时间, 检查队列是否关闭, 检查请求是否有效, 检查请求超时
        const auto now = Now(lock);
        if (stats_.closed) {
            return Status::Unavailable("queue closed");
        }
        if (const auto reason = InactiveLocked(request, now)) {
            return *reason == DropReason::Cancelled
                       ? Status::Cancelled("cancelled")
                       : Status::TimedOut("expired");
        }
        if (waited && wait_deadline && now >= *wait_deadline) {
            return Status::TimedOut("push timed out");
        }
        // 3. 判断队列是否满, 满则遍历桶清除已失效元素
        if (stats_.current_size == config_.capacity) {
            PurgeInactiveLocked(now, dropped);
        }
        // 4. 仍然满, 则判断压背策略
        if (stats_.current_size == config_.capacity) {
            switch (config_.policy) {
            // 直接拒绝, 不需要通知
            case BackpressurePolicy::Reject: {
                ++stats_.rejected_count;
                return Status::ResourceExhausted("queue full");
            }
            // 丢弃最新的请求
            case BackpressurePolicy::DropNewest: {
                ++stats_.dropped_newest_count;
                // NotifyDrop(...) 执行回调函数, 不能长时间占有锁
                lock.unlock();
                // 定义这个局部变量, 可以明确保证原始请求已经被消费
                // 并让剩余资源在局部变量析构时得到释放
                InferenceRequest newest = std::move(request);
                NotifyDrop(std::move(newest), DropReason::DroppedNewest);
                return Status::ResourceExhausted("dropped newest");
            }
            // 阻塞直到队列不满或者超时
            case BackpressurePolicy::Block: {
                if (wait_deadline && now >= *wait_deadline) {
                    return Status::TimedOut("push timed out");
                }
                waited = true;
                Wait(not_full_, lock, NextWakeLocked(request, wait_deadline, now));
                continue;
            }
            case BackpressurePolicy::DropOldest:
                break;
            }
        }
        // 5. 创建一个临时链表, 专门用于存放即将入队的新请求
        Bucket incoming;
        try {
            incoming.emplace_back();
        } catch (const std::bad_alloc&) {
            lock.unlock();
            // 需要通知其他等待中的生产者重新尝试
            not_full_.notify_all();
            FlushDropped(dropped);
            return Status::RuntimeError("out of memory");
        }
        // 6. 如果仍满则淘汰最老请求
        if (stats_.current_size == config_.capacity) {
            EvictOldestLocked(dropped);
        }
        // 7. 填充新节点
        const bool has_deadline = request.HasDeadline();
        request.timings.enqueue_time = now;
        incoming.front().seq = ++next_seq_;
        incoming.front().request = std::move(request);
        auto& bucket = buckets_[priority];
        // 将 incoming 中的所有节点转移到 bucket 尾部
        bucket.splice(bucket.end(), incoming);
        ++stats_.current_size;
        ++stats_.pushed_count;
        stats_.peak_size = std::max(stats_.peak_size, stats_.current_size);
        lock.unlock();
        not_empty_.notify_one();
        if (has_deadline) {
            inactive_changed_.notify_one();
        }
        if (dropped.size() > 1) {
            // 本次 Push() 自己还会占用一个空位, 所以 dropped.size() > 1 才表示
            // 本次 Push 之后还有空位, 唤醒生产者
            not_full_.notify_all();
        }
        FlushDropped(dropped);
        return Status::Ok();
    }
}

// 出队, 严格优先级, 同级 FIFO
Status BoundedQueue::Pop(InferenceRequest& out, std::optional<SteadyTimePoint> wait_deadline) {
    Bucket dropped;
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
        const auto now = Now(lock);
        // 1. 从高到低优先级遍历
        for (auto it = buckets_.rbegin(); it != buckets_.rend(); ++it) {
            auto& bucket = *it;
            while (!bucket.empty()) {
                // 2. 取出第一个元素
                auto& front = bucket.front();
                --stats_.current_size;
                if (stats_.closed && stats_.current_size == 0) {
                    inactive_changed_.notify_all();
                }
                // 3. 检查某个请求是否已经失效, 失效则放在失效链表里面
                if (const auto reason = InactiveLocked(front.request, now)) {
                    front.reason = *reason;
                    dropped.splice(dropped.end(), bucket, bucket.begin());
                    continue;
                }
                ++stats_.popped_count;
                Bucket ready;
                ready.splice(ready.end(), bucket, bucket.begin());
                lock.unlock();
                // 唤醒所有生产者重新计算队内最早截止时间, 避免唯一被唤醒者恰好取消
                not_full_.notify_all();
                // out 可能持有上次出队的 Frame，移动赋值也必须放在锁外。
                out = std::move(ready.front().request);
                out.timings.dequeue_time = now;
                FlushDropped(dropped);
                return Status::Ok();
            }
        }
        // 4. 遍历完了全部都是失效请求
        if (!dropped.empty()) {
            lock.unlock();
            not_full_.notify_all();
            FlushDropped(dropped);
            lock.lock();
            continue;
        }
        if (stats_.closed) {
            return Status::Unavailable("queue closed");
        }
        if (wait_deadline && now >= *wait_deadline) {
            return Status::TimedOut("pop timed out");
        }
        // 5. 队列为空, 进入阻塞等待
        Wait(not_empty_, lock, wait_deadline);
    }
}

Status BoundedQueue::TryPop(InferenceRequest& out) {
    return Pop(out, SteadyTimePoint::min());
}

// 清理已经取消, 过期的请求, 不改变队列的关闭状态
std::size_t BoundedQueue::PurgeInactive() {
    Bucket dropped;
    std::unique_lock<std::mutex> lock(mutex_);
    const auto now = Now(lock);
    PurgeInactiveLocked(now, dropped);
    lock.unlock();
    const auto count = dropped.size();
    if (count != 0) {
        // 执行回调
        not_full_.notify_all();
        inactive_changed_.notify_all();
        FlushDropped(dropped);
    }
    return count;
}

bool BoundedQueue::WaitAndPurgeInactive() {
    Bucket dropped;
    std::unique_lock<std::mutex> lock(mutex_);
    while (dropped.empty()) {
        const auto now = Now(lock);
        if (stats_.closed && stats_.current_size == 0) {
            return false;
        }
        const auto next = PurgeInactiveLocked(now, dropped);
        if (dropped.empty()) {
            Wait(inactive_changed_, lock, next);
        }
    }
    lock.unlock();
    not_full_.notify_all();
    FlushDropped(dropped);
    return true;
}

void BoundedQueue::NotifyCancellation() {
    std::lock_guard<std::mutex> lock(mutex_);
    inactive_changed_.notify_all();
    not_full_.notify_all();
}

// 关闭队列, 允许已有请求继续执行
void BoundedQueue::Close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.closed = true;
    }
    not_full_.notify_all();
    not_empty_.notify_all();
    inactive_changed_.notify_all();
}

// 关闭队列, 丢弃所有尚未出队的请求
void BoundedQueue::Abort() {
    Bucket dropped;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.closed = true;
        for (auto& bucket : buckets_) {
            dropped.splice(dropped.end(), bucket);
        }
        stats_.aborted_count += stats_.current_size;
        stats_.current_size = 0;
    }
    not_full_.notify_all();
    not_empty_.notify_all();
    inactive_changed_.notify_all();
    FlushDropped(dropped);
}

// 队列状态
BoundedQueueStats BoundedQueue::Stats() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

// 队列大小
std::size_t BoundedQueue::Size() const noexcept {
    return Stats().current_size;
}

// 队列容量
std::size_t BoundedQueue::Capacity() const noexcept {
    return config_.capacity;
}

// 是否关闭
bool BoundedQueue::IsClosed() const noexcept {
    return Stats().closed;
}

SteadyTimePoint BoundedQueue::Now(std::unique_lock<std::mutex>& lock) const {
    if (!config_.clock) {
        return SteadyClock::now();
    }
    lock.unlock();
    const auto now = config_.clock();
    lock.lock();
    return now;
}

// 封装条件变量的等待逻辑
void BoundedQueue::Wait(std::condition_variable& cv, std::unique_lock<std::mutex>& lock, std::optional<SteadyTimePoint> deadline) {
    if (!deadline) {
        cv.wait(lock);
    } else if (config_.clock) {
        cv.wait_for(lock, kPollInterval);
    } else {
        cv.wait_until(lock, *deadline);
    }
}

// 持锁检查某个请求是否已经失效
std::optional<DropReason> BoundedQueue::InactiveLocked(const InferenceRequest& request, SteadyTimePoint now) {
    if (request.IsCancelled()) {
        ++stats_.cancelled_count;
        return DropReason::Cancelled;
    }
    if (request.IsExpired(now)) {
        ++stats_.expired_count;
        return DropReason::Expired;
    }
    return std::nullopt;
}

// 持锁遍历所有优先级桶, 批量清理失效请求
std::optional<SteadyTimePoint> BoundedQueue::PurgeInactiveLocked(SteadyTimePoint now, Bucket& dropped) {
    std::optional<SteadyTimePoint> next;
    for (auto& bucket : buckets_) {
        for (auto it = bucket.begin(); it != bucket.end();) {
            // 先移走, 再判断是否失效
            auto current = it++;
            // 判断是否失效
            if (const auto reason = InactiveLocked(current->request, now)) {
                current->reason = *reason;
                dropped.splice(dropped.end(), bucket, current);
                --stats_.current_size;
            } else if (current->request.deadline && (!next || *current->request.deadline < *next)) {
                next = current->request.deadline;
            }
        }
    }
    return next;
}

// 持锁计算下一次唤醒生产者的时间
std::optional<SteadyTimePoint> BoundedQueue::NextWakeLocked(
    const InferenceRequest& request,      // 当前正在等待入队的请求
    std::optional<SteadyTimePoint> limit, // 调用者允许等待的截止时间
    SteadyTimePoint now                   // 当前时间
) const {
    // 是否存在可取消请求
    bool cancellable = false;
    // 检查请求是否支持取消, 判断请求的截止时间是否比当前记录的时间更早
    auto consider = [&](const InferenceRequest& item) {
        cancellable = cancellable || item.cancel_token.Valid();
        if (item.deadline && (!limit || *item.deadline < *limit)) {
            limit = item.deadline;
        }
    };
    consider(request);
    // 遍历所有优先级桶
    for (const auto& bucket : buckets_) {
        for (const auto& item : bucket) {
            consider(item.request);
        }
    }
    if (cancellable && now <= SteadyTimePoint::max() - kPollInterval) {
        const auto poll_at = now + kPollInterval;
        if (!limit || poll_at < *limit) {
            limit = poll_at;
        }
    }
    return limit;
}

// 淘汰最老请求
void BoundedQueue::EvictOldestLocked(Bucket& dropped) {
    // 同级按入队顺序排列, 比较四个队头即可找到全局最早入队的请求
    Bucket* oldest = nullptr;
    for (auto& bucket : buckets_) {
        if (!bucket.empty() && (!oldest || bucket.front().seq < oldest->front().seq)) {
            oldest = &bucket;
        }
    }
    oldest->front().reason = DropReason::Evicted;
    dropped.splice(dropped.end(), *oldest, oldest->begin());
    --stats_.current_size;
    ++stats_.dropped_oldest_count;
}

// 通知单个请求已经被丢弃
void BoundedQueue::NotifyDrop(InferenceRequest&& request, DropReason reason) const noexcept {
    // 执行回调
    if (config_.on_drop) {
        try {
            config_.on_drop(std::move(request), reason);
        } catch (...) {
            // 队列操作已经提交, 不能让调用方误以为需要重新提交请求
        }
    }
}
// 负责批量处理所有已经被丢弃的请求
void BoundedQueue::FlushDropped(Bucket& dropped) const noexcept {
    while (!dropped.empty()) {
        auto& entry = dropped.front();
        NotifyDrop(std::move(entry.request), entry.reason);
        dropped.pop_front();
    }
}

} // namespace edgeflow