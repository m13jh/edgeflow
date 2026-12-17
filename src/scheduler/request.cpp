#include "edgeflow/scheduler/request.h"

namespace edgeflow {

const char* RequestStateName(RequestState state) noexcept {
    switch (state) {
    case RequestState::Created:
        return "Created";
    case RequestState::Queued:
        return "Queued";
    case RequestState::Running:
        return "Running";
    case RequestState::Completed:
        return "Completed";
    case RequestState::Failed:
        return "Failed";
    case RequestState::Cancelled:
        return "Cancelled";
    case RequestState::TimedOut:
        return "TimedOut";
    case RequestState::Dropped:
        return "Dropped";
    }
    return "Unknown";
}

// 是否为终止状态
bool IsTerminalState(RequestState state) noexcept {
    return state == RequestState::Completed ||
           state == RequestState::Failed ||
           state == RequestState::Cancelled ||
           state == RequestState::TimedOut ||
           state == RequestState::Dropped;
}

// 能否状态转换
// Created -> Queued / Dropped / TimedOut / Cancelled / Failed
// Queued -> Running / Dropped / TimedOut / Cancelled / Failed
// Running -> Completed / Failed / Cancelled (仅在未进硬件前或硬件自然返回后标记)
// 任何终态 -> 任何状态: 一律返回 false (保证状态机单调不可逆, 为 Step 2 多线程 CAS 抢占终态打地基)
bool CanTransition(RequestState from, RequestState to) noexcept {
    switch (from) {
    case RequestState::Created:
        return to == RequestState::Queued ||
               to == RequestState::Dropped ||
               to == RequestState::TimedOut ||
               to == RequestState::Cancelled ||
               to == RequestState::Failed;

    case RequestState::Queued:
        return to == RequestState::Running ||
               to == RequestState::Dropped ||
               to == RequestState::TimedOut ||
               to == RequestState::Cancelled ||
               to == RequestState::Failed;

    case RequestState::Running:
        return to == RequestState::Completed ||
               to == RequestState::Failed ||
               to == RequestState::Cancelled;

    case RequestState::Completed:
    case RequestState::Failed:
    case RequestState::Cancelled:
    case RequestState::TimedOut:
    case RequestState::Dropped:
        return false;
    }
    return false;
}

/********************************* StageTimings ***************************************/
// 队列等待耗时 (ms)
double StageTimings::QueueWaitMs() const noexcept {
    return DurationMs(enqueue_time, dequeue_time);
}

// 预处理耗时 (ms)
double StageTimings::PreprocessMs() const noexcept {
    return DurationMs(preprocess_start_time, preprocess_end_time);
}

// 纯推理耗时 (ms)
double StageTimings::InferMs() const noexcept {
    return DurationMs(infer_start_time, infer_end_time);
}

// 端到端总耗时 (ms)
double StageTimings::TotalMs() const noexcept {
    return DurationMs(submit_time, finish_time);
}

double StageTimings::DurationMs(const std::optional<SteadyTimePoint>& start, const std::optional<SteadyTimePoint>& end) noexcept {
    if (!start.has_value() || !end.has_value() || *end <= *start) {
        return 0.0;
    }
    return std::chrono::duration<double, std::milli>(*end - *start).count();
}

/********************************* CancelToken ***************************************/
// 静态工厂, 分配共享状态, 创建可取消令牌
CancelToken CancelToken::Create() {
    return CancelToken(std::make_shared<State>());
}

bool CancelToken::Valid() const noexcept {
    return state_ != nullptr;
}

// 返回 true 表示本次调用首次触发取消
bool CancelToken::Cancel() noexcept {
    if (!state_) {
        return false;
    }
    std::vector<std::weak_ptr<Wakeup>> listeners;
    {
        // 先加锁 -> 置位 -> swap 取出回调 -> 解锁, 避免持锁执行回调引发死锁
        std::lock_guard<std::mutex> lock(state_->mutex);
        // 将原子变量设置为新值, 同时返回修改之前的旧值
        if (state_->cancelled.exchange(true, std::memory_order_acq_rel)) {
            return false;
        }
        listeners.swap(state_->listeners);
    }
    // 在锁外执行所有一次性唤醒回调
    for (const auto& weak : listeners) {
        if (auto wakeup = weak.lock()) {
            try {
                (*wakeup)();
            } catch (...) {
                // 一个监听器异常不能阻止其他队列被唤醒。
            }
        }
    }
    return true;
}

// 无锁查询是否已取消
bool CancelToken::IsCancelled() const noexcept {
    return state_ && state_->cancelled.load(std::memory_order_acquire);
}

void CancelToken::RegisterWakeup(const std::shared_ptr<Wakeup>& wakeup) const {
    if (!state_ || !wakeup || !*wakeup) {
        return;
    }
    bool already_cancelled = false;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->cancelled.load(std::memory_order_acquire)) {
            already_cancelled = true;
        } else {
            // 顺手清理已过期项，并对同一 wakeup 去重（防 Reject 重试重复挂载）
            auto& list = state_->listeners;
            bool exists = false;
            for (auto it = list.begin(); it != list.end();) {
                if (it->expired()) {
                    it = list.erase(it);
                    continue;
                }
                if (!it->owner_before(wakeup) && !wakeup.owner_before(*it)) {
                    exists = true;
                }
                ++it;
            }
            if (!exists) {
                list.emplace_back(wakeup);
            }
        }
    }
    if (already_cancelled && *wakeup) {
        (*wakeup)();
    }
}

/********************************* InferenceRequest ***************************************/
// 是否设置了超时截止时间
bool InferenceRequest::HasDeadline() const noexcept {
    return deadline.has_value();
}

// 检查请求在给定时间点是否已超时
bool InferenceRequest::IsExpired(SteadyTimePoint now) const noexcept {
    return deadline.has_value() && now >= *deadline;
}

// 检查请求是否已被外部取消
bool InferenceRequest::IsCancelled() const noexcept {
    return cancel_token.IsCancelled();
}

Status InferenceRequest::Validate() const {
    if (static_cast<std::size_t>(priority) >= kPriorityCount) {
        return Status::InvalidArgument("invalid request priority");
    }
    Status st = frame.Validate();
    if (!st.ok()) {
        return st;
    }
    st = preprocess_config.Validate();
    if (!st.ok()) {
        return st;
    }
    return Status::Ok();
}

} // namespace edgeflow