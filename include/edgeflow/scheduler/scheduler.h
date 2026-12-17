#pragma once

#include "edgeflow/backend/inference_backend.h"
#include "edgeflow/core/latency_stats.h"
#include "edgeflow/preprocess/preprocessor.h"
#include "edgeflow/scheduler/bounded_queue.h"
#include <cstddef>
#include <future>
#include <memory>
#include <vector>

namespace edgeflow {

// 并发推理系统的基本执行单元
struct SchedulerWorker {
    std::unique_ptr<IInferenceBackend> backend;  // 推理后端
    std::unique_ptr<IPreprocessor> preprocessor; // 预处理器
};

// 调度器配置
struct SchedulerConfig {
    std::vector<SchedulerWorker> workers;                   // 并发执行单元
    std::size_t queue_capacity = 64;                        // 缓冲区大小
    BackpressurePolicy policy = BackpressurePolicy::Reject; // 触发上层系统的反压策略
    std::size_t metrics_window = 1024;                      // 性能指标统计窗口的配置大小
};

// 关闭模式, 调度器关闭时如何处理剩余任务
enum class ShutdownMode {
    Drain,        // 可继续处理正在排队请求
    CancelQueued, // 丢弃排队的请求
};

// 调度器元数据
struct SchedulerMetrics {
    std::uint64_t submitted = 0; // 提交的任务数
    std::uint64_t completed = 0; // 完成的任务数
    std::uint64_t failed = 0;    // 失败的任务数
    std::uint64_t cancelled = 0; // 取消的任务数
    std::uint64_t timed_out = 0; // 超时的任务数
    std::uint64_t dropped = 0;   // 丢弃的任务数
    std::uint64_t rejected = 0;  // 拒绝的任务数
    std::size_t in_flight = 0;   // 正在执行的任务数
    BoundedQueueStats queue;     // 队列状态
    LatencyStats queue_wait;     // 排队等待时间统计
    LatencyStats preprocess;     // 预处理时间
    LatencyStats infer;          //  推理时间
    LatencyStats total;          // 总时间
};

// 完成回调
using CompletionCallback = std::function<void(InferenceOutput&&)>;

namespace detail {

struct SchedulerState;

} // namespace detail

class InferenceScheduler {
public:
    // 静态工厂函数
    static Status Create(SchedulerConfig config, std::unique_ptr<InferenceScheduler>& out);
    ~InferenceScheduler();
    InferenceScheduler(const InferenceScheduler&) = delete;
    InferenceScheduler& operator=(const InferenceScheduler&) = delete;

    // 异步提交请求
    Status Submit(InferenceRequest&& request, CompletionCallback callback);
    // 通过 Future 获取推理结果
    std::future<InferenceOutput> SubmitFuture(InferenceRequest&& request);
    // 获得元数据
    SchedulerMetrics Metrics() const;
    // 关闭调度器
    void Shutdown(ShutdownMode mode = ShutdownMode::Drain) noexcept;

private:
    explicit InferenceScheduler(std::shared_ptr<detail::SchedulerState> state);
    std::shared_ptr<detail::SchedulerState> state_;
};

} // namespace edgeflow