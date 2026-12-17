#pragma once

#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/status.h"
#include "edgeflow/preprocess/frame.h"
#include "edgeflow/preprocess/preprocessor.h"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace edgeflow {

using SteadyClock = std::chrono::steady_clock;
using SteadyTimePoint = SteadyClock::time_point;

// 优先级
enum class RequestPriority : std::uint8_t {
    Low = 0,
    Normal,
    High,
    Critical,
};

inline constexpr std::size_t kPriorityCount = static_cast<std::size_t>(RequestPriority::Critical) + 1;

// RequestState 状态机
enum class RequestState : std::uint8_t {
    Created = 0, // 已创建, 尚未入队
    Queued,      // 在队列中等待, 支持实时超时淘汰, 主动取消, 背压驱逐
    Running,     // 已被 Worker 认领执行, 驱动不可强杀, 绝不做 pthread_cancel
    Completed,   // 正常完成, 终态
    Failed,      // 执行失败, 终态
    Cancelled,   // 被主动取消, 终态
    TimedOut,    // 超时淘汰, 终态
    Dropped,     // 因背压拒绝或被挤出, 终态
};

// 状态名称
const char* RequestStateName(RequestState state) noexcept;
// 是否为终止状态
bool IsTerminalState(RequestState state) noexcept;
// 能否状态转换
bool CanTransition(RequestState from, RequestState to) noexcept;

struct StageTimings {
    std::optional<SteadyTimePoint> submit_time;           // 请求提交时间, 进入调度器入口
    std::optional<SteadyTimePoint> enqueue_time;          // 请求入队时间, 进入调度队列
    std::optional<SteadyTimePoint> dequeue_time;          // 请求出队时间, 可被 Worker 认领
    std::optional<SteadyTimePoint> preprocess_start_time; // 预处理开始时间, 如 RGA 缩放/格式转换等
    std::optional<SteadyTimePoint> preprocess_end_time;   // 预处理结束时间
    std::optional<SteadyTimePoint> infer_start_time;      // 模型推理开始时间, 提交 NPU 执行前
    std::optional<SteadyTimePoint> infer_end_time;        // 模型推理结束时间, NPU 执行返回后
    std::optional<SteadyTimePoint> finish_time;           // 请求彻底结束时间, 进入任意终态

    // 队列等待耗时 (ms)
    double QueueWaitMs() const noexcept;
    // 预处理耗时 (ms)
    double PreprocessMs() const noexcept;
    // 纯推理耗时 (ms)
    double InferMs() const noexcept;
    // 端到端总耗时 (ms)
    double TotalMs() const noexcept;

private:
    static double DurationMs(const std::optional<SteadyTimePoint>& start, const std::optional<SteadyTimePoint>& end) noexcept;
};

// 取消令牌
class CancelToken {
public:
    CancelToken() noexcept = default;
    // 静态工厂, 分配共享状态, 创建可取消令牌
    static CancelToken Create();
    bool Valid() const noexcept;
    // 返回 true 表示本次调用首次触发取消
    bool Cancel() noexcept;
    // 无锁查询是否已取消
    bool IsCancelled() const noexcept;
    using Wakeup = std::function<void()>;
    void RegisterWakeup(const std::shared_ptr<Wakeup>& wakeup) const;

private:
    struct State {
        std::atomic<bool> cancelled{ false };         // 取消标志位
        std::mutex mutex;                             // 保护 callbacks 注册与取消瞬间的竞态
        std::vector<std::weak_ptr<Wakeup>> listeners; // 弱引用唤醒器, 调度器析构后自动失效
    };
    explicit CancelToken(std::shared_ptr<State> state) noexcept
        : state_(std::move(state)) {}

    std::shared_ptr<State> state_;
};

namespace detail {

struct Completion;
struct SchedulerState;

} // namespace detail

struct InferenceRequest {
    std::uint64_t request_id = 0;                       // 全局唯一请求 ID, 可由调度器入口分配
    std::string source_id;                              // 来源标识, 如摄像头通道号、客户端 ID
    std::string trace_id;                               // 链路追踪 ID, 用于日志串联与排障
    RequestPriority priority = RequestPriority::Normal; // 调度优先级
    std::optional<SteadyTimePoint> deadline;            // 绝对超时时间点, 为空表示无超时限制
    Frame frame;                                        // 待推理的输入图像帧, 通常含大内存 DMA句柄
    PreprocessConfig preprocess_config;                 // 预处理配置, 目标尺寸, 色彩空间, 缩放方式等
    CancelToken cancel_token;                           // 外部取消令牌, 默认空, 零开销
    StageTimings timings;                               // 全链路各阶段时间戳记录

    InferenceRequest() = default;
    ~InferenceRequest() = default;
    InferenceRequest(const InferenceRequest&) = delete;
    InferenceRequest& operator=(const InferenceRequest&) = delete;
    InferenceRequest(InferenceRequest&&) noexcept = default;
    InferenceRequest& operator=(InferenceRequest&&) noexcept = default;

    // 是否设置了超时截止时间
    bool HasDeadline() const noexcept;
    // 检查请求在给定时间点是否已超时
    bool IsExpired(SteadyTimePoint now = SteadyClock::now()) const noexcept;
    // 检查请求是否已被外部取消
    bool IsCancelled() const noexcept;
    // 业务字段校验, 留给调度器入口调用, BoundedQueue::Push 不调用以方便单测构造空帧
    Status Validate() const;

private:
    friend struct detail::SchedulerState;
    std::shared_ptr<detail::Completion> completion_;
};

struct InferenceOutput {
    std::uint64_t request_id = 0;                     // 对应的请求 ID, 与 InferenceRequest::request_id 对齐
    std::string source_id;                            // 来源标识, 透传自请求，方便下游按通道分发结果
    std::string trace_id;                             // 链路追踪 ID, 透传自请求
    Status status = Status::Ok();                     // 执行结果状态, 成功或具体错误码/错误信息
    RequestState final_state = RequestState::Created; // 请求最终落定的状态, 正常应为终态, 如 Completed/TimedOut/Cancelled
    std::optional<LetterboxInfo> letterbox_info;      // 预处理缩放/填充参数, 排队期即失败/取消时为空，供后处理坐标还原
    std::vector<Tensor> raw_tensors;                  // NPU 推理输出的原始张量列表
    StageTimings timings;                             // 全链路各阶段时间戳, 从请求移交过来，供调用方统计延迟

    InferenceOutput() = default;
    ~InferenceOutput() = default;
    InferenceOutput(const InferenceOutput&) = delete;
    InferenceOutput& operator=(const InferenceOutput&) = delete;
    InferenceOutput(InferenceOutput&&) noexcept = default;
    InferenceOutput& operator=(InferenceOutput&&) noexcept = default;
};

} // namespace edgeflow