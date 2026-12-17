#include "edgeflow/scheduler/scheduler.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/status.h"
#include "edgeflow/scheduler/bounded_queue.h"
#include "edgeflow/scheduler/request.h"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

namespace edgeflow {
namespace {

// 所有调度器共享编号, 提交失败的编号也不再复用
std::atomic<std::uint64_t> next_id{ 1 };

// 记录本线程正在服务的调度器, 避免 Worker 或同步丢弃回调在 Shutdown 中等待自己
thread_local const detail::SchedulerState* current_scheduler = nullptr;

struct ExecutionScope {
    const detail::SchedulerState* previous;
    explicit ExecutionScope(const detail::SchedulerState* state)
        : previous(std::exchange(current_scheduler, state)) {}
    ~ExecutionScope() {
        current_scheduler = previous;
    }
};

RequestState RejectionState(ErrorCode code) {
    switch (code) {
    case ErrorCode::TimedOut:
        return RequestState::TimedOut;
    case ErrorCode::Cancelled:
        return RequestState::Cancelled;
    case ErrorCode::ResourceExhausted:
        return RequestState::Dropped;
    default:
        return RequestState::Failed;
    }
}

// 仅在查询指标时复制窗口并计算分位数, 排序期间不占用 Worker 的锁
struct Sample {
    double queue_wait; // 队列等待
    double preprocess; // 预处理
    double infer;      // 推理
    double total;      // 总共
};

LatencyStats Summarize(const std::vector<Sample>& samples, double Sample::*field) {
    std::vector<double> values;
    values.reserve(samples.size());
    for (const auto& sample : samples) {
        if (sample.*field >= 0) {
            values.push_back(sample.*field);
        }
    }
    LatencyStats result;
    if (!values.empty()) {
        ComputeLatencyStats(values, result);
    }
    return result;
}

} // namespace

namespace detail {

struct Completion {
    explicit Completion(CompletionCallback cb)
        : callback(std::move(cb)) {}

    bool Advance(RequestState from, RequestState to) noexcept {
        // 原子比较交换 CAS, 完成状态变化
        return CanTransition(from, to) && state.compare_exchange_strong(from, to);
    }

    std::atomic<RequestState> state{ RequestState::Created }; // 当前请求处于什么状态
    CompletionCallback callback;                              // 请求结束执行的回调
};

// 调度器内部状态
// enable_shared_from_this 允许一个已经由 shared_ptr 管理的对象
// 在自己的成员函数中获取指向自己的 shared_ptr
struct SchedulerState : std::enable_shared_from_this<SchedulerState> {
    explicit SchedulerState(SchedulerConfig config)
        : config(std::move(config)) {}

    ~SchedulerState() {
        JoinAndRelease();
    }

    // 推理资源
    SchedulerConfig config;                      // 调度器配置
    TensorDesc input_desc;                       // 输入张量描述
    std::vector<std::vector<Tensor>> inputs;     // 每个 Worker 独立的输入 Tensor
    std::shared_ptr<BoundedQueue> queue;         // 请求队列
    std::shared_ptr<CancelToken::Wakeup> wakeup; //	取消令牌的队列唤醒机制
    std::vector<std::thread> threads;            // 保存工作线程和清理线程
    // 生命周期管理变量
    std::mutex lifecycle_mutex;      // 保护生命周期状态
    std::condition_variable stopped; // 通知等待关闭的线程
    bool stopping = false;           // 是否已经有人发起关闭
    bool closed = false;             // 队列关闭操作是否已经完成
    std::size_t submitting = 0;      // 当前正在执行提交操作的线程调用数量
    std::once_flag joined;           // 保证线程集中回收逻辑只执行一次
    // 性能统计变量
    mutable std::mutex metrics_mutex; // 保护性能统计数据
    SchedulerMetrics counters;        // 请求数量等累计指标
    std::vector<Sample> samples;      // 保存最近一段时间的延迟样本
    std::size_t cursor = 0;           // 环形覆盖位置

    // 启动调度器
    Status Start();
    // 提交请求
    Status Submit(InferenceRequest& request, CompletionCallback callback);
    Status Enqueue(InferenceRequest& request, CompletionCallback callback);
    void RunWorker(std::size_t index);
    void Execute(std::size_t index, InferenceRequest& request);
    void OnDrop(InferenceRequest& request, DropReason reason);
    void Finish(InferenceRequest& request, RequestState terminal, Status status, InferenceOutput output = {});
    SchedulerMetrics Metrics() const;
    void Shutdown(ShutdownMode mode) noexcept;
    void JoinAndRelease() noexcept;
};

Status SchedulerState::Start() {
    // 1. 检查配置
    if (config.workers.empty() || config.metrics_window == 0) {
        return Status::InvalidArgument("workers and metrics_window must be nonempty");
    }
    // 2. 共享请求队列配置, 调度器配置传给 BoundedQueue
    BoundedQueueConfig options;
    options.capacity = config.queue_capacity;
    options.policy = config.policy;
    // 丢弃回调
    options.on_drop = [this](InferenceRequest&& request, DropReason reason) {
        OnDrop(request, reason);
    };
    std::unique_ptr<BoundedQueue> created;
    Status status = BoundedQueue::Create(std::move(options), created);
    if (!status.ok()) {
        return status;
    }
    queue = std::move(created);
    // CancelToken 生命周期可能长于调度器，用 weak_ptr 避免悬空或延长队列寿命
    wakeup = std::make_shared<CancelToken::Wakeup>(
        [weak = std::weak_ptr<BoundedQueue>(queue)] {
            if (auto q = weak.lock()) {
                q->NotifyCancellation();
            }
        }
    );
    samples.reserve(config.metrics_window);
    inputs.resize(config.workers.size());
    for (std::size_t i = 0; i < config.workers.size(); ++i) {
        const auto& worker = config.workers[i];
        if (!worker.backend || !worker.preprocessor || !worker.backend->IsLoaded()) {
            return Status::InvalidArgument("worker requires a loaded backend and a preprocessor");
        }
        const auto& descs = worker.backend->InputDescs();
        if (descs.size() != 1) {
            return Status::Unsupported("scheduler requires one image input");
        }
        const auto& desc = descs.front();
        if (
            desc.dtype != DataType::UInt8 || desc.dims.size() != 4 || desc.dims[0] != 1 ||
            (desc.fmt != TensorFormat::NHWC && desc.fmt != TensorFormat::NCHW) ||
            desc.dims[desc.fmt == TensorFormat::NHWC ? 3 : 1] != 3 || !desc.ByteSize()
        ) {
            return Status::Unsupported("expected one UInt8 RGB/BGR image");
        }
        // 第一个 Worker 的输入描述作为统一标准, 后面的 Worker 必须与它一致
        if (i == 0) {
            input_desc = desc;
        } else if (input_desc.dims != desc.dims || input_desc.fmt != desc.fmt || input_desc.name != desc.name) {
            return Status::InvalidArgument("worker input descriptors differ");
        }
        // 表示当前 Worker 只有一个模型输入
        inputs[i].resize(1);
        // 为模型提前分配内存
        status = Tensor::AllocateUninitialized(desc, inputs[i].front());
        if (!status.ok()) {
            return status;
        }
    }
    threads.reserve(config.workers.size() + 1);
    for (std::size_t i = 0; i < config.workers.size(); ++i) {
        // 创建线程, i 为对应线程的下标编号
        threads.emplace_back([self = shared_from_this(), i] {
            ExecutionScope scope(self.get());
            self->RunWorker(i);
        });
    }
    // 失效请求清理线程
    threads.emplace_back([self = shared_from_this()] {
        ExecutionScope scope(self.get());
        while (self->queue->WaitAndPurgeInactive()) {
            // 队列已在锁外逐条调用 OnDrop, 继续等待下一次失效事件
        }
    });
    return Status::Ok();
}

Status SchedulerState::Submit(InferenceRequest& request, CompletionCallback callback) {
    ExecutionScope scope(this);
    request.request_id = next_id.fetch_add(1);
    request.timings = {};
    request.timings.submit_time = SteadyClock::now();
    {
        std::lock_guard<std::mutex> lock(metrics_mutex);
        ++counters.submitted;
    }
    {
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if (stopping) {
            std::lock_guard<std::mutex> stats_lock(metrics_mutex);
            ++counters.rejected;
            return Status::Unavailable("stopped");
        }
        ++submitting;
    }
    Status status;
    try {
        status = Enqueue(request, std::move(callback));
    } catch (const std::bad_alloc&) {
        status = Status::RuntimeError("out of memory");
    } catch (...) {
        status = Status::RuntimeError("submit failed");
    }
    if (!status.ok()) {
        request.completion_.reset();
        std::lock_guard<std::mutex> lock(metrics_mutex);
        ++counters.rejected;
    }
    {
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if (--submitting == 0 && stopping) {
            stopped.notify_all();
        }
    }
    return status;
}

Status SchedulerState::Enqueue(InferenceRequest& request, CompletionCallback callback) {
    if (!callback || !request.frame.IsOwned()) {
        return Status::InvalidArgument("callback and owned frame required");
    }
    auto status = request.Validate();
    if (!status.ok()) {
        return status;
    }
    auto& prep = request.preprocess_config;
    const auto h = input_desc.fmt == TensorFormat::NHWC ? 1 : 2;
    if (prep.dst_layout != input_desc.fmt || prep.dst_height != input_desc.dims[h] ||
        prep.dst_width != input_desc.dims[h + 1] || (!prep.output_name.empty() && prep.output_name != input_desc.name)) {
        return Status::InvalidArgument("preprocess config mismatches model input");
    }
    prep.output_name = input_desc.name;
    request.cancel_token.RegisterWakeup(wakeup);
    request.completion_ = std::make_shared<Completion>(std::move(callback));
    request.completion_->Advance(RequestState::Created, RequestState::Queued);
    return queue->Push(std::move(request));
}

void SchedulerState::RunWorker(std::size_t index) {
    while (true) {
        InferenceRequest request;
        if (!queue->Pop(request).ok()) {
            return;
        }
        if (request.IsCancelled() || request.IsExpired()) {
            OnDrop(request, request.IsCancelled() ? DropReason::Cancelled : DropReason::Expired);
            continue;
        }
        if (!request.completion_->Advance(RequestState::Queued, RequestState::Running)) {
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(metrics_mutex);
            ++counters.in_flight;
        }
        Execute(index, request);
    }
}

void SchedulerState::Execute(std::size_t index, InferenceRequest& request) {
    auto& worker = config.workers[index];
    auto& timings = request.timings;
    InferenceOutput output;
    Status status;
    try {
        LetterboxInfo info;
        timings.preprocess_start_time = SteadyClock::now();
        status = worker.preprocessor->Run(request.frame, request.preprocess_config, inputs[index].front(), &info);
        timings.preprocess_end_time = SteadyClock::now();
        if (status.ok()) {
            output.letterbox_info = info;
            if (!request.IsCancelled()) {
                timings.infer_start_time = SteadyClock::now();
                status = worker.backend->Run(inputs[index], output.raw_tensors);
                timings.infer_end_time = SteadyClock::now();
            }
        }
    } catch (const std::bad_alloc&) {
        status = Status::RuntimeError("out of memory");
    } catch (...) {
        status = Status::RuntimeError("worker error");
    }
    if (!timings.preprocess_end_time) {
        timings.preprocess_end_time = SteadyClock::now();
    }
    if (timings.infer_start_time && !timings.infer_end_time) {
        timings.infer_end_time = SteadyClock::now();
    }
    if (request.IsCancelled() || status.code() == ErrorCode::Cancelled) {
        Finish(request, RequestState::Cancelled, Status::Cancelled("cancelled"), std::move(output));
    } else {
        const auto terminal = status.ok() ? RequestState::Completed : RequestState::Failed;
        Finish(request, terminal, std::move(status), std::move(output));
    }
}

void SchedulerState::OnDrop(InferenceRequest& request, DropReason reason) {
    switch (reason) {
    case DropReason::DroppedNewest:
        return;
    case DropReason::Expired:
        Finish(request, RequestState::TimedOut, Status::TimedOut("expired"));
        break;
    case DropReason::Cancelled:
    case DropReason::QueueClosed:
        Finish(request, RequestState::Cancelled, Status::Cancelled("cancelled"));
        break;
    case DropReason::Evicted:
        Finish(request, RequestState::Dropped, Status::ResourceExhausted("evicted"));
        break;
    }
}

void SchedulerState::Finish(InferenceRequest& request, RequestState terminal, Status status, InferenceOutput output) {
    auto& completion = *request.completion_;
    const auto from = completion.state.load();
    if (!completion.Advance(from, terminal)) {
        return;
    }

    output.request_id = request.request_id;
    output.source_id = std::move(request.source_id);
    output.trace_id = std::move(request.trace_id);
    output.status = std::move(status);
    output.final_state = terminal;
    if (terminal != RequestState::Completed) {
        output.raw_tensors.clear();
    }
    output.timings = request.timings;
    auto& times = output.timings;
    times.finish_time = SteadyClock::now();
    const Sample sample{
        times.dequeue_time ? times.QueueWaitMs() : -1.0,
        times.preprocess_end_time ? times.PreprocessMs() : -1.0,
        times.infer_end_time ? times.InferMs() : -1.0,
        times.TotalMs()
    };
    {
        std::lock_guard<std::mutex> lock(metrics_mutex);
        if (from == RequestState::Running) {
            --counters.in_flight;
        }
        switch (terminal) {
        case RequestState::Completed:
            ++counters.completed;
            break;
        case RequestState::Failed:
            ++counters.failed;
            break;
        case RequestState::Cancelled:
            ++counters.cancelled;
            break;
        case RequestState::TimedOut:
            ++counters.timed_out;
            break;
        case RequestState::Dropped:
            ++counters.dropped;
            break;
        default:
            break;
        }
        if (samples.size() < config.metrics_window) {
            samples.push_back(sample);
        } else {
            samples[cursor] = sample;
            cursor = (cursor + 1) % config.metrics_window;
        }
    }
    request.frame = Frame{};
    try {
        completion.callback(std::move(output));
    } catch (...) {
        // 请求已完成, 用户异常不影响后续任务, 也不重复通知
    }
}

SchedulerMetrics SchedulerState::Metrics() const {
    SchedulerMetrics result;
    std::vector<Sample> snapshot;
    {
        std::lock_guard<std::mutex> lock(metrics_mutex);
        result = counters;
        snapshot = samples;
    }
    result.queue = queue->Stats();
    result.queue_wait = Summarize(snapshot, &Sample::queue_wait);
    result.preprocess = Summarize(snapshot, &Sample::preprocess);
    result.infer = Summarize(snapshot, &Sample::infer);
    result.total = Summarize(snapshot, &Sample::total);
    return result;
}

void SchedulerState::Shutdown(ShutdownMode mode) noexcept {
    // 改动：首个请求关闭的线程负责操作队列，Abort 可同步触发用户回调，必须在锁外执行。
    bool initiate = false;
    {
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        initiate = !stopping;
        stopping = true;
    }
    if (initiate) {
        ExecutionScope scope(this);
        if (mode == ShutdownMode::Drain) {
            queue->Close();
        } else {
            queue->Abort();
        }
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        closed = true;
        stopped.notify_all();
    }
    if (current_scheduler == this) {
        return;
    }
    std::call_once(joined, [this] {
        std::unique_lock<std::mutex> lock(lifecycle_mutex);
        stopped.wait(lock, [this] {
            return closed && submitting == 0;
        });
        lock.unlock();
        JoinAndRelease();
    });
}

void SchedulerState::JoinAndRelease() noexcept {
    for (auto& thread : threads) {
        if (thread.get_id() == std::this_thread::get_id()) {
            thread.detach();
        } else {
            thread.join();
        }
    }
    threads.clear();
    inputs.clear();
    while (!config.workers.empty()) {
        config.workers.pop_back();
    }
}

} // namespace detail

InferenceScheduler::InferenceScheduler(std::shared_ptr<detail::SchedulerState> state)
    : state_(std::move(state)) {}

InferenceScheduler::~InferenceScheduler() {
    Shutdown(ShutdownMode::CancelQueued);
}

Status InferenceScheduler::Create(SchedulerConfig config, std::unique_ptr<InferenceScheduler>& out) {
    // 调度器状态
    std::shared_ptr<detail::SchedulerState> state;
    try {
        state = std::make_shared<detail::SchedulerState>(std::move(config));
        Status status = state->Start();
        if (!status.ok()) {
            return status;
        }
        out.reset(new InferenceScheduler(state));
        return Status::Ok();
    } catch (...) {
        // 创建出了 state 和 queue 则关闭
        if (state && state->queue) {
            state->Shutdown(ShutdownMode::CancelQueued);
        }
        // 逆序销毁 config 中仍然持有的 SchedulerWorker 对象
        while (!config.workers.empty()) {
            config.workers.pop_back();
        }
        return Status::ResourceExhausted("start failed");
    }
}

// 异步提交请求
Status InferenceScheduler::Submit(InferenceRequest&& request, CompletionCallback callback) {
    auto state = state_;
    return state->Submit(request, std::move(callback));
}

// 通过 Future 获取推理结果
std::future<InferenceOutput> InferenceScheduler::SubmitFuture(InferenceRequest&& request) {
    // std::function 要求对象必须可拷贝, std::promise 是只移不可拷贝的, 所以套一层 std::shared_ptr
    auto promise = std::make_shared<std::promise<InferenceOutput>>();
    auto future = promise->get_future();
    InferenceOutput failure;
    try {
        failure.source_id = request.source_id;
        failure.trace_id = request.trace_id;
        Status status = Submit(std::move(request), [promise](InferenceOutput&& output) {
            promise->set_value(std::move(output));
        });
        if (status.ok()) {
            return future;
        }
        failure.status = std::move(status);
    } catch (...) {
        failure.status = Status::RuntimeError("submit failed");
    }
    // 失败, 防止调用者一直 future.get() 这里手动调用 promise->set_value
    failure.request_id = request.request_id;
    failure.final_state = RejectionState(failure.status.code());
    failure.timings.submit_time = request.timings.submit_time;
    failure.timings.finish_time = SteadyClock::now();
    promise->set_value(std::move(failure));
    return future;
}

// 获得元数据
SchedulerMetrics InferenceScheduler::Metrics() const {
    return state_->Metrics();
}

// 关闭调度器
void InferenceScheduler::Shutdown(ShutdownMode mode) noexcept {
    auto state = state_;
    state->Shutdown(mode);
}

} // namespace edgeflow