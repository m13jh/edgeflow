#include "edgeflow/backend/mock_backend.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/preprocess/cpu_preprocessor.h"
#include "edgeflow/scheduler/scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace edgeflow;
using namespace std::chrono_literals;
using Policy = BackpressurePolicy;
using State = RequestState;
using Scheduler = std::unique_ptr<InferenceScheduler>;

std::atomic<int> g_failures{ 0 };
std::mutex g_log_mutex;

#define CHECK(expr)                                                                   \
    do {                                                                              \
        if (!(expr)) {                                                                \
            std::lock_guard<std::mutex> log_lock(g_log_mutex);                        \
            std::cerr << __FILE__ << ":" << __LINE__ << " CHECK(" #expr ") failed\n"; \
            g_failures.fetch_add(1, std::memory_order_relaxed);                       \
        }                                                                             \
    } while (0)

MockBackendSpec Spec() {
    MockBackendSpec spec;
    spec.input_descs.front().dims = { 1, 4, 4, 3 };
    spec.output_descs.front().dims = { 1, 8 };
    return spec;
}

ModelConfig Model() {
    ModelConfig model;
    model.model_path = "memory.mock";
    return model;
}

SchedulerWorker Worker(MockBackendSpec spec = Spec()) {
    auto backend = std::make_unique<MockBackend>(std::move(spec));
    CHECK(backend->Load(Model()).ok());
    return { std::move(backend), std::make_unique<CpuPreprocessor>() };
}

Scheduler Create(SchedulerConfig config) {
    Scheduler scheduler;
    const auto status = InferenceScheduler::Create(std::move(config), scheduler);
    if (!status.ok()) {
        std::cerr << status.message() << '\n';
        std::abort();
    }
    return scheduler;
}

Scheduler Single(MockBackendSpec spec = Spec(), Policy policy = Policy::Reject, std::size_t capacity = 8) {
    SchedulerConfig config;
    config.policy = policy;
    config.queue_capacity = capacity;
    config.workers.push_back(Worker(std::move(spec)));
    return Create(std::move(config));
}

InferenceRequest Request(CancelToken token = {}) {
    InferenceRequest request;
    request.source_id = "camera";
    request.trace_id = "trace";
    request.preprocess_config.dst_width = 4;
    request.preprocess_config.dst_height = 4;
    request.cancel_token = std::move(token);
    CHECK(Frame::AllocateHost({ 4, 4, PixelFormat::RGB888 }, request.frame).ok());
    request.frame.MutableData()[0] = 42;
    return request;
}

// 用条件变量精确卡住第一次 Run，避免并发边界测试依赖粗糙的 sleep 估计
class Gate {
public:
    MockBackendSpec BlockingSpec() {
        auto spec = Spec();
        spec.on_run_enter = [this](std::size_t attempt) {
            if (attempt == 1) {
                Enter();
            }
        };
        spec.on_run_exit = [this](std::size_t) {
            ++exits;
        };
        return spec;
    }

    void Enter() {
        std::unique_lock<std::mutex> lock(mutex_);
        entered_ = true;
        cv_.notify_all();
        CHECK(cv_.wait_for(lock, 10s, [&] {
            return released_;
        }));
    }

    void Wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        CHECK(cv_.wait_for(lock, 5s, [&] {
            return entered_;
        }));
    }

    void Release() {
        std::lock_guard<std::mutex> lock(mutex_);
        released_ = true;
        cv_.notify_all();
    }

    std::atomic<int> exits{ 0 };

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool entered_ = false;
    bool released_ = false;
};

/**
 * 1. 验证 MockBackend 的 delay_us 校验与模拟耗时、按次故障注入、进入/退出钩子与 Reset
 */
void TestMockBackend() {
    auto spec = Spec();
    std::vector<std::size_t> entered;
    std::vector<std::size_t> exited;
    spec.on_run_enter = [&](std::size_t attempt) {
        entered.push_back(attempt);
    };
    spec.on_run_exit = [&](std::size_t attempt) {
        exited.push_back(attempt);
    };
    spec.fault_injector = [](std::size_t attempt) {
        return attempt == 2 ? Status::IoError("once") : Status::Ok();
    };

    MockBackend backend(std::move(spec));
    auto model = Model();
    for (const auto* value : { "", "-1", "1ms", " 5", "18446744073709551615", "18446744073709551616" }) {
        model.backend_options["delay_us"] = value;
        CHECK(backend.Load(model).code() == ErrorCode::InvalidArgument);
    }
    model.backend_options["delay_us"] = "2000";
    CHECK(backend.Load(model).ok());

    std::vector<Tensor> inputs(1);
    std::vector<Tensor> outputs;
    // 输入校验失败不计入 attempt_count
    CHECK(!backend.Run(inputs, outputs).ok() && backend.attempt_count() == 0);
    CHECK(Tensor::Allocate(backend.InputDescs().front(), inputs.front()).ok());

    const auto start = SteadyClock::now();
    CHECK(backend.Run(inputs, outputs).ok());
    CHECK(SteadyClock::now() - start >= 2ms);
    CHECK(backend.Run(inputs, outputs).code() == ErrorCode::IoError && outputs.empty());
    CHECK(backend.Run(inputs, outputs).ok());
    CHECK(backend.attempt_count() == 3 && backend.run_count() == 2);
    CHECK((entered == std::vector<std::size_t>{ 1, 2, 3 } && exited == entered));

    backend.Reset();
    CHECK(backend.attempt_count() == 0 && backend.run_count() == 0);
}

/**
 * 2. 验证 Submit 回调 / SubmitFuture、分段耗时采集、滑动窗口与 SchedulerMetrics 快照
 */
void TestSubmissionAndMetrics() {
    SchedulerConfig config;
    config.metrics_window = 2;
    auto spec = Spec();
    spec.run_delay_us = 1000;
    config.workers.push_back(Worker(std::move(spec)));
    auto scheduler = Create(std::move(config));

    std::promise<InferenceOutput> delivered;
    auto callback_result = delivered.get_future();
    CHECK(scheduler->Submit(Request(), [&](InferenceOutput&& output) {
                       // 验证回调内可无死锁读取 Metrics，且用户回调抛异常不影响 Worker
                       CHECK(scheduler->Metrics().completed == 1);
                       delivered.set_value(std::move(output));
                       throw std::runtime_error("callback");
                   })
              .ok());

    auto first = callback_result.get();
    CHECK(first.status.ok() && first.final_state == State::Completed);
    CHECK(first.source_id == "camera" && first.trace_id == "trace");
    CHECK(first.letterbox_info && first.letterbox_info->Validate().ok());
    CHECK(first.raw_tensors.size() == 1 && first.raw_tensors[0].Validate().ok());
    CHECK(first.raw_tensors[0].Data<float>()[0] == 42.0f / 1000.0f);

    const auto& t = first.timings;
    CHECK(t.submit_time && t.enqueue_time && t.dequeue_time && t.preprocess_start_time && t.preprocess_end_time);
    CHECK(t.infer_start_time && t.infer_end_time && t.finish_time);
    CHECK(t.submit_time <= t.enqueue_time && t.enqueue_time <= t.dequeue_time && t.dequeue_time <= t.preprocess_start_time);
    CHECK(t.preprocess_start_time <= t.preprocess_end_time && t.preprocess_end_time <= t.infer_start_time);
    CHECK(t.infer_start_time <= t.infer_end_time && t.infer_end_time <= t.finish_time);
    CHECK(t.InferMs() >= 1.0 && t.TotalMs() >= t.InferMs());

    auto second = scheduler->SubmitFuture(Request()).get();
    auto third = scheduler->SubmitFuture(Request()).get();
    CHECK(second.status.ok() && third.status.ok());
    CHECK(first.request_id > 0 && first.request_id < second.request_id && second.request_id < third.request_id);

    scheduler->Shutdown();
    const auto m = scheduler->Metrics();
    CHECK(m.submitted == 3 && m.completed == 3 && m.in_flight == 0 && m.rejected == 0);
    CHECK(m.queue.pushed_count == 3 && m.queue.popped_count == 3 && m.queue.closed);
    CHECK(m.queue_wait.count == 2 && m.preprocess.count == 2 && m.infer.count == 2 && m.total.count == 2);
    CHECK(m.total.max_ms == std::max(second.timings.TotalMs(), third.timings.TotalMs()));
    CHECK(m.infer.min_ms >= 1.0 && m.infer.p95_ms <= m.total.max_ms);
}

/**
 * 3. 验证同步拒绝：非法配置、非自有 Frame 拒绝入队、空回调、参数不匹配、预取消/预过期与关闭后提交
 */
void TestSynchronousRejection() {
    Scheduler empty;
    CHECK(InferenceScheduler::Create({}, empty).code() == ErrorCode::InvalidArgument);

    SchedulerConfig config;
    config.workers.push_back(Worker());
    config.workers.front().backend->Reset();
    CHECK(!InferenceScheduler::Create(std::move(config), empty).ok() && !empty);

    auto scheduler = Single();
    std::uint8_t pixels[48]{};
    auto borrowed = Request();
    CHECK(Frame::FromHostView({ 4, 4, PixelFormat::RGB888 }, pixels, sizeof(pixels), borrowed.frame).ok());
    CHECK(borrowed.Validate().ok() && !borrowed.frame.IsOwned());

    std::atomic<int> calls{ 0 };
    CHECK(scheduler->Submit(std::move(borrowed), [&](InferenceOutput&&) {
                       ++calls;
                   })
              .code() == ErrorCode::InvalidArgument);
    auto failed = scheduler->SubmitFuture(std::move(borrowed));
    CHECK(failed.wait_for(0ms) == std::future_status::ready);
    CHECK(failed.get().status.code() == ErrorCode::InvalidArgument);

    // 空回调同步拒绝
    CHECK(scheduler->Submit(Request(), nullptr).code() == ErrorCode::InvalidArgument);

    auto invalid = Request();
    invalid.preprocess_config.dst_height = 0;
    CHECK(scheduler->SubmitFuture(std::move(invalid)).get().status.code() == ErrorCode::InvalidArgument);

    auto mismatch = Request();
    mismatch.preprocess_config.dst_height = 5;
    CHECK(scheduler->SubmitFuture(std::move(mismatch)).get().status.code() == ErrorCode::InvalidArgument);

    auto token = CancelToken::Create();
    token.Cancel();
    CHECK(scheduler->SubmitFuture(Request(token)).get().final_state == State::Cancelled);

    auto late = Request();
    late.deadline = SteadyClock::now();
    CHECK(scheduler->SubmitFuture(std::move(late)).get().final_state == State::TimedOut);

    scheduler->Shutdown();
    CHECK(scheduler->SubmitFuture(Request()).get().status.code() == ErrorCode::Unavailable);
    CHECK(calls == 0 && scheduler->Metrics().rejected == 8 && scheduler->Metrics().queue.pushed_count == 0);
}

/**
 * 4. 验证排队期取消/超时、运行中不可中断边界以及调度器析构后 CancelToken 安全性
 */
void TestCancellationAndDeadline() {
    Gate gate;
    auto scheduler = Single(gate.BlockingSpec());

    auto running_token = CancelToken::Create();
    auto running = scheduler->SubmitFuture(Request(running_token));
    gate.Wait();

    auto shared_token = CancelToken::Create();
    auto a = scheduler->SubmitFuture(Request(shared_token));
    auto b = scheduler->SubmitFuture(Request(shared_token));
    auto request = Request();
    request.deadline = SteadyClock::now() + 100ms;
    auto expired = scheduler->SubmitFuture(std::move(request));

    // 所有 Worker 均在忙时，排队期取消与超时由后台清理线程及时完成
    CHECK(shared_token.Cancel());
    CHECK(a.wait_for(2s) == std::future_status::ready && b.wait_for(2s) == std::future_status::ready);
    CHECK(expired.wait_for(2s) == std::future_status::ready);
    CHECK(a.get().final_state == State::Cancelled && b.get().status.code() == ErrorCode::Cancelled);

    auto timeout = expired.get();
    CHECK(timeout.final_state == State::TimedOut && timeout.status.code() == ErrorCode::TimedOut);
    CHECK(!timeout.letterbox_info && !timeout.timings.infer_start_time);
    CHECK(scheduler->Metrics().in_flight == 1 && scheduler->Metrics().queue.current_size == 0);

    // 运行中不可中断边界：取消不会强杀正在执行硬件推理的 Worker，必须等 Run 自然退出
    running_token.Cancel();
    CHECK(running.wait_for(0ms) == std::future_status::timeout && gate.exits == 0);
    gate.Release();
    auto result = running.get();
    CHECK(gate.exits == 1 && result.final_state == State::Cancelled);
    CHECK(result.timings.infer_end_time && result.raw_tensors.empty());

    auto survivor = CancelToken::Create();
    CHECK(scheduler->SubmitFuture(Request(survivor)).get().status.ok());

    scheduler->Shutdown();
    const auto m = scheduler->Metrics();
    CHECK(m.cancelled == 3 && m.timed_out == 1 && m.completed == 1 && m.rejected == 0);
    CHECK(m.infer.count == 2 && m.total.count == 5 && m.queue.cancelled_count == 2);

    // 调度器销毁后触发旧 CancelToken 必须安全无悬空
    scheduler.reset();
    CHECK(survivor.Cancel());
}

// 探针预处理器：验证每 Worker 专属缓冲地址全程复用，同时按次注入预处理故障/异常/取消窗口
class ProbePreprocessor final : public IPreprocessor {
public:
    Gate gate;

    const char* Name() const noexcept override {
        return "probe";
    }

    Status Run(const Frame& src, const PreprocessConfig& config, Tensor& dst, LetterboxInfo* info) override {
        if (!address_) {
            address_ = dst.RawData();
        }
        CHECK(address_ && address_ == dst.RawData());
        if (++calls_ == 1) {
            return Status::IoError("preprocess");
        }
        if (calls_ == 2) {
            throw std::bad_alloc();
        }
        if (calls_ == 3) {
            gate.Enter();
        }
        auto status = cpu_.Run(src, config, dst, info);
        CHECK(address_ == dst.RawData());
        return status;
    }

private:
    CpuPreprocessor cpu_;
    int calls_ = 0;
    const void* address_ = nullptr;
};

/**
 * 5. 验证单帧推理/预处理失败隔离（Worker 不退出，缓冲持续复用，后续帧继续成功）
 */
void TestFaultIsolation() {
    auto spec = Spec();
    spec.fault_injector = [](std::size_t attempt) {
        if (attempt == 1) {
            return Status::IoError("inference");
        }
        if (attempt == 2) {
            throw std::runtime_error("backend");
        }
        return Status::Ok();
    };
    auto worker = Worker(std::move(spec));
    auto* backend = static_cast<MockBackend*>(worker.backend.get());
    auto probe = std::make_unique<ProbePreprocessor>();
    auto& gate = probe->gate;
    worker.preprocessor = std::move(probe);

    SchedulerConfig config;
    config.workers.push_back(std::move(worker));
    auto scheduler = Create(std::move(config));

    // 第 1/2 帧：预处理返回错误与抛出 bad_alloc
    for (int i = 0; i < 2; ++i) {
        auto failed = scheduler->SubmitFuture(Request()).get();
        CHECK(failed.final_state == State::Failed && failed.timings.preprocess_end_time);
        CHECK(!failed.letterbox_info && !failed.timings.infer_start_time);
    }

    // 第 3 帧：预处理阶段取消，在进 backend->Run 前短路
    auto token = CancelToken::Create();
    auto cancelled = scheduler->SubmitFuture(Request(token));
    gate.Wait();
    token.Cancel();
    gate.Release();
    CHECK(cancelled.get().final_state == State::Cancelled && backend->attempt_count() == 0);

    // 第 4/5 帧：后端返回 IoError 与抛出异常
    for (int i = 0; i < 2; ++i) {
        auto failed = scheduler->SubmitFuture(Request()).get();
        CHECK(failed.final_state == State::Failed && failed.timings.infer_end_time);
        CHECK(failed.status.code() == (i == 0 ? ErrorCode::IoError : ErrorCode::RuntimeError));
    }

    // 第 6 帧：Worker 依然存活并正常完成推理
    CHECK(scheduler->SubmitFuture(Request()).get().status.ok());
    CHECK(backend->attempt_count() == 3 && backend->run_count() == 1);

    scheduler->Shutdown();
    const auto m = scheduler->Metrics();
    CHECK(m.failed == 4 && m.completed == 1 && m.cancelled == 1 && m.in_flight == 0);
}

/**
 * 6. 验证 Reject / DropNewest / DropOldest 背压路径与指标守恒
 */
void TestBackpressure() {
    for (const auto policy : { Policy::Reject, Policy::DropNewest, Policy::DropOldest }) {
        Gate gate;
        auto scheduler = Single(gate.BlockingSpec(), policy, 1);
        auto running = scheduler->SubmitFuture(Request());
        gate.Wait();

        auto old = scheduler->SubmitFuture(Request());
        std::atomic<int> callbacks{ 0 };
        auto status = scheduler->Submit(Request(), [&](InferenceOutput&& output) {
            ++callbacks;
            CHECK(output.final_state == State::Dropped);
            CHECK(scheduler->Metrics().dropped == 2);
        });
        auto newest = scheduler->SubmitFuture(Request());

        if (policy == Policy::DropOldest) {
            CHECK(status.ok() && callbacks == 1 && old.get().final_state == State::Dropped);
        } else {
            CHECK(status.code() == ErrorCode::ResourceExhausted && callbacks == 0);
            CHECK(newest.wait_for(0ms) == std::future_status::ready);
            auto rejected = newest.get();
            CHECK(rejected.status.code() == ErrorCode::ResourceExhausted && rejected.final_state == State::Dropped);
            CHECK(rejected.source_id == "camera" && rejected.trace_id == "trace" && rejected.request_id != 0);
        }

        gate.Release();
        scheduler->Shutdown();
        CHECK(running.get().status.ok());
        CHECK((policy == Policy::DropOldest ? newest : old).get().status.ok());

        const auto m = scheduler->Metrics();
        CHECK(m.submitted == 4 && m.completed == 2);
        CHECK(m.dropped == (policy == Policy::DropOldest ? 2u : 0u));
        CHECK(m.rejected == (policy == Policy::DropOldest ? 0u : 2u));
        CHECK(m.queue.dropped_newest_count == (policy == Policy::DropNewest ? 2u : 0u));
    }
}

/**
 * 7. 验证 Drain / CancelQueued 两种优雅退出、并发调用、回调内自关闭及逆序销毁约束
 */
void TestShutdown() {
    for (const auto mode : { ShutdownMode::Drain, ShutdownMode::CancelQueued }) {
        Gate gate;
        auto scheduler = Single(gate.BlockingSpec(), Policy::Block, 1);
        auto running = scheduler->SubmitFuture(Request());
        gate.Wait();

        auto queued = scheduler->SubmitFuture(Request());
        auto blocked = std::async(std::launch::async, [&] {
            return scheduler->SubmitFuture(Request()).get();
        });
        const auto limit = SteadyClock::now() + 3s;
        while (scheduler->Metrics().submitted != 3 && SteadyClock::now() < limit) {
            std::this_thread::yield();
        }
        CHECK(scheduler->Metrics().submitted == 3);

        auto stop = std::async(std::launch::async, [&] {
            scheduler->Shutdown(mode);
        });
        CHECK(blocked.get().status.code() == ErrorCode::Unavailable);

        auto concurrent = std::async(std::launch::async, [&] {
            scheduler->Shutdown(mode == ShutdownMode::Drain ? ShutdownMode::CancelQueued : ShutdownMode::Drain);
        });
        CHECK(stop.wait_for(0ms) == std::future_status::timeout);
        CHECK(concurrent.wait_for(0ms) == std::future_status::timeout);
        CHECK(running.wait_for(0ms) == std::future_status::timeout);
        if (mode == ShutdownMode::CancelQueued) {
            CHECK(queued.wait_for(2s) == std::future_status::ready);
        } else {
            CHECK(queued.wait_for(0ms) == std::future_status::timeout);
        }

        gate.Release();
        stop.get();
        concurrent.get();
        scheduler->Shutdown();

        CHECK(running.get().status.ok());
        CHECK(queued.get().final_state == (mode == ShutdownMode::Drain ? State::Completed : State::Cancelled));
        const auto m = scheduler->Metrics();
        CHECK(m.rejected == 1 && m.in_flight == 0 && m.queue.current_size == 0);
        CHECK(m.queue.aborted_count == (mode == ShutdownMode::Drain ? 0u : 1u));
    }

    // 回调内发起关闭不得自等待死锁；随后外部线程负责回收全部线程
    auto scheduler = Single();
    std::promise<void> stopped;
    CHECK(scheduler->Submit(Request(), [&](InferenceOutput&&) {
                       scheduler->Shutdown();
                       stopped.set_value();
                   })
              .ok());
    stopped.get_future().get();
    scheduler->Shutdown();
    CHECK(scheduler->Metrics().completed == 1);

    // 析构自动关闭且 Worker 按 2 -> 1 -> 0 逆序销毁（对齐 RKNN dup -> primary 约束）
    std::vector<int> order;
    SchedulerConfig config;
    for (int i : { 0, 1, 2 }) {
        auto spec = Spec();
        std::shared_ptr<int> marker(new int(i), [&](int* value) {
            order.push_back(*value);
            delete value;
        });
        spec.on_run_enter = [marker](std::size_t) {};
        config.workers.push_back(Worker(std::move(spec)));
    }
    auto automatic = Create(std::move(config));
    auto pending = automatic->SubmitFuture(Request());
    automatic.reset();
    const auto final_state = pending.get().final_state;
    CHECK(final_state == State::Completed || final_state == State::Cancelled);
    CHECK((order == std::vector<int>{ 2, 1, 0 }));
}

std::size_t ThreadCount() {
    std::size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) {
        (void)entry;
        ++count;
    }
    return count;
}

void StressRound(ShutdownMode mode) {
    SchedulerConfig config;
    config.workers.push_back(Worker());
    config.workers.push_back(Worker());
    config.queue_capacity = 8;
    config.metrics_window = 16;
    config.policy = Policy::DropOldest;
    auto scheduler = Create(std::move(config));

    std::mutex mutex;
    std::set<std::uint64_t> ids;
    constexpr int kPerProducer = 64;
    std::atomic<int> accepted{ 0 };
    std::vector<std::thread> producers;
    for (int i = 0; i < 4; ++i) {
        producers.emplace_back([&] {
            for (int j = 0; j < kPerProducer; ++j) {
                auto request = Request();
                request.priority = static_cast<RequestPriority>(j % kPriorityCount);
                auto status = scheduler->Submit(std::move(request), [&](InferenceOutput&& output) {
                    CHECK(IsTerminalState(output.final_state));
                    std::lock_guard<std::mutex> lock(mutex);
                    CHECK(ids.insert(output.request_id).second);
                });
                if (status.ok()) {
                    ++accepted;
                } else {
                    CHECK(status.code() == ErrorCode::Unavailable);
                }
            }
        });
    }
    while (accepted.load() < kPerProducer) {
        std::this_thread::yield();
    }
    scheduler->Shutdown(mode);
    for (auto& producer : producers) {
        producer.join();
    }

    const auto m = scheduler->Metrics();
    CHECK(ids.size() == static_cast<std::size_t>(accepted.load()));
    CHECK(m.submitted == 4 * kPerProducer && m.submitted == ids.size() + m.rejected);
    CHECK(m.completed + m.cancelled + m.dropped == ids.size());
    CHECK(m.queue.pushed_count == ids.size() && m.queue.peak_size <= 8 && m.total.count == 16);
    CHECK(m.in_flight == 0 && m.queue.current_size == 0);
}

/**
 * 8. 验证 30 轮并发启停零挂起线程、零 FD 泄漏与受控 RSS
 */
void TestRepeatedLifecycle() {
    for (int i = 0; i < 4; ++i) {
        StressRound(ShutdownMode::Drain);
    }

    ProcessSample before{};
    ProcessSample after{};
    CHECK(ProcessProbe::CollectSelf(before).ok());
    const auto threads = ThreadCount();

    for (int i = 0; i < 30; ++i) {
        StressRound(i % 2 ? ShutdownMode::Drain : ShutdownMode::CancelQueued);
    }

    const auto limit = SteadyClock::now() + 1s;
    while (ThreadCount() > threads && SteadyClock::now() < limit) {
        std::this_thread::yield();
    }
    CHECK(ThreadCount() <= threads);
    CHECK(ProcessProbe::CollectSelf(after).ok());

    const auto delta = ProcessProbe::ComputeDelta(before, after, 0);
    std::cout << "30 rounds: fd delta=" << delta.open_fds_delta << ", threads=" << threads << " -> " << ThreadCount()
              << ", RSS delta=" << delta.vm_rss_delta_kib << " KiB\n";
    CHECK(delta.open_fds_delta == 0);
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
    CHECK(delta.vm_rss_delta_kib < 4096);
#endif
}

// 后端错误与预处理错误分别注入，验证熔断只通知一次且不改变状态机
void TestCircuitBreakerOnBackendErrors() {
    for (auto error : { Status::TimedOut("timeout"), Status::Unavailable("device") }) {
        Gate gate;
        auto spec = gate.BlockingSpec();
        spec.forced_run_status = error;
        SchedulerConfig config;
        config.workers.push_back(Worker(std::move(spec)));
        std::atomic<int> notices{ 0 };
        Scheduler scheduler;
        config.circuit_breaker.on_trip = [&](const std::string& reason) {
            CHECK(!reason.empty() && scheduler->Metrics().circuit_reason == reason);
            ++notices;
            throw std::runtime_error("notification");
        };
        scheduler = Create(std::move(config));
        auto first = scheduler->SubmitFuture(Request());
        gate.Wait();
        auto next = scheduler->SubmitFuture(Request());
        gate.Release();
        const auto failure = first.get();
        const auto rejected = next.get();
        CHECK(failure.final_state == State::Failed && failure.status.code() == error.code());
        CHECK(rejected.final_state == State::Failed && rejected.status.code() == ErrorCode::Unavailable);
        CHECK(!rejected.timings.infer_start_time);
        CHECK(scheduler->Submit(Request(), [](InferenceOutput&&) {}).code() == ErrorCode::Unavailable);
        scheduler->Shutdown();
        const auto m = scheduler->Metrics();
        CHECK(scheduler->IsCircuitOpen() && m.circuit_open && notices == 1);
        CHECK(m.failed == 2 && m.rejected == 1 && m.timed_out == 0);
        CHECK(m.backend_timeouts == (error.code() == ErrorCode::TimedOut ? 1u : 0u));
    }
    SchedulerConfig config;
    auto spec = Spec();
    spec.fault_injector = [](std::size_t n) {
        if (n == 2) {
            return Status::Ok();
        }
        if (n == 4) {
            return Status::RuntimeError("runtime");
        }
        return Status::IoError("io");
    };
    config.workers.push_back(Worker(std::move(spec)));
    config.circuit_breaker.consecutive_failure_threshold = 2;
    auto scheduler = Create(std::move(config));
    for (int i = 1; i <= 4; ++i) {
        CHECK(scheduler->SubmitFuture(Request()).get().status.ok() == (i == 2));
        CHECK(scheduler->IsCircuitOpen() == (i == 4));
    }
    SchedulerConfig prep;
    auto worker = Worker();
    worker.preprocessor = std::make_unique<ProbePreprocessor>();
    prep.workers.push_back(std::move(worker));
    prep.circuit_breaker.consecutive_failure_threshold = 1;
    scheduler = Create(std::move(prep));
    CHECK(scheduler->SubmitFuture(Request()).get().status.code() == ErrorCode::IoError);
    CHECK(!scheduler->IsCircuitOpen());
    SchedulerConfig disabled;
    auto mock = Spec();
    mock.forced_run_status = Status::TimedOut("backend");
    disabled.workers.push_back(Worker(std::move(mock)));
    disabled.circuit_breaker.trip_on_timeout = false;
    scheduler = Create(std::move(disabled));
    CHECK(scheduler->SubmitFuture(Request()).get().final_state == State::Failed);
    CHECK(!scheduler->IsCircuitOpen() && scheduler->Metrics().backend_timeouts == 1);

    // 保留队列时由 Worker 取完旧任务，但不得再次进入后端；告警可重入关闭
    Gate gated;
    auto stopped = gated.BlockingSpec();
    stopped.forced_run_status = Status::Unavailable("offline");
    SchedulerConfig drain;
    drain.workers.push_back(Worker(std::move(stopped)));
    drain.circuit_breaker.abort_queued_on_trip = false;
    drain.circuit_breaker.on_trip = [&](const std::string&) {
        scheduler->Shutdown();
    };
    scheduler = Create(std::move(drain));
    auto running = scheduler->SubmitFuture(Request());
    gated.Wait();
    auto queued = scheduler->SubmitFuture(Request());
    gated.Release();
    CHECK(running.get().status.code() == ErrorCode::Unavailable);
    auto skipped = queued.get();
    CHECK(skipped.status.code() == ErrorCode::Unavailable && !skipped.timings.infer_start_time);
    scheduler->Shutdown();
    CHECK(gated.exits == 1 && scheduler->Metrics().queue.aborted_count == 0);

    // 让长耗时在 Run 返回时被观察，即使没有 Watchdog 采样也应熔断
    SchedulerConfig elapsed;
    auto slow = Spec();
    slow.run_delay_us = 3500;
    elapsed.circuit_breaker.infer_timeout = 1ms;
    elapsed.workers.push_back(Worker(std::move(slow)));
    scheduler = Create(std::move(elapsed));
    auto late = scheduler->SubmitFuture(Request()).get();
    CHECK(late.final_state == State::Failed && late.status.code() == ErrorCode::TimedOut);
    CHECK(late.raw_tensors.empty() && scheduler->Metrics().backend_timeouts == 1 && scheduler->IsCircuitOpen());
}

// 两核都停在 Mock Run，证明无需任何 Worker 返回就可清空队列
void TestCircuitBreakerWatchdogInFlight() {
    const auto before = ThreadCount();
    Gate gates[2];
    std::atomic<int> trips{ 0 };
    SchedulerConfig config;
    for (auto& gate : gates) {
        config.workers.push_back(Worker(gate.BlockingSpec()));
    }
    config.circuit_breaker.infer_timeout = 80ms;
    config.circuit_breaker.on_trip = [&](const std::string&) {
        ++trips;
    };
    auto scheduler = Create(std::move(config));
    auto request = Request();
    auto pixels = std::make_shared<std::vector<std::uint8_t>>(48);
    std::weak_ptr<std::vector<std::uint8_t>> owner = pixels;
    CHECK(Frame::FromExternalHost({ 4, 4, PixelFormat::RGB888 }, pixels->data(), 48, pixels, request.frame).ok());
    pixels.reset();
    auto a = scheduler->SubmitFuture(std::move(request));
    auto b = scheduler->SubmitFuture(Request());
    gates[0].Wait();
    gates[1].Wait();
    CHECK(owner.expired());
    auto c = scheduler->SubmitFuture(Request());
    CHECK(c.wait_for(2s) == std::future_status::ready);
    CHECK(gates[0].exits == 0 && gates[1].exits == 0 && scheduler->IsCircuitOpen());
    CHECK(scheduler->Submit(Request(), [](InferenceOutput&&) {}).code() == ErrorCode::Unavailable);
    for (auto& gate : gates) {
        gate.Release();
    }
    scheduler->Shutdown();
    auto dropped = c.get();
    CHECK(dropped.final_state == State::Failed && dropped.status.code() == ErrorCode::Unavailable);
    for (auto* f : { &a, &b }) {
        auto result = f->get();
        CHECK(result.final_state == State::Failed && result.status.code() == ErrorCode::TimedOut && result.raw_tensors.empty());
    }
    CHECK(trips == 1 && scheduler->Metrics().backend_timeouts == 2);
    const auto end = SteadyClock::now() + 1s;
    while (ThreadCount() > before && SteadyClock::now() < end) {
        std::this_thread::yield();
    }
    CHECK(ThreadCount() <= before);
}

// 只验证 DMA 句柄传递，不依赖 RGA 或 RKNN，也不直接访问设备内存
struct DmaProbe {
    int fd = -1;
    int runs = 0;
    Gate gate;
};

class DmaPrep final : public IPreprocessor {
public:
    explicit DmaPrep(DmaProbe& probe)
        : probe_(probe) {}
    const char* Name() const noexcept override {
        return "dma-probe";
    }
    Status Run(const Frame&, const PreprocessConfig&, Tensor& tensor, LetterboxInfo*) override {
        if (probe_.fd < 0) {
            probe_.fd = tensor.DmaFd();
        }
        CHECK(probe_.fd >= 0 && tensor.DmaFd() == probe_.fd && tensor.DmaMapping());
        return Status::Ok();
    }

private:
    DmaProbe& probe_;
};

class DmaBackend final : public IInferenceBackend {
public:
    explicit DmaBackend(DmaProbe& probe)
        : probe_(probe), spec_(Spec()) {}
    bool IsLoaded() const noexcept override {
        return true;
    }
    Status Load(const ModelConfig&) override {
        return Status::Ok();
    }
    void Reset() noexcept override {}
    BackendCapabilities Capabilities() const override {
        return {};
    }
    const std::vector<TensorDesc>& InputDescs() const noexcept override {
        return spec_.input_descs;
    }
    const std::vector<TensorDesc>& OutputDescs() const noexcept override {
        return spec_.output_descs;
    }
    Status Run(const std::vector<Tensor>& in, std::vector<Tensor>&) override {
        CHECK(in.front().DmaFd() == probe_.fd && in.front().DmaOwner());
        if (++probe_.runs == 1) {
            probe_.gate.Enter();
        }
        return Status::Ok();
    }

private:
    DmaProbe& probe_;
    MockBackendSpec spec_;
};

void TestWorkerDmaSlotConfigAndLifecycle() {
    Scheduler scheduler;
    for (int i = 0; i < 4; ++i) {
        SchedulerConfig cfg;
        cfg.input_memory_type = i == 0 ? MemoryType::CudaDevice : MemoryType::DmaBuf;
        auto spec = Spec();
        if (i == 1) {
            spec.input_descs.front().fmt = TensorFormat::NCHW;
            spec.input_descs.front().dims = { 1, 3, 4, 4 };
        }
        if (i == 2) {
            cfg.dma_heap_path = "/nonexistent/edgeflow-dma";
        }
        if (i == 3) {
            cfg.dma_pool = std::make_shared<BufferPool>();
        }
        cfg.workers.push_back(Worker(std::move(spec)));
        CHECK(!InferenceScheduler::Create(std::move(cfg), scheduler).ok() && !scheduler);
    }
    if (::access(DmaBufAllocator::kDefaultHeapPath, R_OK | W_OK) != 0) {
        std::cout << "[SKIP] no DMA heap\n";
        return;
    }
    BufferPoolConfig options;
    options.backend = BufferBackend::DmaBuf;
    options.max_slots = 2;
    options.max_bytes = 96;
    auto pool = std::make_shared<BufferPool>();
    CHECK(BufferPool::Create(options, *pool).ok());
    // 第三个 Worker 借不到槽位时，前两个必须随创建失败立即归还
    SchedulerConfig too_many;
    too_many.input_memory_type = MemoryType::DmaBuf;
    too_many.dma_pool = pool;
    for (int i = 0; i < 3; ++i) {
        too_many.workers.push_back(Worker());
    }
    CHECK(!InferenceScheduler::Create(std::move(too_many), scheduler).ok());
    CHECK(!scheduler && pool->Stats().in_use_slots == 0);
    for (bool external : { true, false }) {
        DmaProbe probes[2];
        SchedulerConfig cfg;
        cfg.input_memory_type = MemoryType::DmaBuf;
        if (external) {
            cfg.dma_pool = pool;
        }
        for (auto& probe : probes) {
            cfg.workers.push_back({ std::make_unique<DmaBackend>(probe), std::make_unique<DmaPrep>(probe) });
        }
        scheduler = Create(std::move(cfg));
        std::vector<std::future<InferenceOutput>> results;
        for (int i = 0; i < 40; ++i) {
            results.push_back(scheduler->SubmitFuture(Request()));
        }
        for (auto& probe : probes) {
            probe.gate.Wait();
        }
        CHECK(probes[0].fd != probes[1].fd);
        if (external) {
            CHECK(pool->Stats().in_use_slots == 2);
        }
        for (auto& probe : probes) {
            probe.gate.Release();
        }
        for (auto& result : results) {
            CHECK(result.get().status.ok());
        }
        scheduler->Shutdown();
        CHECK(probes[0].runs + probes[1].runs == 40 && pool->Stats().in_use_slots == 0);
    }
}

} // namespace

int main() {
    TestMockBackend();
    TestSubmissionAndMetrics();
    TestSynchronousRejection();
    TestCancellationAndDeadline();
    TestFaultIsolation();
    TestBackpressure();
    TestShutdown();
    TestRepeatedLifecycle();
    TestCircuitBreakerOnBackendErrors();
    TestCircuitBreakerWatchdogInFlight();
    TestWorkerDmaSlotConfigAndLifecycle();
    if (g_failures.load() != 0) {
        std::cerr << g_failures.load() << " scheduler checks failed\n";
        return 1;
    }
    std::cout << "All scheduler tests passed\n";
    return 0;
}
