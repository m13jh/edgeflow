#include "edgeflow/backend/mock_backend.h"
#include "edgeflow/core/buffer_pool.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/metrics/scheduler_benchmark.h"
#include "edgeflow/preprocess/cpu_preprocessor.h"
#include "edgeflow/scheduler/scheduler.h"
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace edgeflow;
using namespace std::chrono_literals;

int g_failures = 0;

#define CHECK(expr)                                               \
    do {                                                          \
        if (!(expr)) {                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ \
                      << "  CHECK(" #expr ") failed\n";           \
            ++g_failures;                                         \
        }                                                         \
    } while (0)

std::size_t CurrentThreadCount() {
    std::filesystem::directory_iterator it("/proc/self/task");
    return static_cast<std::size_t>(std::distance(it, std::filesystem::directory_iterator{}));
}

bool WaitForThreadCount(std::size_t expected, std::chrono::milliseconds timeout = 1500ms) {
    const auto deadline = SteadyClock::now() + timeout;
    while (CurrentThreadCount() > expected && SteadyClock::now() < deadline) {
        std::this_thread::sleep_for(5ms);
    }
    return CurrentThreadCount() == expected;
}

Status MakeMockScheduler(
    std::size_t workers,
    std::size_t queue_capacity,
    BackpressurePolicy policy,
    std::uint64_t delay_us,
    std::function<Status(std::size_t)> fault_injector,
    CircuitBreakerConfig cb_cfg,
    std::unique_ptr<InferenceScheduler>& out
) {
    SchedulerConfig cfg;
    cfg.queue_capacity = queue_capacity;
    cfg.policy = policy;
    cfg.metrics_window = 2048;
    cfg.circuit_breaker = std::move(cb_cfg);
    for (std::size_t i = 0; i < workers; ++i) {
        MockBackendSpec spec;
        spec.input_descs = { { "input", { 1, 32, 32, 3 }, DataType::UInt8, TensorFormat::NHWC } };
        spec.run_delay_us = delay_us;
        spec.fault_injector = fault_injector;
        auto backend = std::make_unique<MockBackend>(std::move(spec));
        ModelConfig mcfg;
        mcfg.model_path = "virtual/fault_mock.rknn";
        Status st = backend->Load(mcfg);
        if (!st.ok()) {
            return st;
        }
        cfg.workers.push_back({ std::move(backend), std::make_unique<CpuPreprocessor>() });
    }
    return InferenceScheduler::Create(std::move(cfg), out);
}

BenchmarkFrameFactory MakeHostFrameFactory(std::shared_ptr<BufferPool> pool, FrameDesc desc) {
    return [pool = std::move(pool), desc](std::size_t pattern, std::shared_ptr<void> tracking_owner, Frame& out) -> Status {
        BufferHandle slot;
        Status st = pool->Acquire(desc.RequiredByteSize(), slot);
        if (!st.ok()) {
            return st;
        }
        auto* data = slot.Data();
        const std::size_t bytes = slot.SizeBytes();
        static_cast<std::uint8_t*>(data)[0] = static_cast<std::uint8_t>(pattern & 0xff);
        auto combined = std::make_shared<std::pair<std::shared_ptr<void>, std::shared_ptr<void>>>(
            slot.IntoSharedOwner(),
            std::move(tracking_owner)
        );
        return Frame::FromExternalHost(desc, data, bytes, std::move(combined), out);
    };
}

/**
 * 故障注入 1：4 种背压策略在持续超载 Burst 下的内存有界性、帧回流、账目守恒与零 FD 泄漏
 */
void TestBurstAllBackpressurePoliciesBounded() {
    const FrameDesc desc{ 32, 32, PixelFormat::RGB888 };
    const auto base_threads = CurrentThreadCount();

    const std::vector<BackpressurePolicy> policies = {
        BackpressurePolicy::Block,
        BackpressurePolicy::Reject,
        BackpressurePolicy::DropOldest,
        BackpressurePolicy::DropNewest,
    };

    for (BackpressurePolicy policy : policies) {
        auto pool = std::make_shared<BufferPool>();
        BufferPoolConfig pcfg;
        pcfg.backend = BufferBackend::Host;
        pcfg.max_slots = 64;
        pcfg.max_bytes = desc.RequiredByteSize() * 64;
        CHECK(BufferPool::Create(pcfg, *pool).ok());

        std::unique_ptr<InferenceScheduler> scheduler;
        // 2 个 Worker，每个 4ms -> 上限 ~500 FPS；burst 冲到 2000 FPS 形成 4x 过载
        CHECK(MakeMockScheduler(2, 8, policy, 4000, nullptr, {}, scheduler).ok());

        SchedulerBenchmarkOptions opt;
        opt.workload = SchedulerWorkload::Burst;
        opt.streams = 4;
        opt.workers = 2;
        opt.queue_capacity = 8;
        opt.policy = policy;
        opt.warmup_requests = 4;
        opt.steady_fps = 120.0;
        opt.burst_fps = 2000.0;
        opt.steady_ms = 120;
        opt.burst_ms = 200;
        opt.recovery_ms = 150;
        opt.deadline_ms = (policy == BackpressurePolicy::Block) ? 80 : 0;
        opt.backend_name = "mock";
        opt.src_desc = desc;
        opt.preprocess_config.dst_width = 32;
        opt.preprocess_config.dst_height = 32;
        opt.preprocess_config.dst_layout = TensorFormat::NHWC;
        opt.preprocess_config.output_name = "input";

        SchedulerBenchmarkReport report;
        Status st = RunSchedulerBenchmark(*scheduler, opt, MakeHostFrameFactory(pool, desc), report);
        scheduler->Shutdown(ShutdownMode::Drain);
        scheduler.reset();

        CHECK(st.ok());
        CHECK(report.conservation_ok);
        CHECK(report.scheduler_metrics_match);
        CHECK(report.queue_peak_size <= 8);
        CHECK(report.live_frames_after == 0);
        CHECK(report.peak_live_frames <= 64);
        CHECK(pool->Stats().in_use_slots == 0);
        CHECK(report.process_delta.open_fds_delta == 0);
        CHECK(report.burst.has_value());
        CHECK(report.completed > 0);
        if (policy == BackpressurePolicy::Reject) {
            CHECK(report.rejected > 0 && report.queue_stats.rejected_count > 0);
        } else if (policy == BackpressurePolicy::DropOldest) {
            CHECK(report.dropped > 0 && report.queue_stats.dropped_oldest_count > 0);
        } else if (policy == BackpressurePolicy::DropNewest) {
            CHECK(report.rejected > 0 && report.queue_stats.dropped_newest_count > 0);
        } else if (policy == BackpressurePolicy::Block) {
            CHECK(report.goodput.has_value());
        }
    }
    CHECK(WaitForThreadCount(base_threads));
}

/**
 * 故障注入 2：高优请求隔离与 Deadline Goodput 统计验证
 */
void TestPriorityIsolationAndGoodput() {
    const FrameDesc desc{ 32, 32, PixelFormat::RGB888 };
    const auto base_threads = CurrentThreadCount();
    auto pool = std::make_shared<BufferPool>();
    BufferPoolConfig pcfg;
    pcfg.backend = BufferBackend::Host;
    pcfg.max_slots = 64;
    pcfg.max_bytes = desc.RequiredByteSize() * 64;
    CHECK(BufferPool::Create(pcfg, *pool).ok());

    std::unique_ptr<InferenceScheduler> scheduler;
    CHECK(MakeMockScheduler(2, 12, BackpressurePolicy::DropOldest, 3000, nullptr, {}, scheduler).ok());

    SchedulerBenchmarkOptions opt;
    opt.workload = SchedulerWorkload::Burst;
    opt.streams = 4;
    opt.workers = 2;
    opt.queue_capacity = 12;
    opt.policy = BackpressurePolicy::DropOldest;
    opt.warmup_requests = 4;
    opt.steady_fps = 160.0;
    opt.burst_fps = 1800.0;
    opt.steady_ms = 120;
    opt.burst_ms = 250;
    opt.recovery_ms = 150;
    opt.deadline_ms = 40;
    opt.high_priority_pct = 15;
    opt.backend_name = "mock";
    opt.src_desc = desc;
    opt.preprocess_config.dst_width = 32;
    opt.preprocess_config.dst_height = 32;
    opt.preprocess_config.dst_layout = TensorFormat::NHWC;
    opt.preprocess_config.output_name = "input";

    SchedulerBenchmarkReport report;
    Status st = RunSchedulerBenchmark(*scheduler, opt, MakeHostFrameFactory(pool, desc), report);
    scheduler->Shutdown(ShutdownMode::Drain);
    scheduler.reset();

    CHECK(st.ok());
    CHECK(report.conservation_ok);
    CHECK(report.scheduler_metrics_match);
    CHECK(report.goodput.has_value());
    CHECK(report.priority.has_value());
    CHECK(report.priority->high.submitted > 0);
    CHECK(report.priority->high.completed > 0);
    CHECK(report.priority->normal.submitted > 0);
    CHECK(pool->Stats().in_use_slots == 0);
    // 等待前序线程彻底从 /proc/self/task 回收, 避免污染后续用例的基线采样
    CHECK(WaitForThreadCount(base_threads));
}

/**
 * 故障注入 3：间歇性 NPU 推理失败隔离 + 连续失败触发熔断器与零泄漏恢复
 */
void TestBackendErrorIsolationAndCircuitTrip() {
    const FrameDesc desc{ 32, 32, PixelFormat::RGB888 };
    const auto base_threads = CurrentThreadCount();

    // 3.1 间歇性故障：每 5 次推理失败 1 次，不触发熔断，Worker 持续健康服务
    {
        auto pool = std::make_shared<BufferPool>();
        BufferPoolConfig pcfg;
        pcfg.backend = BufferBackend::Host;
        pcfg.max_slots = 64;
        pcfg.max_bytes = desc.RequiredByteSize() * 64;
        CHECK(BufferPool::Create(pcfg, *pool).ok());

        auto injector = [](std::size_t attempt) -> Status {
            if (attempt % 5 == 0) {
                return Status::RuntimeError("injected intermittent NPU error");
            }
            return Status::Ok();
        };

        std::unique_ptr<InferenceScheduler> scheduler;
        CHECK(MakeMockScheduler(2, 16, BackpressurePolicy::Block, 500, injector, {}, scheduler).ok());

        SchedulerBenchmarkOptions opt;
        opt.workload = SchedulerWorkload::Sustained;
        opt.streams = 2;
        opt.inflight_per_stream = 4;
        opt.workers = 2;
        opt.queue_capacity = 16;
        opt.policy = BackpressurePolicy::Block;
        opt.warmup_requests = 0;
        opt.timed_requests = 80;
        opt.backend_name = "mock";
        opt.src_desc = desc;
        opt.preprocess_config.dst_width = 32;
        opt.preprocess_config.dst_height = 32;
        opt.preprocess_config.dst_layout = TensorFormat::NHWC;
        opt.preprocess_config.output_name = "input";

        SchedulerBenchmarkReport report;
        CHECK(RunSchedulerBenchmark(*scheduler, opt, MakeHostFrameFactory(pool, desc), report).ok());
        scheduler->Shutdown(ShutdownMode::Drain);
        scheduler.reset();

        CHECK(report.conservation_ok);
        CHECK(report.scheduler_metrics_match);
        CHECK(!report.circuit_open);
        CHECK(report.failed >= 10);
        CHECK(report.completed >= 50);
        CHECK(pool->Stats().in_use_slots == 0);
        CHECK(report.process_delta.open_fds_delta == 0);
    }

    // 3.2 连续故障风暴触发熔断器：队列中剩余请求立即失败返回 Unavailable，后续提交秒拒
    {
        auto pool = std::make_shared<BufferPool>();
        BufferPoolConfig pcfg;
        pcfg.backend = BufferBackend::Host;
        pcfg.max_slots = 64;
        pcfg.max_bytes = desc.RequiredByteSize() * 64;
        CHECK(BufferPool::Create(pcfg, *pool).ok());

        std::atomic<int> trip_calls{ 0 };
        CircuitBreakerConfig cb;
        cb.consecutive_failure_threshold = 3;
        cb.abort_queued_on_trip = true;
        cb.on_trip = [&](const std::string&) {
            trip_calls.fetch_add(1, std::memory_order_relaxed);
        };

        auto always_fail = [](std::size_t) -> Status {
            return Status::RuntimeError("injected persistent NPU failure");
        };

        std::unique_ptr<InferenceScheduler> scheduler;
        CHECK(MakeMockScheduler(2, 16, BackpressurePolicy::Block, 2000, always_fail, cb, scheduler).ok());

        SchedulerBenchmarkOptions opt;
        opt.workload = SchedulerWorkload::Sustained;
        opt.streams = 2;
        opt.inflight_per_stream = 6;
        opt.workers = 2;
        opt.queue_capacity = 16;
        opt.policy = BackpressurePolicy::Block;
        opt.warmup_requests = 0;
        opt.timed_requests = 30;
        opt.backend_name = "mock";
        opt.src_desc = desc;
        opt.preprocess_config.dst_width = 32;
        opt.preprocess_config.dst_height = 32;
        opt.preprocess_config.dst_layout = TensorFormat::NHWC;
        opt.preprocess_config.output_name = "input";

        SchedulerBenchmarkReport report;
        CHECK(RunSchedulerBenchmark(*scheduler, opt, MakeHostFrameFactory(pool, desc), report).ok());
        CHECK(scheduler->IsCircuitOpen());
        CHECK(trip_calls.load() == 1);
        CHECK(report.circuit_open);
        CHECK(report.conservation_ok);
        CHECK(report.completed == 0);
        CHECK(report.failed + report.rejected == report.submitted);

        scheduler->Shutdown(ShutdownMode::CancelQueued);
        scheduler.reset();
        CHECK(pool->Stats().in_use_slots == 0);
    }

    CHECK(WaitForThreadCount(base_threads));
}

volatile std::sig_atomic_t g_child_term = 0;

void ChildTermHandler(int) noexcept {
    g_child_term = 1;
}

/**
 * 故障注入 4：真实子进程压测中途收到 SIGTERM，验证 Block 背压下优雅退出无死锁、无挂起线程、零 FD 泄漏
 */
void TestSigtermGracefulShutdown() {
    const pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid < 0) {
        return;
    }
    if (pid == 0) {
        g_child_term = 0;
        struct sigaction action {};
        action.sa_handler = ChildTermHandler;
        sigemptyset(&action.sa_mask);
        action.sa_flags = 0;
        (void)::sigaction(SIGTERM, &action, nullptr);

        const auto init_threads = CurrentThreadCount();
        const FrameDesc desc{ 32, 32, PixelFormat::RGB888 };
        auto pool = std::make_shared<BufferPool>();
        BufferPoolConfig pcfg;
        pcfg.backend = BufferBackend::Host;
        pcfg.max_slots = 64;
        pcfg.max_bytes = desc.RequiredByteSize() * 64;
        if (!BufferPool::Create(pcfg, *pool).ok()) {
            _exit(10);
        }
        std::unique_ptr<InferenceScheduler> scheduler;
        // 刻意慢速 Worker (25ms) + 小队列 (4) + Block 背压，保证 SIGTERM 到达时存在阻塞在 Push 的生产者与在途 Worker
        if (!MakeMockScheduler(2, 4, BackpressurePolicy::Block, 25000, nullptr, {}, scheduler).ok()) {
            _exit(11);
        }

        SchedulerBenchmarkOptions opt;
        opt.workload = SchedulerWorkload::Sustained;
        opt.streams = 4;
        opt.inflight_per_stream = 8;
        opt.workers = 2;
        opt.queue_capacity = 4;
        opt.policy = BackpressurePolicy::Block;
        opt.warmup_requests = 0;
        opt.timed_requests = 5000;
        opt.backend_name = "mock";
        opt.src_desc = desc;
        opt.preprocess_config.dst_width = 32;
        opt.preprocess_config.dst_height = 32;
        opt.preprocess_config.dst_layout = TensorFormat::NHWC;
        opt.preprocess_config.output_name = "input";

        SchedulerBenchmarkHooks hooks;
        hooks.poll_signal = []() noexcept {
            return g_child_term != 0;
        };

        SchedulerBenchmarkReport report;
        const Status st = RunSchedulerBenchmark(*scheduler, opt, MakeHostFrameFactory(pool, desc), report, hooks);
        scheduler->Shutdown(ShutdownMode::CancelQueued);
        scheduler.reset();

        const bool threads_clean = WaitForThreadCount(init_threads, 1500ms);
        const bool ok =
            st.ok() &&
            report.interrupted_by_signal &&
            report.conservation_ok &&
            report.in_flight_after == 0 &&
            report.queue_current_size_after == 0 &&
            report.live_frames_after == 0 &&
            pool->Stats().in_use_slots == 0 &&
            report.process_delta.open_fds_delta == 0 &&
            threads_clean;
        _exit(ok ? 0 : 12);
    }

    // 父进程等待 150ms 让子进程进入阻塞满载态，然后发真实 SIGTERM 并限时等待子进程优雅退出
    std::this_thread::sleep_for(150ms);
    CHECK(::kill(pid, SIGTERM) == 0);

    int status = 0;
    bool exited = false;
    const auto wait_deadline = SteadyClock::now() + 3000ms;
    while (SteadyClock::now() < wait_deadline) {
        const pid_t r = ::waitpid(pid, &status, WNOHANG);
        if (r == pid) {
            exited = true;
            break;
        }
        std::this_thread::sleep_for(10ms);
    }
    if (!exited) {
        (void)::kill(pid, SIGKILL);
        (void)::waitpid(pid, &status, 0);
    }
    CHECK(exited);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

} // namespace

int main() {
    TestBurstAllBackpressurePoliciesBounded();
    TestPriorityIsolationAndGoodput();
    TestBackendErrorIsolationAndCircuitTrip();
    TestSigtermGracefulShutdown();

    if (g_failures == 0) {
        std::cout << "[PASS] all edgeflow_scheduler_fault_tests passed\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " scheduler fault-injection check(s) failed\n";
    return 1;
}
