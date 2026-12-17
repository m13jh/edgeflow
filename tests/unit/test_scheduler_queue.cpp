#include "edgeflow/core/buffer_pool.h"
#include "edgeflow/core/status.h"
#include "edgeflow/preprocess/frame.h"
#include "edgeflow/preprocess/preprocessor.h"
#include "edgeflow/scheduler/bounded_queue.h"
#include "edgeflow/scheduler/request.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;

std::atomic<int> g_failures{ 0 };
std::mutex g_log_mutex;

// 线程安全轻量断言宏: Release 模式下也不会被 NDEBUG 屏蔽
#define CHECK(expr)                                               \
    do {                                                          \
        if (!(expr)) {                                            \
            std::lock_guard<std::mutex> log_lock(g_log_mutex);    \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ \
                      << "  CHECK(" #expr ") failed\n";           \
            g_failures.fetch_add(1, std::memory_order_relaxed);   \
        }                                                         \
    } while (0)

// 编译期校验核心契约类型的 move-only 与 noexcept 移动语义
static_assert(!std::is_copy_constructible_v<edgeflow::InferenceRequest>);
static_assert(!std::is_copy_assignable_v<edgeflow::InferenceRequest>);
static_assert(std::is_nothrow_move_constructible_v<edgeflow::InferenceRequest>);
static_assert(std::is_nothrow_move_assignable_v<edgeflow::InferenceRequest>);

static_assert(!std::is_copy_constructible_v<edgeflow::InferenceOutput>);
static_assert(!std::is_copy_assignable_v<edgeflow::InferenceOutput>);
static_assert(std::is_nothrow_move_constructible_v<edgeflow::InferenceOutput>);
static_assert(std::is_nothrow_move_assignable_v<edgeflow::InferenceOutput>);

static_assert(!std::is_copy_constructible_v<edgeflow::BoundedQueue>);
static_assert(!std::is_copy_assignable_v<edgeflow::BoundedQueue>);
static_assert(!std::is_move_constructible_v<edgeflow::BoundedQueue>);
static_assert(!std::is_move_assignable_v<edgeflow::BoundedQueue>);

// 线程安全的可控假时钟, 避免过期测试受系统调度或 TSan 减速抖动影响
class FakeClock {
public:
    explicit FakeClock(edgeflow::SteadyTimePoint start = edgeflow::SteadyTimePoint(std::chrono::seconds(1000)))
        : now_ticks_(start.time_since_epoch().count()) {}

    edgeflow::SteadyTimePoint Now() const noexcept {
        return edgeflow::SteadyTimePoint(
            edgeflow::SteadyClock::duration(now_ticks_.load(std::memory_order_acquire))
        );
    }

    void Advance(edgeflow::SteadyClock::duration delta) noexcept {
        now_ticks_.fetch_add(delta.count(), std::memory_order_acq_rel);
    }

    std::function<edgeflow::SteadyTimePoint()> Callback() const {
        return [this]() {
            return Now();
        };
    }

private:
    std::atomic<edgeflow::SteadyClock::rep> now_ticks_;
};

edgeflow::InferenceRequest MakeRequest(
    std::uint64_t id,
    edgeflow::RequestPriority priority = edgeflow::RequestPriority::Normal,
    std::optional<edgeflow::SteadyTimePoint> deadline = std::nullopt,
    edgeflow::CancelToken token = {}
) {
    edgeflow::InferenceRequest req;
    req.request_id = id;
    req.source_id = "cam-" + std::to_string(id % 4);
    req.trace_id = "trace-" + std::to_string(id);
    req.priority = priority;
    req.deadline = deadline;
    req.cancel_token = std::move(token);
    return req;
}

/**
 * 1. 测试 RequestState 状态机、StageTimings、CancelToken、InferenceRequest/Output 契约
 */
void TestRequestContractAndStateMachine() {
    using namespace edgeflow;

    // 1.1 RequestStateName 与 IsTerminalState
    CHECK(std::string(RequestStateName(RequestState::Created)) == "Created");
    CHECK(std::string(RequestStateName(RequestState::Queued)) == "Queued");
    CHECK(std::string(RequestStateName(RequestState::Running)) == "Running");
    CHECK(std::string(RequestStateName(RequestState::Completed)) == "Completed");
    CHECK(std::string(RequestStateName(RequestState::Failed)) == "Failed");
    CHECK(std::string(RequestStateName(RequestState::Cancelled)) == "Cancelled");
    CHECK(std::string(RequestStateName(RequestState::TimedOut)) == "TimedOut");
    CHECK(std::string(RequestStateName(RequestState::Dropped)) == "Dropped");
    CHECK(std::string(RequestStateName(static_cast<RequestState>(99))) == "Unknown");

    CHECK(!IsTerminalState(RequestState::Created));
    CHECK(!IsTerminalState(RequestState::Queued));
    CHECK(!IsTerminalState(RequestState::Running));
    CHECK(IsTerminalState(RequestState::Completed));
    CHECK(IsTerminalState(RequestState::Failed));
    CHECK(IsTerminalState(RequestState::Cancelled));
    CHECK(IsTerminalState(RequestState::TimedOut));
    CHECK(IsTerminalState(RequestState::Dropped));

    // 1.2 完整状态转换矩阵: 合法路径允许, 非法跳转与所有终态外迁一律拒绝
    const RequestState all_states[] = {
        RequestState::Created,
        RequestState::Queued,
        RequestState::Running,
        RequestState::Completed,
        RequestState::Failed,
        RequestState::Cancelled,
        RequestState::TimedOut,
        RequestState::Dropped,
    };

    CHECK(CanTransition(RequestState::Created, RequestState::Queued));
    CHECK(CanTransition(RequestState::Created, RequestState::Dropped));
    CHECK(CanTransition(RequestState::Created, RequestState::TimedOut));
    CHECK(CanTransition(RequestState::Created, RequestState::Cancelled));
    CHECK(CanTransition(RequestState::Created, RequestState::Failed));
    CHECK(!CanTransition(RequestState::Created, RequestState::Created));
    CHECK(!CanTransition(RequestState::Created, RequestState::Running));
    CHECK(!CanTransition(RequestState::Created, RequestState::Completed));

    CHECK(CanTransition(RequestState::Queued, RequestState::Running));
    CHECK(CanTransition(RequestState::Queued, RequestState::Dropped));
    CHECK(CanTransition(RequestState::Queued, RequestState::TimedOut));
    CHECK(CanTransition(RequestState::Queued, RequestState::Cancelled));
    CHECK(CanTransition(RequestState::Queued, RequestState::Failed));
    CHECK(!CanTransition(RequestState::Queued, RequestState::Created));
    CHECK(!CanTransition(RequestState::Queued, RequestState::Queued));
    CHECK(!CanTransition(RequestState::Queued, RequestState::Completed));

    CHECK(CanTransition(RequestState::Running, RequestState::Completed));
    CHECK(CanTransition(RequestState::Running, RequestState::Failed));
    CHECK(CanTransition(RequestState::Running, RequestState::Cancelled));
    CHECK(!CanTransition(RequestState::Running, RequestState::Created));
    CHECK(!CanTransition(RequestState::Running, RequestState::Queued));
    CHECK(!CanTransition(RequestState::Running, RequestState::Running));
    CHECK(!CanTransition(RequestState::Running, RequestState::TimedOut));
    CHECK(!CanTransition(RequestState::Running, RequestState::Dropped));

    for (RequestState from : all_states) {
        if (IsTerminalState(from)) {
            for (RequestState to : all_states) {
                CHECK(!CanTransition(from, to));
            }
        }
    }

    // 1.3 StageTimings 耗时计算 (未赋值与逆序均安全返回 0)
    {
        StageTimings t;
        CHECK(t.QueueWaitMs() == 0.0);
        CHECK(t.PreprocessMs() == 0.0);
        CHECK(t.InferMs() == 0.0);
        CHECK(t.TotalMs() == 0.0);

        const auto base = SteadyTimePoint(std::chrono::seconds(50));
        t.submit_time = base;
        t.enqueue_time = base + 1ms;
        t.dequeue_time = base + 6ms;
        t.preprocess_start_time = base + 6ms;
        t.preprocess_end_time = base + 9ms;
        t.infer_start_time = base + 9ms;
        t.infer_end_time = base + 29ms;
        t.finish_time = base + 31ms;

        constexpr double kEps = 1e-6;
        CHECK(std::abs(t.QueueWaitMs() - 5.0) < kEps);
        CHECK(std::abs(t.PreprocessMs() - 3.0) < kEps);
        CHECK(std::abs(t.InferMs() - 20.0) < kEps);
        CHECK(std::abs(t.TotalMs() - 31.0) < kEps);

        // 逆序时间戳不得产生负数
        t.dequeue_time = base;
        CHECK(t.QueueWaitMs() == 0.0);
    }

    // 1.4 CancelToken 默认空令牌、弱引用唤醒器、去重、失效隔离、异常隔离及多线程幂等取消
    {
        CancelToken empty;
        CHECK(!empty.Valid());
        CHECK(!empty.IsCancelled());
        CHECK(!empty.Cancel());
        int empty_cb_hits = 0;
        auto empty_wakeup = std::make_shared<CancelToken::Wakeup>([&]() {
            ++empty_cb_hits;
        });
        empty.RegisterWakeup(empty_wakeup);
        CHECK(empty_cb_hits == 0);

        CancelToken token = CancelToken::Create();
        CancelToken alias = token;
        CHECK(token.Valid() && alias.Valid());
        CHECK(!token.IsCancelled() && !alias.IsCancelled());

        int cb1_hits = 0;
        int cb2_hits = 0;
        int expired_hits = 0;
        auto cb1 = std::make_shared<CancelToken::Wakeup>([&]() {
            ++cb1_hits;
            throw std::runtime_error("callback failure must be swallowed");
        });
        auto cb2 = std::make_shared<CancelToken::Wakeup>([&]() {
            ++cb2_hits;
        });
        {
            auto temp = std::make_shared<CancelToken::Wakeup>([&]() {
                ++expired_hits;
            });
            token.RegisterWakeup(temp);
        }
        token.RegisterWakeup(cb1);
        // 同一唤醒器重复注册应去重，仅触发一次
        token.RegisterWakeup(cb1);
        alias.RegisterWakeup(cb2);

        CHECK(token.Cancel());
        CHECK(token.IsCancelled() && alias.IsCancelled());
        CHECK(cb1_hits == 1);
        CHECK(cb2_hits == 1);
        CHECK(expired_hits == 0);

        // 重复 Cancel 幂等且不重复触发回调
        CHECK(!alias.Cancel());
        CHECK(!token.Cancel());
        CHECK(cb1_hits == 1 && cb2_hits == 1);

        // 取消后注册的回调立刻同步触发
        int late_cb_hits = 0;
        auto late_cb = std::make_shared<CancelToken::Wakeup>([&]() {
            ++late_cb_hits;
        });
        token.RegisterWakeup(late_cb);
        CHECK(late_cb_hits == 1);

        // 8 线程并发 Cancel: 恰好只有 1 个线程拿到 true
        CancelToken race_token = CancelToken::Create();
        std::atomic<int> first_cancel_wins{ 0 };
        std::atomic<int> race_cb_hits{ 0 };
        auto race_cb = std::make_shared<CancelToken::Wakeup>([&]() {
            race_cb_hits.fetch_add(1, std::memory_order_relaxed);
        });
        race_token.RegisterWakeup(race_cb);

        std::vector<std::thread> threads;
        threads.reserve(8);
        for (int i = 0; i < 8; ++i) {
            threads.emplace_back([&, copy = race_token]() mutable {
                if (copy.Cancel()) {
                    first_cancel_wins.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK(first_cancel_wins.load() == 1);
        CHECK(race_cb_hits.load() == 1);
        CHECK(race_token.IsCancelled());
    }

    // 1.5 InferenceRequest::Validate 与 InferenceOutput 移动语义
    {
        InferenceRequest req;
        CHECK(req.Validate().code() == ErrorCode::InvalidArgument);

        req.priority = static_cast<RequestPriority>(99);
        CHECK(req.Validate().code() == ErrorCode::InvalidArgument);

        req.priority = RequestPriority::High;
        const FrameDesc fdesc{ 4, 4, PixelFormat::RGB888, 0, 0 };
        CHECK(Frame::AllocateHost(fdesc, req.frame).ok());
        // preprocess_config 仍为空 -> InvalidArgument
        CHECK(req.Validate().code() == ErrorCode::InvalidArgument);

        req.preprocess_config.dst_width = 8;
        req.preprocess_config.dst_height = 8;
        req.preprocess_config.dst_format = PixelFormat::RGB888;
        req.preprocess_config.dst_layout = TensorFormat::NHWC;
        req.preprocess_config.resize_mode = ResizeMode::Letterbox;
        CHECK(req.Validate().ok());

        InferenceOutput out;
        out.request_id = 42;
        out.source_id = "cam0";
        out.trace_id = "tr-42";
        out.status = Status::Ok();
        out.final_state = RequestState::Completed;
        LetterboxInfo lb{};
        CHECK(ComputeLetterboxInfo(4, 4, req.preprocess_config, lb).ok());
        out.letterbox_info = lb;

        Tensor t;
        CHECK(Tensor::Allocate(TensorDesc{ "y", { 1, 2 }, DataType::Float32, TensorFormat::NCHW }, t).ok());
        out.raw_tensors.push_back(std::move(t));

        InferenceOutput moved(std::move(out));
        CHECK(moved.request_id == 42);
        CHECK(moved.source_id == "cam0");
        CHECK(moved.final_state == RequestState::Completed);
        CHECK(moved.letterbox_info.has_value());
        CHECK(moved.raw_tensors.size() == 1 && moved.raw_tensors[0].Validate().ok());
    }
}

/**
 * 2. 测试配置校验、非法优先级拦截、基本 FIFO 与统计计数
 */
void TestConfigValidationAndBasicFifo() {
    using namespace edgeflow;

    std::unique_ptr<BoundedQueue> q;

    BoundedQueueConfig bad_cap;
    bad_cap.capacity = 0;
    CHECK(BoundedQueue::Create(bad_cap, q).code() == ErrorCode::InvalidArgument);
    CHECK(q == nullptr);

    BoundedQueueConfig bad_policy;
    bad_policy.capacity = 4;
    bad_policy.policy = static_cast<BackpressurePolicy>(99);
    CHECK(BoundedQueue::Create(bad_policy, q).code() == ErrorCode::InvalidArgument);
    CHECK(q == nullptr);

    BoundedQueueConfig cfg;
    cfg.capacity = 4;
    cfg.policy = BackpressurePolicy::Reject;
    CHECK(BoundedQueue::Create(cfg, q).ok());
    CHECK(q != nullptr);
    CHECK(q->Capacity() == 4);
    CHECK(q->Size() == 0);
    CHECK(!q->IsClosed());

    // 空队列 TryPop 返回 TimedOut
    InferenceRequest popped;
    CHECK(q->TryPop(popped).code() == ErrorCode::TimedOut);

    // 非法优先级被拦截, 不污染队列状态
    InferenceRequest bad_prio = MakeRequest(100, static_cast<RequestPriority>(kPriorityCount));
    CHECK(q->Push(std::move(bad_prio)).code() == ErrorCode::InvalidArgument);
    CHECK(q->Size() == 0);
    CHECK(q->Stats().pushed_count == 0);

    // 正常入队 3 条并 FIFO 出队
    CHECK(q->Push(MakeRequest(1)).ok());
    CHECK(q->Push(MakeRequest(2)).ok());
    CHECK(q->Push(MakeRequest(3)).ok());

    const auto mid_stats = q->Stats();
    CHECK(mid_stats.current_size == 3);
    CHECK(mid_stats.peak_size == 3);
    CHECK(mid_stats.pushed_count == 3);
    CHECK(mid_stats.popped_count == 0);

    for (std::uint64_t expected : { 1ULL, 2ULL, 3ULL }) {
        InferenceRequest item;
        CHECK(q->TryPop(item).ok());
        CHECK(item.request_id == expected);
        CHECK(item.timings.enqueue_time.has_value());
        CHECK(item.timings.dequeue_time.has_value());
        CHECK(*item.timings.dequeue_time >= *item.timings.enqueue_time);
    }

    const auto end_stats = q->Stats();
    CHECK(end_stats.current_size == 0);
    CHECK(end_stats.peak_size == 3);
    CHECK(end_stats.pushed_count == 3);
    CHECK(end_stats.popped_count == 3);
}

/**
 * 3. 测试严格跨优先级调度与同优先级 FIFO
 */
void TestPriorityAndSamePriorityFifo() {
    using namespace edgeflow;

    BoundedQueueConfig cfg;
    cfg.capacity = 16;
    cfg.policy = BackpressurePolicy::Reject;

    std::unique_ptr<BoundedQueue> q;
    CHECK(BoundedQueue::Create(cfg, q).ok());

    // 交错插入 4 档优先级, 每档 3 条
    CHECK(q->Push(MakeRequest(10, RequestPriority::Low)).ok());
    CHECK(q->Push(MakeRequest(20, RequestPriority::Normal)).ok());
    CHECK(q->Push(MakeRequest(30, RequestPriority::High)).ok());
    CHECK(q->Push(MakeRequest(40, RequestPriority::Critical)).ok());
    CHECK(q->Push(MakeRequest(11, RequestPriority::Low)).ok());
    CHECK(q->Push(MakeRequest(41, RequestPriority::Critical)).ok());
    CHECK(q->Push(MakeRequest(31, RequestPriority::High)).ok());
    CHECK(q->Push(MakeRequest(21, RequestPriority::Normal)).ok());
    CHECK(q->Push(MakeRequest(12, RequestPriority::Low)).ok());
    CHECK(q->Push(MakeRequest(22, RequestPriority::Normal)).ok());
    CHECK(q->Push(MakeRequest(32, RequestPriority::High)).ok());
    CHECK(q->Push(MakeRequest(42, RequestPriority::Critical)).ok());

    const std::vector<std::uint64_t> expected_order = {
        40, 41, 42, // Critical FIFO
        30,
        31,
        32, // High FIFO
        20,
        21,
        22, // Normal FIFO
        10,
        11,
        12, // Low FIFO
    };

    std::vector<std::uint64_t> actual_order;
    actual_order.reserve(expected_order.size());
    for (std::size_t i = 0; i < expected_order.size(); ++i) {
        InferenceRequest item;
        CHECK(q->TryPop(item).ok());
        actual_order.push_back(item.request_id);
    }
    CHECK(actual_order == expected_order);
    CHECK(q->Size() == 0);
}

/**
 * 4. 测试 4 种背压策略: Reject / DropOldest / DropNewest / Block
 */
void TestFourBackpressurePolicies() {
    using namespace edgeflow;

    // 4.1 Reject: 满时立即返回 ResourceExhausted, 调用方保有请求完整所有权
    {
        std::vector<std::pair<std::uint64_t, DropReason>> drops;
        BoundedQueueConfig cfg;
        cfg.capacity = 2;
        cfg.policy = BackpressurePolicy::Reject;
        cfg.on_drop = [&](InferenceRequest&& req, DropReason reason) {
            drops.emplace_back(req.request_id, reason);
        };

        std::unique_ptr<BoundedQueue> q;
        CHECK(BoundedQueue::Create(cfg, q).ok());
        CHECK(q->Push(MakeRequest(1)).ok());
        CHECK(q->Push(MakeRequest(2)).ok());

        InferenceRequest extra = MakeRequest(3);
        extra.source_id = "keep-me";
        CHECK(q->Push(std::move(extra)).code() == ErrorCode::ResourceExhausted);
        // 强失败保证: extra 未被搬空
        CHECK(extra.request_id == 3);
        CHECK(extra.source_id == "keep-me");
        CHECK(drops.empty());
        CHECK(q->Stats().rejected_count == 1);

        InferenceRequest out;
        CHECK(q->TryPop(out).ok() && out.request_id == 1);
        CHECK(q->TryPop(out).ok() && out.request_id == 2);
    }

    // 4.2 DropOldest: 跨优先级按入队序号驱逐最老请求并锁外回调
    {
        std::vector<std::pair<std::uint64_t, DropReason>> drops;
        std::unique_ptr<BoundedQueue> q;

        BoundedQueueConfig cfg;
        cfg.capacity = 3;
        cfg.policy = BackpressurePolicy::DropOldest;
        cfg.on_drop = [&](InferenceRequest&& req, DropReason reason) {
            // 验证锁外调用: 回调内安全读 Stats 不会自死锁
            (void)q->Stats();
            drops.emplace_back(req.request_id, reason);
        };

        CHECK(BoundedQueue::Create(cfg, q).ok());
        // 按时间先后塞入不同优先级: seq 1(High, id=101), seq 2(Low, id=102), seq 3(Critical, id=103)
        CHECK(q->Push(MakeRequest(101, RequestPriority::High)).ok());
        CHECK(q->Push(MakeRequest(102, RequestPriority::Low)).ok());
        CHECK(q->Push(MakeRequest(103, RequestPriority::Critical)).ok());

        // 再入 104(Normal) -> 应驱逐全局最早的 101; 再入 105(Low) -> 应驱逐 102
        CHECK(q->Push(MakeRequest(104, RequestPriority::Normal)).ok());
        CHECK(q->Push(MakeRequest(105, RequestPriority::Low)).ok());

        CHECK(q->Size() == 3);
        CHECK(q->Stats().dropped_oldest_count == 2);
        CHECK(drops.size() == 2);
        if (drops.size() == 2) {
            CHECK(drops[0].first == 101 && drops[0].second == DropReason::Evicted);
            CHECK(drops[1].first == 102 && drops[1].second == DropReason::Evicted);
        }

        // 剩余元素按优先级出队: Critical(103) -> Normal(104) -> Low(105)
        InferenceRequest out;
        CHECK(q->TryPop(out).ok() && out.request_id == 103);
        CHECK(q->TryPop(out).ok() && out.request_id == 104);
        CHECK(q->TryPop(out).ok() && out.request_id == 105);
    }

    // 4.3 DropNewest: 满时接管并丢弃新请求, 触发 on_drop(DroppedNewest)
    {
        std::vector<std::pair<std::uint64_t, DropReason>> drops;
        BoundedQueueConfig cfg;
        cfg.capacity = 2;
        cfg.policy = BackpressurePolicy::DropNewest;
        cfg.on_drop = [&](InferenceRequest&& req, DropReason reason) {
            drops.emplace_back(req.request_id, reason);
        };

        std::unique_ptr<BoundedQueue> q;
        CHECK(BoundedQueue::Create(cfg, q).ok());
        CHECK(q->Push(MakeRequest(1)).ok());
        CHECK(q->Push(MakeRequest(2)).ok());

        CHECK(q->Push(MakeRequest(3)).code() == ErrorCode::ResourceExhausted);
        CHECK(q->Size() == 2);
        CHECK(q->Stats().dropped_newest_count == 1);
        CHECK(drops.size() == 1);
        if (drops.size() == 1) {
            CHECK(drops[0].first == 3 && drops[0].second == DropReason::DroppedNewest);
        }

        InferenceRequest out;
        CHECK(q->TryPop(out).ok() && out.request_id == 1);
        CHECK(q->TryPop(out).ok() && out.request_id == 2);
    }

    // 4.4 Block: 阻塞待空位、wait_deadline 超时、request.deadline 超时、Cancel 唤醒、队内过期腾槽、Close 唤醒
    {
        BoundedQueueConfig cfg;
        cfg.capacity = 1;
        cfg.policy = BackpressurePolicy::Block;

        std::unique_ptr<BoundedQueue> q;
        CHECK(BoundedQueue::Create(cfg, q).ok());
        CHECK(q->Push(MakeRequest(1)).ok());

        // 4.4.1 wait_deadline 超时 (真实时钟)
        const auto wait_st = q->Push(MakeRequest(2), SteadyClock::now() + 40ms);
        CHECK(wait_st.code() == ErrorCode::TimedOut);
        CHECK(q->Size() == 1);

        // 4.4.2 request.deadline 到期退出
        const auto req_dl_st = q->Push(MakeRequest(3, RequestPriority::Normal, SteadyClock::now() + 40ms));
        CHECK(req_dl_st.code() == ErrorCode::TimedOut);
        CHECK(q->Stats().expired_count == 1);

        // 4.4.3 消费者 Pop 腾槽后阻塞生产者成功入队
        std::atomic<bool> producer_entered{ false };
        Status producer_status;
        std::thread prod([&]() {
            producer_entered.store(true, std::memory_order_release);
            producer_status = q->Push(MakeRequest(4), SteadyClock::now() + 2s);
        });
        while (!producer_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(30ms);
        InferenceRequest out;
        CHECK(q->TryPop(out).ok() && out.request_id == 1);
        prod.join();
        CHECK(producer_status.ok());
        CHECK(q->TryPop(out).ok() && out.request_id == 4);

        // 4.4.4 Block 阻塞期间外部触发 CancelToken::Cancel() 及时返回 Cancelled
        CHECK(q->Push(MakeRequest(10)).ok());
        CancelToken tok = CancelToken::Create();
        Status cancel_status;
        std::thread prod_cancel([&]() {
            cancel_status = q->Push(MakeRequest(11, RequestPriority::Normal, std::nullopt, tok));
        });
        std::this_thread::sleep_for(30ms);
        CHECK(tok.Cancel());
        prod_cancel.join();
        CHECK(cancel_status.code() == ErrorCode::Cancelled);
        CHECK(q->TryPop(out).ok() && out.request_id == 10);

        // 4.4.5 队内旧项在无消费者时到期, Block 生产者能自动醒来清理僵尸并成功入队
        CHECK(q->Push(MakeRequest(20, RequestPriority::Normal, SteadyClock::now() + 40ms)).ok());
        CHECK(q->Push(MakeRequest(21), SteadyClock::now() + 1s).ok());
        CHECK(q->TryPop(out).ok() && out.request_id == 21);

        // 4.4.6 队内旧项被外部 Cancel, Block 生产者能自动醒来清理并成功入队
        CancelToken queued_tok = CancelToken::Create();
        CHECK(q->Push(MakeRequest(30, RequestPriority::Normal, std::nullopt, queued_tok)).ok());
        Status wake_status;
        std::thread prod_wake([&]() {
            wake_status = q->Push(MakeRequest(31), SteadyClock::now() + 2s);
        });
        std::this_thread::sleep_for(30ms);
        CHECK(queued_tok.Cancel());
        prod_wake.join();
        CHECK(wake_status.ok());
        CHECK(q->TryPop(out).ok() && out.request_id == 31);

        // 4.4.7 队列满阻塞期间调用 Close(), 立即唤醒返回 Unavailable
        CHECK(q->Push(MakeRequest(40)).ok());
        Status close_status;
        std::thread prod_close([&]() {
            close_status = q->Push(MakeRequest(41));
        });
        std::this_thread::sleep_for(30ms);
        q->Close();
        prod_close.join();
        CHECK(close_status.code() == ErrorCode::Unavailable);
        // 优雅关闭仍允许消费者排空已有元素
        CHECK(q->TryPop(out).ok() && out.request_id == 40);
        CHECK(q->TryPop(out).code() == ErrorCode::Unavailable);
    }
}

/**
 * 5. 测试过期丢弃、取消淘汰、僵尸占满自动腾槽、PurgeInactive 与 Abort (假时钟确定性验证)
 */
void TestExpirationCancellationPurgeAndAbort() {
    using namespace edgeflow;

    FakeClock clock;
    std::mutex drop_mu;
    std::vector<std::pair<std::uint64_t, DropReason>> drops;

    auto take_drops = [&]() {
        std::lock_guard<std::mutex> lock(drop_mu);
        std::vector<std::pair<std::uint64_t, DropReason>> res;
        res.swap(drops);
        return res;
    };

    // 5.1 入队前即过期/取消: 直接拦截, 绝不触发 DropOldest 挤掉有效请求
    {
        BoundedQueueConfig cfg;
        cfg.capacity = 2;
        cfg.policy = BackpressurePolicy::DropOldest;
        cfg.clock = clock.Callback();
        cfg.on_drop = [&](InferenceRequest&& req, DropReason reason) {
            std::lock_guard<std::mutex> lock(drop_mu);
            drops.emplace_back(req.request_id, reason);
        };

        std::unique_ptr<BoundedQueue> q;
        CHECK(BoundedQueue::Create(cfg, q).ok());

        const auto t0 = clock.Now();
        CHECK(q->Push(MakeRequest(1, RequestPriority::Normal, t0 + 100ms)).ok());
        CHECK(q->Push(MakeRequest(2, RequestPriority::Normal, t0 + 100ms)).ok());

        // 已过期请求直接返回 TimedOut, 不挤掉 1 或 2
        CHECK(q->Push(MakeRequest(3, RequestPriority::Critical, t0)).code() == ErrorCode::TimedOut);
        // 已取消请求直接返回 Cancelled, 不挤掉 1 或 2
        CancelToken dead_tok = CancelToken::Create();
        CHECK(dead_tok.Cancel());
        CHECK(q->Push(MakeRequest(4, RequestPriority::Critical, std::nullopt, dead_tok)).code() == ErrorCode::Cancelled);

        CHECK(q->Size() == 2);
        CHECK(q->Stats().dropped_oldest_count == 0);
        CHECK(q->Stats().expired_count == 1);
        CHECK(q->Stats().cancelled_count == 1);
        CHECK(take_drops().empty());
    }

    // 5.2 排队期过期与取消: Pop 自动跳过失效项, 仅产出有效请求
    {
        BoundedQueueConfig cfg;
        cfg.capacity = 6;
        cfg.policy = BackpressurePolicy::Reject;
        cfg.clock = clock.Callback();
        cfg.on_drop = [&](InferenceRequest&& req, DropReason reason) {
            std::lock_guard<std::mutex> lock(drop_mu);
            drops.emplace_back(req.request_id, reason);
        };

        std::unique_ptr<BoundedQueue> q;
        CHECK(BoundedQueue::Create(cfg, q).ok());

        const auto t0 = clock.Now();
        CancelToken tok2 = CancelToken::Create();
        CHECK(q->Push(MakeRequest(1, RequestPriority::High, t0 + 50ms)).ok());        // 将过期
        CHECK(q->Push(MakeRequest(2, RequestPriority::High, t0 + 500ms, tok2)).ok()); // 将取消
        CHECK(q->Push(MakeRequest(3, RequestPriority::Normal, t0 + 500ms)).ok());     // 有效
        CHECK(q->Push(MakeRequest(4, RequestPriority::Normal, t0 + 50ms)).ok());      // 将过期
        CHECK(q->Push(MakeRequest(5, RequestPriority::Low, t0 + 500ms)).ok());        // 有效

        clock.Advance(60ms);
        CHECK(tok2.Cancel());

        InferenceRequest out;
        CHECK(q->TryPop(out).ok() && out.request_id == 3);
        CHECK(q->TryPop(out).ok() && out.request_id == 5);
        CHECK(q->TryPop(out).code() == ErrorCode::TimedOut);

        const auto d = take_drops();
        CHECK(d.size() == 3);
        if (d.size() == 3) {
            CHECK(d[0].first == 1 && d[0].second == DropReason::Expired);
            CHECK(d[1].first == 2 && d[1].second == DropReason::Cancelled);
            CHECK(d[2].first == 4 && d[2].second == DropReason::Expired);
        }
        const auto s = q->Stats();
        CHECK(s.expired_count == 2);
        CHECK(s.cancelled_count == 1);
        CHECK(s.popped_count == 2);
    }

    // 5.3 队列被僵尸项占满: Reject 策略 Push 自动清理腾槽并成功入队
    {
        BoundedQueueConfig cfg;
        cfg.capacity = 2;
        cfg.policy = BackpressurePolicy::Reject;
        cfg.clock = clock.Callback();
        cfg.on_drop = [&](InferenceRequest&& req, DropReason reason) {
            std::lock_guard<std::mutex> lock(drop_mu);
            drops.emplace_back(req.request_id, reason);
        };

        std::unique_ptr<BoundedQueue> q;
        CHECK(BoundedQueue::Create(cfg, q).ok());

        const auto t0 = clock.Now();
        CancelToken tok = CancelToken::Create();
        CHECK(q->Push(MakeRequest(10, RequestPriority::Normal, t0 + 20ms)).ok());
        CHECK(q->Push(MakeRequest(11, RequestPriority::Normal, std::nullopt, tok)).ok());

        clock.Advance(30ms);
        CHECK(tok.Cancel());

        // 此时队列逻辑上已满, 但全是失效僵尸 -> Push 必须成功而非 ResourceExhausted
        CHECK(q->Push(MakeRequest(12)).ok());
        CHECK(q->Size() == 1);
        CHECK(q->Stats().rejected_count == 0);
        CHECK(take_drops().size() == 2);

        // 显式 PurgeInactive + Abort
        const auto t1 = clock.Now();
        CHECK(q->Push(MakeRequest(13, RequestPriority::Low, t1 + 10ms)).ok());
        clock.Advance(15ms);
        CHECK(q->PurgeInactive() == 1);
        const auto purged = take_drops();
        CHECK(purged.size() == 1 && purged[0].first == 13 && purged[0].second == DropReason::Expired);

        q->Abort();
        CHECK(q->IsClosed());
        CHECK(q->Size() == 0);
        CHECK(q->Stats().aborted_count == 1);
        const auto aborted = take_drops();
        CHECK(aborted.size() == 1 && aborted[0].first == 12 && aborted[0].second == DropReason::QueueClosed);

        InferenceRequest out;
        CHECK(q->TryPop(out).code() == ErrorCode::Unavailable);
        CHECK(q->Push(MakeRequest(14)).code() == ErrorCode::Unavailable);
    }
}

/**
 * 6. 测试多生产者多消费者高竞争压测 + 精确守恒不变量 + BufferPool 锁外释放联调
 */
void TestMpmcHighContentionAndConservation() {
    using namespace edgeflow;

    // 6.1 Block 模式 4P x 4C: 每条唯一 request_id 恰好被消费 1 次
    {
        constexpr std::size_t kCapacity = 8;
        constexpr int kProducers = 4;
        constexpr int kConsumers = 4;
        constexpr int kPerProducer = 1000;
        constexpr std::size_t kTotal = static_cast<std::size_t>(kProducers * kPerProducer);

        BoundedQueueConfig cfg;
        cfg.capacity = kCapacity;
        cfg.policy = BackpressurePolicy::Block;

        std::unique_ptr<BoundedQueue> q;
        CHECK(BoundedQueue::Create(cfg, q).ok());

        std::vector<std::atomic<int>> seen(kTotal);
        for (auto& s : seen) {
            s.store(0, std::memory_order_relaxed);
        }
        std::atomic<int> thread_errors{ 0 };
        std::atomic<std::size_t> popped_total{ 0 };

        std::vector<std::thread> consumers;
        consumers.reserve(kConsumers);
        for (int c = 0; c < kConsumers; ++c) {
            consumers.emplace_back([&]() {
                InferenceRequest item;
                while (true) {
                    const Status st = q->Pop(item);
                    if (st.code() == ErrorCode::Unavailable) {
                        break;
                    }
                    if (!st.ok() || item.request_id >= kTotal) {
                        thread_errors.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    seen[item.request_id].fetch_add(1, std::memory_order_relaxed);
                    popped_total.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }

        std::vector<std::thread> producers;
        producers.reserve(kProducers);
        for (int p = 0; p < kProducers; ++p) {
            producers.emplace_back([&, p]() {
                for (int i = 0; i < kPerProducer; ++i) {
                    const std::uint64_t id = static_cast<std::uint64_t>(p * kPerProducer + i);
                    const auto prio = static_cast<RequestPriority>((p + i) % kPriorityCount);
                    if (!q->Push(MakeRequest(id, prio)).ok()) {
                        thread_errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }

        for (auto& th : producers) {
            th.join();
        }
        q->Close();
        for (auto& th : consumers) {
            th.join();
        }

        CHECK(thread_errors.load() == 0);
        CHECK(popped_total.load() == kTotal);
        for (std::size_t id = 0; id < kTotal; ++id) {
            if (seen[id].load(std::memory_order_relaxed) != 1) {
                CHECK(seen[id].load(std::memory_order_relaxed) == 1);
                break;
            }
        }
        const auto s = q->Stats();
        CHECK(s.current_size == 0);
        CHECK(s.peak_size <= kCapacity);
        CHECK(s.pushed_count == kTotal);
        CHECK(s.popped_count == kTotal);
    }

    // 6.2 DropOldest / Reject / DropNewest 高竞争守恒: 每条 ID 精确归属唯一终态一次
    for (BackpressurePolicy policy : {
             BackpressurePolicy::DropOldest,
             BackpressurePolicy::Reject,
             BackpressurePolicy::DropNewest,
         }) {
        constexpr std::size_t kCapacity = 8;
        constexpr int kProducers = 4;
        constexpr int kConsumers = 4;
        constexpr int kPerProducer = 800;
        constexpr std::size_t kTotal = static_cast<std::size_t>(kProducers * kPerProducer);

        std::vector<std::atomic<int>> accounted(kTotal);
        for (auto& a : accounted) {
            a.store(0, std::memory_order_relaxed);
        }
        std::atomic<int> thread_errors{ 0 };
        std::atomic<std::uint64_t> drop_cb_count{ 0 };
        std::atomic<std::uint64_t> push_rejected_or_failed{ 0 };
        std::atomic<std::uint64_t> consumed_count{ 0 };

        std::unique_ptr<BoundedQueue> q;
        BoundedQueueConfig cfg;
        cfg.capacity = kCapacity;
        cfg.policy = policy;
        cfg.on_drop = [&](InferenceRequest&& req, DropReason) {
            // 验证锁外回调安全可重入读 Stats
            const auto snap = q->Stats();
            if (snap.peak_size > kCapacity) {
                thread_errors.fetch_add(1, std::memory_order_relaxed);
            }
            if (req.request_id < kTotal) {
                accounted[req.request_id].fetch_add(1, std::memory_order_relaxed);
            } else {
                thread_errors.fetch_add(1, std::memory_order_relaxed);
            }
            drop_cb_count.fetch_add(1, std::memory_order_relaxed);
        };
        CHECK(BoundedQueue::Create(cfg, q).ok());

        std::vector<std::thread> consumers;
        consumers.reserve(kConsumers);
        for (int c = 0; c < kConsumers; ++c) {
            consumers.emplace_back([&]() {
                InferenceRequest item;
                while (true) {
                    const Status st = q->Pop(item);
                    if (st.code() == ErrorCode::Unavailable) {
                        break;
                    }
                    if (!st.ok() || item.request_id >= kTotal) {
                        thread_errors.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    accounted[item.request_id].fetch_add(1, std::memory_order_relaxed);
                    consumed_count.fetch_add(1, std::memory_order_relaxed);
                    if ((item.request_id & 7ULL) == 0ULL) {
                        std::this_thread::yield();
                    }
                }
            });
        }

        std::vector<std::thread> producers;
        producers.reserve(kProducers);
        for (int p = 0; p < kProducers; ++p) {
            producers.emplace_back([&, p]() {
                for (int i = 0; i < kPerProducer; ++i) {
                    const std::uint64_t id = static_cast<std::uint64_t>(p * kPerProducer + i);
                    const auto prio = static_cast<RequestPriority>((p + i) % kPriorityCount);
                    std::optional<SteadyTimePoint> dl;
                    if (i % 17 == 0) {
                        dl = SteadyClock::now() + 2ms; // 制造排队中过期竞争
                    }
                    const Status st = q->Push(MakeRequest(id, prio, dl));
                    if (st.ok()) {
                        continue;
                    }
                    if (policy == BackpressurePolicy::DropNewest && st.code() == ErrorCode::ResourceExhausted) {
                        // DropNewest 已在 on_drop 中记账, 不重复计入 accounted
                        continue;
                    }
                    if (st.code() == ErrorCode::ResourceExhausted || st.code() == ErrorCode::TimedOut) {
                        accounted[id].fetch_add(1, std::memory_order_relaxed);
                        push_rejected_or_failed.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        thread_errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }

        for (auto& th : producers) {
            th.join();
        }
        q->Close();
        for (auto& th : consumers) {
            th.join();
        }

        CHECK(thread_errors.load() == 0);
        CHECK(consumed_count.load() + drop_cb_count.load() + push_rejected_or_failed.load() == kTotal);
        for (std::size_t id = 0; id < kTotal; ++id) {
            if (accounted[id].load(std::memory_order_relaxed) != 1) {
                CHECK(accounted[id].load(std::memory_order_relaxed) == 1);
                break;
            }
        }
        const auto s = q->Stats();
        CHECK(s.current_size == 0);
        CHECK(s.peak_size <= kCapacity);
        CHECK(s.popped_count == consumed_count.load());
        CHECK(s.pushed_count + s.rejected_count + s.dropped_newest_count <= kTotal);
    }

    // 6.3 BufferPool + Frame 联调高竞争: 验证锁外释放无锁顺序反转且零槽位泄漏
    {
        BufferPoolConfig pool_cfg;
        pool_cfg.backend = BufferBackend::Host;
        pool_cfg.max_slots = 16;
        pool_cfg.max_bytes = 64 * 1024;
        BufferPool pool;
        CHECK(BufferPool::Create(pool_cfg, pool).ok());

        BoundedQueueConfig q_cfg;
        q_cfg.capacity = 4;
        q_cfg.policy = BackpressurePolicy::DropOldest;
        std::unique_ptr<BoundedQueue> q;
        CHECK(BoundedQueue::Create(q_cfg, q).ok());

        const FrameDesc fdesc{ 16, 16, PixelFormat::RGB888, 0, 0 };
        const std::size_t frame_bytes = fdesc.RequiredByteSize();
        std::atomic<int> thread_errors{ 0 };

        std::vector<std::thread> consumers;
        for (int c = 0; c < 2; ++c) {
            consumers.emplace_back([&]() {
                InferenceRequest item;
                while (q->Pop(item).ok()) {
                    const std::uint8_t expected_tag = static_cast<std::uint8_t>(item.request_id & 0xFF);
                    const std::uint8_t* ptr = item.frame.Data();
                    if (!ptr || item.frame.SizeBytes() != frame_bytes ||
                        ptr[0] != expected_tag || ptr[frame_bytes - 1] != expected_tag) {
                        thread_errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }

        std::vector<std::thread> producers;
        for (int p = 0; p < 2; ++p) {
            producers.emplace_back([&, p]() {
                for (int i = 0; i < 200; ++i) {
                    BufferHandle handle;
                    if (!pool.Acquire(frame_bytes, handle).ok()) {
                        std::this_thread::yield();
                        continue;
                    }
                    const std::uint64_t id = static_cast<std::uint64_t>(p * 200 + i);
                    const std::uint8_t tag = static_cast<std::uint8_t>(id & 0xFF);
                    void* ptr = handle.Data();
                    std::memset(ptr, tag, frame_bytes);

                    Frame frame;
                    if (!Frame::FromExternalHost(fdesc, ptr, frame_bytes, handle.IntoSharedOwner(), frame).ok()) {
                        thread_errors.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    InferenceRequest req = MakeRequest(id);
                    req.frame = std::move(frame);
                    (void)q->Push(std::move(req));
                }
            });
        }

        for (auto& th : producers) {
            th.join();
        }
        q->Close();
        for (auto& th : consumers) {
            th.join();
        }

        CHECK(thread_errors.load() == 0);
        CHECK(q->Size() == 0);
        CHECK(pool.Stats().in_use_slots == 0);
    }
}

/**
 * 7. 测试关闭/中止唤醒零死锁 (50 轮竞态重复放大)
 */
void TestCloseAndAbortWakeupZeroDeadlock() {
    using namespace edgeflow;

    // 7.1 场景 A: 多消费者空队列阻塞 + Close 全部唤醒
    for (int round = 0; round < 20; ++round) {
        BoundedQueueConfig cfg;
        cfg.capacity = 4;
        cfg.policy = BackpressurePolicy::Block;
        std::unique_ptr<BoundedQueue> q;
        CHECK(BoundedQueue::Create(cfg, q).ok());

        std::atomic<int> exited{ 0 };
        std::atomic<int> bad_code{ 0 };
        std::vector<std::thread> consumers;
        for (int c = 0; c < 6; ++c) {
            consumers.emplace_back([&]() {
                InferenceRequest item;
                const Status st = q->Pop(item);
                if (st.code() != ErrorCode::Unavailable) {
                    bad_code.fetch_add(1, std::memory_order_relaxed);
                }
                exited.fetch_add(1, std::memory_order_relaxed);
            });
        }

        std::this_thread::sleep_for(2ms);
        q->Close();
        q->Close(); // 重复 Close 幂等

        for (auto& th : consumers) {
            th.join();
        }
        CHECK(exited.load() == 6);
        CHECK(bad_code.load() == 0);
    }

    // 7.2 场景 B: 多生产者满队列阻塞 + Close 全部唤醒, 存量随后被安全排空
    for (int round = 0; round < 20; ++round) {
        BoundedQueueConfig cfg;
        cfg.capacity = 2;
        cfg.policy = BackpressurePolicy::Block;
        std::unique_ptr<BoundedQueue> q;
        CHECK(BoundedQueue::Create(cfg, q).ok());

        CHECK(q->Push(MakeRequest(1)).ok());
        CHECK(q->Push(MakeRequest(2)).ok());

        std::atomic<int> unavail{ 0 };
        std::vector<std::thread> producers;
        for (int p = 0; p < 6; ++p) {
            producers.emplace_back([&, p]() {
                const Status st = q->Push(MakeRequest(static_cast<std::uint64_t>(10 + p)));
                if (st.code() == ErrorCode::Unavailable) {
                    unavail.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }

        std::this_thread::sleep_for(2ms);
        q->Close();

        for (auto& th : producers) {
            th.join();
        }
        CHECK(unavail.load() == 6);

        // 排空原有 2 条后再 Pop 必须返回 Unavailable
        InferenceRequest item;
        CHECK(q->Pop(item).ok() && item.request_id == 1);
        CHECK(q->Pop(item).ok() && item.request_id == 2);
        CHECK(q->Pop(item).code() == ErrorCode::Unavailable);
    }

    // 7.3 场景 C: 并发读写全速运行期间随机时机 Close / Abort 竞态 (30 轮)
    for (int round = 0; round < 30; ++round) {
        const bool use_abort = (round % 2 == 1);
        std::atomic<std::uint64_t> drop_count{ 0 };

        BoundedQueueConfig cfg;
        cfg.capacity = 4;
        cfg.policy = BackpressurePolicy::Block;
        cfg.on_drop = [&](InferenceRequest&&, DropReason) {
            drop_count.fetch_add(1, std::memory_order_relaxed);
        };
        std::unique_ptr<BoundedQueue> q;
        CHECK(BoundedQueue::Create(cfg, q).ok());

        std::atomic<std::uint64_t> pushed_ok{ 0 };
        std::atomic<std::uint64_t> popped_ok{ 0 };

        std::vector<std::thread> threads;
        for (int p = 0; p < 3; ++p) {
            threads.emplace_back([&, p]() {
                for (int i = 0; i < 200; ++i) {
                    const Status st = q->Push(MakeRequest(static_cast<std::uint64_t>(p * 1000 + i)));
                    if (st.ok()) {
                        pushed_ok.fetch_add(1, std::memory_order_relaxed);
                    } else if (st.code() == ErrorCode::Unavailable) {
                        break;
                    }
                }
            });
        }
        for (int c = 0; c < 3; ++c) {
            threads.emplace_back([&]() {
                InferenceRequest item;
                while (q->Pop(item).ok()) {
                    popped_ok.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(1 + (round % 3)));
        if (use_abort) {
            q->Abort();
            q->Abort(); // 重复 Abort 幂等
        } else {
            q->Close();
        }

        for (auto& th : threads) {
            th.join();
        }
        CHECK(q->IsClosed());
        CHECK(q->Size() == 0);
        // 每一条成功入队的请求要么被消费, 要么被 Abort 回调回收
        CHECK(popped_ok.load() + drop_count.load() == pushed_ok.load());
    }
}

} // namespace

int main() {
    TestRequestContractAndStateMachine();
    TestConfigValidationAndBasicFifo();
    TestPriorityAndSamePriorityFifo();
    TestFourBackpressurePolicies();
    TestExpirationCancellationPurgeAndAbort();
    TestMpmcHighContentionAndConservation();
    TestCloseAndAbortWakeupZeroDeadlock();

    const int failures = g_failures.load(std::memory_order_relaxed);
    if (failures == 0) {
        std::cout << "[PASS] all edgeflow_scheduler_queue_tests passed\n";
        return 0;
    }
    std::cerr << "[FAIL] " << failures << " check(s) failed\n";
    return 1;
}
