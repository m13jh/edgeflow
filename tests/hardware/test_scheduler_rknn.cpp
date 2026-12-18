// 双核异步零拷贝验收。超时只在用户态计时，严禁向驱动注入短超时。
#include "edgeflow/backend/rknn_backend.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/system_probe.h"
#include "edgeflow/preprocess/rga_preprocessor.h"
#include "edgeflow/scheduler/scheduler.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <deque>
#include <filesystem>
#include <future>
#include <iostream>
#include <malloc.h>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace {

using namespace edgeflow;
using namespace std::chrono_literals;
using Outputs = std::vector<Tensor>;
using References = std::array<Outputs, 2>;
using Mode = RknnContextMode;

void Check(bool ok, const std::string& why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}

void Require(const Status& s) {
    Check(s.ok(), s.message());
}

struct Model {
    std::string path;
    std::uint32_t size;
    ResizeMode resize;

    ModelConfig Config() const {
        ModelConfig cfg;
        cfg.model_path = path;
        cfg.backend_options = { { "output_mode", "native" } };
        return cfg;
    }
};

std::shared_ptr<BufferPool> MakePool(std::size_t count, std::size_t bytes) {
    auto pool = std::make_shared<BufferPool>();
    BufferPoolConfig opts;
    opts.backend = BufferBackend::DmaBuf;
    opts.max_slots = count;
    opts.max_bytes = count * bytes;
    Require(BufferPool::Create(opts, *pool));
    return pool;
}

// A/B 两份像素只写一次；Host 与 DMA 源使用完全相同的 1080p NV12 字节
struct Sources {
    FrameDesc desc{ 1920, 1080, PixelFormat::NV12 };
    std::shared_ptr<BufferPool> pool = MakePool(2, desc.RequiredByteSize());
    std::array<std::shared_ptr<std::vector<std::uint8_t>>, 2> host;
    std::array<std::shared_ptr<BufferHandle>, 2> dma;

    Sources() {
        for (int k : { 0, 1 }) {
            auto& image = host[k];
            image = std::make_shared<std::vector<std::uint8_t>>(desc.RequiredByteSize(), k ? 100 : 155);
            for (std::size_t y = 0; y < desc.height; ++y) {
                for (std::size_t x = 0; x < desc.width; ++x) {
                    (*image)[y * desc.width + x] = 16 + ((x / 4 + y / 3 + k * 110) % 220);
                }
            }
            auto& buf = dma[k];
            buf = std::make_shared<BufferHandle>();
            Require(pool->Acquire(image->size(), *buf));
            Require(buf->SyncStart(DmaBufSyncMode::Write));
            std::memcpy(buf->Data(), image->data(), image->size());
            Require(buf->SyncEnd(DmaBufSyncMode::Write));
        }
    }

    InferenceRequest Request(const Model& model, int k, bool use_dma) const {
        InferenceRequest r;
        r.trace_id = k ? "B" : "A";
        auto& prep = r.preprocess_config;
        prep.dst_width = prep.dst_height = model.size;
        prep.resize_mode = model.resize;
        if (use_dma) {
            Require(Frame::FromExternalDmaBuf(desc, dma[k]->DmaFd(), dma[k]->SizeBytes(), dma[k], r.frame));
        } else {
            Require(Frame::FromExternalHost(desc, host[k]->data(), host[k]->size(), host[k], r.frame));
        }
        return r;
    }
};

bool Equal(const Outputs& a, const Outputs& b) {
    if (a.size() != b.size() || a.empty()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (
            a[i].Desc().name != b[i].Desc().name || a[i].Desc().fmt != b[i].Desc().fmt ||
            !(a[i].Desc().quant == b[i].Desc().quant) ||
            a[i].Desc().dtype != b[i].Desc().dtype || a[i].Desc().dims != b[i].Desc().dims ||
            a[i].SizeBytes() != b[i].SizeBytes() || !a[i].RawData() || !b[i].RawData() ||
            std::memcmp(a[i].RawData(), b[i].RawData(), a[i].SizeBytes()) != 0
        ) {
            return false;
        }
    }
    return true;
}

// 参考后端仅走 Host 输入，返回前彻底释放，绝不从已 Run 的上下文复制
References Reference(const Model& model, const Sources& sources) {
    RknnBackend backend;
    Require(backend.Load(model.Config()));
    RgaPreprocessor rga({ false });
    References ref;
    for (int k : { 0, 1 }) {
        auto r = sources.Request(model, k, false);
        r.preprocess_config.output_name = backend.InputDescs().front().name;
        Outputs input(1);
        Require(rga.Run(r.frame, r.preprocess_config, input.front()));
        Require(backend.Run(input, ref[k]));
    }
    Check(!Equal(ref[0], ref[1]), "A/B references must differ");
    return ref;
}

// 观察指针只在收齐所有结果后、Shutdown 销毁 Worker 前使用
struct Pipeline {
    std::shared_ptr<BufferPool> pool;
    std::shared_ptr<RknnCircuitBreaker> breaker;
    std::vector<RknnBackend*> backends;
    std::vector<RgaPreprocessor*> preprocessors;
    std::unique_ptr<InferenceScheduler> scheduler;

    Pipeline(const Model& model, Mode mode, int cores, bool trip = false, bool bind = false) {
        RknnPoolConfig opts;
        opts.model_config = model.Config();
        opts.bind_native_outputs = bind;
        opts.context_mode = mode;
        opts.core_masks.resize(cores);
        opts.run_timeout_ms = trip ? 1 : 1500;
        RknnBackendPool group;
        Require(RknnBackend::CreatePool(opts, group));
        breaker = group.circuit_breaker;
        SchedulerConfig config;
        config.metrics_window = 100; // 只保留正式测量的 100 帧，排除预热
        config.input_memory_type = MemoryType::DmaBuf;
        pool = MakePool(cores, model.size * model.size * 3);
        config.dma_pool = pool;
        config.circuit_breaker.infer_timeout = trip ? 1ms : 1500ms;
        config.circuit_breaker.on_trip = [hw = breaker](const std::string& reason) {
            hw->Trip(reason);
        };
        for (auto& backend : group.backends) {
            auto prep = std::make_unique<RgaPreprocessor>(RgaPreprocessorOptions{ false });
            preprocessors.push_back(prep.get());
            backends.push_back(static_cast<RknnBackend*>(backend.get()));
            config.workers.push_back({ std::move(backend), std::move(prep) });
        }
        Require(InferenceScheduler::Create(std::move(config), scheduler));
        Check(pool->Stats().in_use_slots == backends.size(), "missing worker slots");
    }

    void Close(std::size_t expected = 0) {
        if (expected) {
            std::size_t runs = 0;
            for (std::size_t i = 0; i < backends.size(); ++i) {
                const auto stats = preprocessors[i]->Stats();
                Check(stats.cpu_fallbacks == 0 && stats.rga_runs > 0, "RGA fallback or idle worker");
                Check(backends[i]->raw_context().BindingCount() == 1, "worker rebound DMA");
                runs += stats.rga_runs;
            }
            Check(runs == expected && scheduler->Metrics().completed == expected, "frame count mismatch");
        }
        scheduler->Shutdown();
        Check(pool->Stats().in_use_slots == 0, "DMA slot leak");
    }
};

// 两个生产者各自保持最多四帧在途，逐分支校验原始字节，不囤积 YOLO 大输出
void Batch(Pipeline& pipe, const Model& model, const Sources& src, const References& ref, bool dma, int count) {
    auto produce = [&](int producer) {
        std::deque<std::future<InferenceOutput>> futures;
        for (int i = 0; i < count / 2; ++i) {
            while (futures.size() < 4 && i + static_cast<int>(futures.size()) < count / 2) {
                int k = (producer + i + futures.size()) % 2;
                futures.push_back(pipe.scheduler->SubmitFuture(src.Request(model, k, dma)));
            }
            auto out = futures.front().get();
            futures.pop_front();
            Require(out.status);
            const int k = (producer + i) % 2;
            Check(out.trace_id == (k ? "B" : "A") && out.final_state == RequestState::Completed && out.letterbox_info, "invalid trace or state");
            if (!Equal(out.raw_tensors, ref[k])) {
                throw std::runtime_error(
                    "mismatch index=" + std::to_string(i) + " trace=" + out.trace_id +
                    " source=" + (dma ? "DMA" : "Host") +
                    " other_ref=" + std::to_string(Equal(out.raw_tensors, ref[1 - k]))
                );
            }
        }
    };
    auto left = std::async(std::launch::async, produce, 0);
    auto right = std::async(std::launch::async, produce, 1);
    left.get();
    right.get();
}

double Measure(const Model& model, const Sources& src, const References& ref, Mode mode, int cores) {
    std::cout << "measuring " << model.path << " cores=" << cores << " dup=" << (mode == Mode::DupContext) << std::endl;
    Pipeline pipe(model, mode, cores);
    const int host = cores == 2 ? 100 : 0;
    if (host) {
        Batch(pipe, model, src, ref, false, host);
    }
    Batch(pipe, model, src, ref, true, 8);
    const auto start = SteadyClock::now();
    Batch(pipe, model, src, ref, true, 100);
    const auto seconds = std::chrono::duration<double>(SteadyClock::now() - start).count();
    const auto metrics = pipe.scheduler->Metrics();
    Check(metrics.infer.count == 100 && metrics.preprocess.count == 100, "missing samples");
    std::cout << "100 frames mean ms: preprocess=" << metrics.preprocess.mean_ms
              << " backend=" << metrics.infer.mean_ms << " wall FPS=" << 100.0 / seconds << std::endl;
    pipe.Close(host + 108);
    return 100.0 / seconds;
}

void TestSafeTrip(const Model& model, const Sources& src) {
    Pipeline pipe(model, Mode::DupContext, 2, true);
    auto& scheduler = *pipe.scheduler;
    // 先准备好全部帧，再并发提交到两个 Worker，不人为延长任何硬件任务
    std::vector<InferenceRequest> requests;
    for (int i = 0; i < 16; ++i) {
        requests.push_back(src.Request(model, i % 2, true));
    }
    std::vector<std::future<InferenceOutput>> pending;
    for (auto& r : requests) {
        pending.push_back(scheduler.SubmitFuture(std::move(r)));
    }
    std::size_t timed = 0;
    std::size_t unavailable = 0;
    auto earliest_timeout = SteadyTimePoint::max();
    auto earliest_abort = SteadyTimePoint::max();
    for (auto& f : pending) {
        auto out = f.get();
        Check(out.final_state == RequestState::Failed && out.raw_tensors.empty(), "unexpected timeout state");
        if (out.status.code() == ErrorCode::TimedOut) {
            Check(out.timings.infer_end_time && out.status.message() == "rknn_run exceeded user timeout", "unexpected driver timeout");
            earliest_timeout = std::min(earliest_timeout, out.timings.finish_time.value());
            ++timed;
        } else {
            Check(out.status.code() == ErrorCode::Unavailable, "queued request did not fail fast");
            if (out.timings.enqueue_time && !out.timings.dequeue_time) {
                earliest_abort = std::min(earliest_abort, out.timings.finish_time.value());
            }
            ++unavailable;
        }
    }
    Check(earliest_abort < earliest_timeout, "watchdog did not fail queued frames before Run returned");
    Check(timed >= 1 && timed <= 2 && timed + unavailable == 16, "unexpected in-flight count");
    Check(scheduler.IsCircuitOpen() && pipe.breaker->TripCount() == 1, "circuit propagation failed");
    auto r = src.Request(model, 0, true);
    auto start = SteadyClock::now();
    auto result = scheduler.Submit(std::move(r), [](InferenceOutput&&) {});
    Check(SteadyClock::now() - start < 1ms && result.code() == ErrorCode::Unavailable, "slow rejection");
    pipe.Close();
    Check(scheduler.Metrics().backend_timeouts == timed, "timeout count mismatch");
    std::cout << "safe trip: timed out=" << timed << " unavailable=" << unavailable << std::endl;
}

std::size_t Threads() {
    std::filesystem::directory_iterator it("/proc/self/task");
    return std::distance(it, std::filesystem::directory_iterator{});
}

ProcessSample Sample() {
    malloc_trim(0);
    ProcessSample s;
    Require(ProcessProbe::CollectSelf(s));
    return s;
}

void TestLifecycle(const Model& model, const Sources& src, const References& ref) {
    // 排除首次初始化开销，连续建池、运行和逆序关闭十轮
    auto round = [&] {
        Pipeline pipe(model, Mode::DupContext, 2);
        Batch(pipe, model, src, ref, true, 8);
        pipe.Close(8);
    };
    round();
    round();
    auto before = Sample();
    const auto threads = Threads();
    for (int i = 0; i < 10; ++i) {
        round();
    }
    const auto deadline = SteadyClock::now() + 1s;
    while (Threads() > threads && SteadyClock::now() < deadline) {
        std::this_thread::yield();
    }
    auto delta = ProcessProbe::ComputeDelta(before, Sample());
    std::cout << "10 rounds: fd delta=" << delta.open_fds_delta << " threads=" << threads << " -> " << Threads()
              << " RSS delta KiB=" << delta.vm_rss_delta_kib << std::endl;
    Check(!delta.open_fds_delta && Threads() == threads && delta.vm_rss_delta_kib < 4096, "resource growth");
}

void TestBoundOutputs(const Model& yolo, const Sources& src, const References& ref) {
    // 1. Float 输出模式不允许开启原生输出直绑，必须显式返回 Unsupported
    {
        RknnPoolConfig opts;
        opts.model_config = yolo.Config();
        opts.model_config.backend_options["output_mode"] = "float";
        opts.core_masks = { "0" };
        opts.bind_native_outputs = true;
        RknnBackendPool group;
        auto status = RknnBackend::CreatePool(opts, group);
        Check(status.code() == ErrorCode::Unsupported && group.backends.empty(), "accepted incompatible float output binding");
    }
    // 2. 单核与双核绑定原生输出 + ARM NEON 还原，逐字节对齐串行参考结果
    for (int cores : { 1, 2 }) {
        Pipeline pipe(yolo, Mode::DupContext, cores, false, true);
        for (const auto* b : pipe.backends) {
            Check(b->raw_context().HasBoundOutputs(), "bound outputs not enabled");
        }
        Batch(pipe, yolo, src, ref, true, 20);
        pipe.Close(20);
    }
    std::cout << "bound native outputs regression: 1W & 2W byte-exact OK" << std::endl;
}

} // namespace

int main() try {
    const Model mobile{ SystemProbe::kDefaultModelPath, 224, ResizeMode::Stretch };
    const Model yolo{ STEP5_YOLO, 640, ResizeMode::Letterbox };
    for (auto path : { "/dev/dri/renderD129", "/dev/rga", DmaBufAllocator::kDefaultHeapPath }) {
        if (::access(path, R_OK | W_OK) != 0) {
            std::cout << "missing device " << path << '\n';
            return 77;
        }
    }
    if (::access(mobile.path.c_str(), R_OK) || ::access(yolo.path.c_str(), R_OK)) {
        return 77;
    }
    Sources src;
    for (const auto& model : { mobile, yolo }) {
        const auto ref = Reference(model, src);
        const auto single = Measure(model, src, ref, Mode::DupContext, 1);
        for (auto mode : { Mode::DupContext, Mode::DualInit }) {
            auto dual = Measure(model, src, ref, mode, 2);
            std::cout << model.path << " " << (mode == Mode::DupContext ? "dup" : "dual_init")
                      << " 1080p NV12 DMA FPS: single=" << single << " dual=" << dual << " speedup=" << dual / single << std::endl;
        }
        if (model.size == 224) {
            TestLifecycle(model, src, ref);
        } else if (model.size == 640) {
            TestBoundOutputs(model, src, ref);
        }
    }
    // 独立验证曾出现错位的 224 Letterbox 路径，精度要求与默认分类配置相同
    {
        const Model padded{ mobile.path, 224, ResizeMode::Letterbox };
        const auto ref = Reference(padded, src);
        Pipeline pipe(padded, Mode::DupContext, 2);
        Batch(pipe, padded, src, ref, true, 100);
        pipe.Close(100);
        std::cout << "224 Letterbox DMA regression: 100/100" << std::endl;
    }
    TestSafeTrip(yolo, src);
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "scheduler hardware test stopped: " << ex.what() << std::endl;
    return 1;
}
