#include "edgeflow/backend/rknn_backend.h"
#include "edgeflow/core/buffer_pool.h"
#include "edgeflow/core/dma_buf.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/system_probe.h"
#include "edgeflow/preprocess/rga_preprocessor.h"
#include "edgeflow/scheduler/scheduler.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace edgeflow;
using namespace std::chrono_literals;
using Outputs = std::vector<Tensor>;
using References = std::array<Outputs, 2>;

void Check(bool ok, const std::string& msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

void Require(const Status& status) {
    Check(status.ok(), status.message());
}

std::string ReadSysfsLine(const char* path) {
    std::ifstream in(path);
    std::string line;
    if (in && std::getline(in, line)) {
        return line;
    }
    return "n/a";
}

double ReadSocTempC() {
    std::ifstream in("/sys/class/thermal/thermal_zone0/temp");
    double milli_c = 0.0;
    if (in >> milli_c) {
        return milli_c / 1000.0;
    }
    return 0.0;
}

std::vector<std::size_t> ParseWorkers(const std::string& csv) {
    std::vector<std::size_t> out;
    std::stringstream ss(csv);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) {
            continue;
        }
        const auto n = static_cast<std::size_t>(std::stoul(token));
        Check(n >= 1 && n <= 32, "worker count out of range [1, 32]: " + token);
        out.push_back(n);
    }
    Check(!out.empty(), "empty worker list");
    return out;
}

struct ModelSpec {
    std::string label;
    std::string path;
    int size = 640;
    ResizeMode resize = ResizeMode::Letterbox;
    bool supports_bound = false;

    ModelConfig Config() const {
        ModelConfig cfg;
        cfg.model_path = path;
        cfg.backend_options["output_mode"] = "native";
        return cfg;
    }
};

std::shared_ptr<BufferPool> MakeDmaPool(std::size_t slots, std::size_t bytes) {
    auto pool = std::make_shared<BufferPool>();
    BufferPoolConfig cfg;
    cfg.backend = BufferBackend::DmaBuf;
    cfg.max_slots = slots;
    cfg.max_bytes = slots * bytes;
    Require(BufferPool::Create(cfg, *pool));
    return pool;
}

struct FrameSources {
    FrameDesc desc{ 1920, 1080, PixelFormat::NV12 };
    std::shared_ptr<BufferPool> pool = MakeDmaPool(2, desc.RequiredByteSize());
    std::array<std::shared_ptr<std::vector<std::uint8_t>>, 2> host;
    std::array<std::shared_ptr<BufferHandle>, 2> dma;

    FrameSources() {
        for (int k : { 0, 1 }) {
            auto& image = host[k];
            image = std::make_shared<std::vector<std::uint8_t>>(desc.RequiredByteSize(), k ? 100 : 155);
            for (std::size_t y = 0; y < desc.height; ++y) {
                for (std::size_t x = 0; x < desc.width; ++x) {
                    (*image)[y * desc.width + x] = static_cast<std::uint8_t>(16 + ((x / 4 + y / 3 + k * 110) % 220));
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

    InferenceRequest MakeRequest(const ModelSpec& model, int k, bool use_dma) const {
        InferenceRequest req;
        req.trace_id = k ? "B" : "A";
        req.preprocess_config.dst_width = static_cast<std::uint32_t>(model.size);
        req.preprocess_config.dst_height = static_cast<std::uint32_t>(model.size);
        req.preprocess_config.resize_mode = model.resize;
        if (use_dma) {
            Require(Frame::FromExternalDmaBuf(desc, dma[k]->DmaFd(), dma[k]->SizeBytes(), dma[k], req.frame));
        } else {
            Require(Frame::FromExternalHost(desc, host[k]->data(), host[k]->size(), host[k], req.frame));
        }
        return req;
    }
};

bool OutputsEqual(const Outputs& a, const Outputs& b) {
    if (a.size() != b.size() || a.empty()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].Desc().name != b[i].Desc().name || a[i].Desc().fmt != b[i].Desc().fmt ||
            !(a[i].Desc().quant == b[i].Desc().quant) || a[i].Desc().dtype != b[i].Desc().dtype ||
            a[i].Desc().dims != b[i].Desc().dims || a[i].SizeBytes() != b[i].SizeBytes() ||
            !a[i].RawData() || !b[i].RawData() ||
            std::memcmp(a[i].RawData(), b[i].RawData(), a[i].SizeBytes()) != 0) {
            return false;
        }
    }
    return true;
}

References BuildReferences(const ModelSpec& model, const FrameSources& src, RknnSdkVersion& sdk_ver) {
    RknnBackend backend;
    Require(backend.Load(model.Config()));
    Require(backend.QuerySdkVersion(sdk_ver));
    RgaPreprocessor rga({ false });
    References ref;
    for (int k : { 0, 1 }) {
        auto req = src.MakeRequest(model, k, false);
        req.preprocess_config.output_name = backend.InputDescs().front().name;
        Outputs in(1);
        Require(rga.Run(req.frame, req.preprocess_config, in.front()));
        Require(backend.Run(in, ref[k]));
    }
    Check(!OutputsEqual(ref[0], ref[1]), "A/B references must differ");
    return ref;
}

struct CaseResult {
    std::size_t workers = 0;
    double fps = 0;
    double rga_ms = 0;
    double run_ms = 0;
    double fetch_ms = 0;
    double infer_p99_ms = 0;
    double e2e_p99_ms = 0;
    double rss_mib = 0;
    double temp_c = 0;
    std::size_t verified_frames = 0;
};

CaseResult RunOneCase(
    const ModelSpec& model,
    const FrameSources& src,
    const References& ref,
    std::size_t workers,
    bool bind_outputs,
    int measure_frames
) {
    RknnPoolConfig pool_cfg;
    pool_cfg.model_config = model.Config();
    pool_cfg.context_mode = RknnContextMode::DupContext;
    pool_cfg.bind_native_outputs = bind_outputs;
    pool_cfg.profile_outputs = true;
    pool_cfg.run_timeout_ms = 5000;
    pool_cfg.core_masks.clear();
    pool_cfg.core_masks.reserve(workers);
    for (std::size_t i = 0; i < workers; ++i) {
        pool_cfg.core_masks.push_back((i % 2 == 0) ? "0" : "1");
    }

    RknnBackendPool group;
    Require(RknnBackend::CreatePool(pool_cfg, group));

    auto dma_pool = MakeDmaPool(workers, static_cast<std::size_t>(model.size) * model.size * 3);

    SchedulerConfig sched_cfg;
    sched_cfg.queue_capacity = std::max<std::size_t>(64, workers * 4);
    sched_cfg.metrics_window = static_cast<std::size_t>(measure_frames);
    sched_cfg.input_memory_type = MemoryType::DmaBuf;
    sched_cfg.dma_pool = dma_pool;
    sched_cfg.circuit_breaker.infer_timeout = 5000ms;
    auto breaker = group.circuit_breaker;
    sched_cfg.circuit_breaker.on_trip = [breaker](const std::string& reason) {
        breaker->Trip(reason);
    };

    std::vector<RknnBackend*> backends;
    std::vector<RgaPreprocessor*> preps;
    backends.reserve(workers);
    preps.reserve(workers);
    for (auto& b : group.backends) {
        auto p = std::make_unique<RgaPreprocessor>(RgaPreprocessorOptions{ false });
        backends.push_back(static_cast<RknnBackend*>(b.get()));
        preps.push_back(p.get());
        sched_cfg.workers.push_back({ std::move(b), std::move(p) });
    }

    std::unique_ptr<InferenceScheduler> scheduler;
    Require(InferenceScheduler::Create(std::move(sched_cfg), scheduler));
    Check(dma_pool->Stats().in_use_slots == workers, "DMA slot count mismatch");

    auto sum_output_timing = [&] {
        RknnContext::OutputTiming total;
        for (const auto* b : backends) {
            const auto t = b->raw_context().GetOutputTiming();
            total.prepare_ms += t.prepare_ms;
            total.run_ms += t.run_ms;
            total.fetch_ms += t.fetch_ms;
        }
        return total;
    };

    auto run_batch = [&](int total_frames, bool verify_bytes) {
        constexpr std::size_t kProducers = 4;
        const std::size_t max_inflight = std::max<std::size_t>(2, (workers * 2 + kProducers - 1) / kProducers);
        std::vector<std::future<std::size_t>> prod_futures;
        prod_futures.reserve(kProducers);
        for (std::size_t p = 0; p < kProducers; ++p) {
            const int count = total_frames / static_cast<int>(kProducers) +
                              (static_cast<int>(p) < (total_frames % static_cast<int>(kProducers)) ? 1 : 0);
            prod_futures.push_back(std::async(std::launch::async, [&, p, count]() -> std::size_t {
                std::deque<std::pair<int, std::future<InferenceOutput>>> inflight;
                int submitted = 0;
                std::size_t verified = 0;
                for (int i = 0; i < count; ++i) {
                    while (inflight.size() < max_inflight && submitted < count) {
                        const int k = (static_cast<int>(p) + submitted) % 2;
                        inflight.emplace_back(k, scheduler->SubmitFuture(src.MakeRequest(model, k, true)));
                        ++submitted;
                    }
                    auto [k, fut] = std::move(inflight.front());
                    inflight.pop_front();
                    auto out = fut.get();
                    Require(out.status);
                    Check(out.final_state == RequestState::Completed, "unexpected request state");
                    if (verify_bytes) {
                        Check(OutputsEqual(out.raw_tensors, ref[k]), "byte mismatch vs reference");
                        ++verified;
                    }
                }
                return verified;
            }));
        }
        std::size_t verified = 0;
        for (auto& f : prod_futures) {
            verified += f.get();
        }
        return verified;
    };

    const int warmup_frames = std::max<int>(16, static_cast<int>(workers) * 4);
    (void)run_batch(warmup_frames, false);
    const auto before_timing = sum_output_timing();

    const auto t0 = SteadyClock::now();
    const std::size_t verified = run_batch(measure_frames, true);
    const double wall_sec = std::chrono::duration<double>(SteadyClock::now() - t0).count();

    const auto after_timing = sum_output_timing();
    const auto metrics = scheduler->Metrics();
    ProcessSample ps;
    Require(ProcessProbe::CollectSelf(ps));

    CaseResult res;
    res.workers = workers;
    res.fps = static_cast<double>(measure_frames) / wall_sec;
    res.rga_ms = metrics.preprocess.mean_ms;
    res.run_ms = (after_timing.run_ms - before_timing.run_ms) / measure_frames;
    res.fetch_ms = (after_timing.fetch_ms - before_timing.fetch_ms) / measure_frames;
    res.infer_p99_ms = metrics.infer.p99_ms;
    res.e2e_p99_ms = metrics.total.p99_ms;
    res.rss_mib = static_cast<double>(ps.vm_rss_kib) / 1024.0;
    res.temp_c = ReadSocTempC();
    res.verified_frames = verified;

    for (std::size_t i = 0; i < workers; ++i) {
        const auto s = preps[i]->Stats();
        Check(s.cpu_fallbacks == 0, "unexpected RGA CPU fallback");
        Check(backends[i]->raw_context().BindingCount() == 1, "unexpected DMA rebinding");
    }

    scheduler->Shutdown();
    Check(dma_pool->Stats().in_use_slots == 0, "DMA slot leak after Shutdown");
    return res;
}

void PrintTableHeader(const std::string& title) {
    std::cout << "\n--- " << title << " ---\n"
              << std::right << std::setw(4) << "W"
              << " | " << std::setw(8) << "FPS"
              << " | " << std::setw(6) << "vs1W"
              << " | " << std::setw(7) << "RGA_ms"
              << " | " << std::setw(7) << "run_ms"
              << " | " << std::setw(8) << "fetch_ms"
              << " | " << std::setw(9) << "infer_p99"
              << " | " << std::setw(8) << "e2e_p99"
              << " | " << std::setw(8) << "RSS_MiB"
              << " | " << std::setw(6) << "TempC"
              << " | Verified\n";
}

void PrintRow(const CaseResult& r, double base_fps) {
    std::cout << std::fixed
              << std::right << std::setw(3) << r.workers << "W"
              << " | " << std::setw(8) << std::setprecision(2) << r.fps
              << " | " << std::setw(5) << std::setprecision(2) << (base_fps > 0 ? r.fps / base_fps : 1.0) << "x"
              << " | " << std::setw(7) << std::setprecision(2) << r.rga_ms
              << " | " << std::setw(7) << std::setprecision(2) << r.run_ms
              << " | " << std::setw(8) << std::setprecision(2) << r.fetch_ms
              << " | " << std::setw(9) << std::setprecision(2) << r.infer_p99_ms
              << " | " << std::setw(8) << std::setprecision(2) << r.e2e_p99_ms
              << " | " << std::setw(8) << std::setprecision(2) << r.rss_mib
              << " | " << std::setw(5) << std::setprecision(1) << r.temp_c << "C"
              << " | " << r.verified_frames << " ok\n";
}

} // namespace

int main(int argc, char** argv) try {
    std::string workers_csv = "1,2,3,4,6,8,10,12,14,16";
    std::string model_arg = "yolo";
    std::string mode_arg = "both";
    int frames = 200;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--workers" && i + 1 < argc) {
            workers_csv = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model_arg = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            mode_arg = argv[++i];
        } else if (arg == "--frames" && i + 1 < argc) {
            frames = std::stoi(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--workers 1,2,3,4,6,8,10,12,14,16]"
                      << " [--model yolo|mobile|both]"
                      << " [--mode original|bound|both]"
                      << " [--frames 200]\n";
            return 0;
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }

    const auto worker_steps = ParseWorkers(workers_csv);
    Check(frames >= 16, "frames must be >= 16");

    std::vector<ModelSpec> models;
    if (model_arg == "yolo" || model_arg == "both") {
        models.push_back({ "YOLOv8n (640 Letterbox, 1080p NV12 DMA)", STEP5_YOLO, 640, ResizeMode::Letterbox, true });
    }
    if (model_arg == "mobile" || model_arg == "both") {
        models.push_back({ "MobileNetV1 (224 Stretch, 1080p NV12 DMA)", SystemProbe::kDefaultModelPath, 224, ResizeMode::Stretch, false });
    }
    Check(!models.empty(), "invalid --model (use yolo|mobile|both)");

    for (auto path : { "/dev/dri/renderD129", "/dev/rga", DmaBufAllocator::kDefaultHeapPath }) {
        Check(::access(path, R_OK | W_OK) == 0, std::string("missing device: ") + path);
    }

    std::cout << "=== Board Frequencies ===\n"
              << "NPU:  " << ReadSysfsLine("/sys/class/devfreq/27700000.npu/cur_freq")
              << " (" << ReadSysfsLine("/sys/class/devfreq/27700000.npu/governor") << ")\n"
              << "CPU0: " << ReadSysfsLine("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq")
              << " (" << ReadSysfsLine("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor") << ")\n"
              << "CPU4: " << ReadSysfsLine("/sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq")
              << " (" << ReadSysfsLine("/sys/devices/system/cpu/cpufreq/policy4/scaling_governor") << ")\n"
              << "DMC:  " << ReadSysfsLine("/sys/class/devfreq/dmc/cur_freq")
              << " (" << ReadSysfsLine("/sys/class/devfreq/dmc/governor") << ")\n";

    FrameSources src;
    for (const auto& model : models) {
        Check(::access(model.path.c_str(), R_OK) == 0, "missing model: " + model.path);
        RknnSdkVersion sdk_ver;
        const auto ref = BuildReferences(model, src, sdk_ver);
        std::cout << "\n=== " << model.label << " | frames=" << frames << " ===\n"
                  << "RKNN runtime: " << sdk_ver.api_version
                  << " | driver: " << sdk_ver.drv_version << "\n";

        std::vector<bool> bind_modes;
        if (mode_arg == "original" || mode_arg == "both" || !model.supports_bound) {
            bind_modes.push_back(false);
        }
        if (model.supports_bound && (mode_arg == "bound" || mode_arg == "both")) {
            bind_modes.push_back(true);
        }
        Check(!bind_modes.empty(), "invalid --mode (use original|bound|both)");

        for (bool bind : bind_modes) {
            PrintTableHeader(bind ? "bound (native output zero-copy + ARM NEON)" : "original (rknn_outputs_get native)");
            double base_fps = 0.0;
            for (std::size_t w : worker_steps) {
                const auto res = RunOneCase(model, src, ref, w, bind, frames);
                if (base_fps == 0.0) {
                    base_fps = res.fps;
                }
                PrintRow(res, base_fps);
            }
        }
    }
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "worker_scaling_bench failed: " << ex.what() << std::endl;
    return 1;
}
