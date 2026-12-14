// 端到端 A/B 性能压测程序: 分别统计预处理、推理、后处理和整帧延迟、绑定次数及进程资源增量
#include "edgeflow/backend/dma_tensor.h"
#include "edgeflow/backend/rknn_backend.h"
#include "edgeflow/core/image_io.h"
#include "edgeflow/core/json_utils.h"
#include "edgeflow/postprocess/classification.h"
#include "edgeflow/postprocess/output_values.h"
#include "edgeflow/preprocess/rga_preprocessor.h"
#include "json_report_helpers.h"
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

using namespace edgeflow;

namespace {

void check(const Status& s) {
    if (!s.ok()) {
        throw std::runtime_error(s.message());
    }
}

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

using Clock = std::chrono::steady_clock;

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

ProcessSample sample() {
    // 计时窗口外刷新 Linux 内核线程本地 RSS 统计缓存，降低滞后抖动
    const auto n = ::sysconf(_SC_PAGESIZE);
    if (n > 0) {
        void* p = ::mmap(nullptr, static_cast<std::size_t>(n), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            *static_cast<volatile char*>(p) = 1;
            (void)::munmap(p, static_cast<std::size_t>(n));
        }
    }
    ProcessSample result;
    check(ProcessProbe::CollectSelf(result));
    return result;
}

// 样图放大成 1080p NV12 模拟视频帧并写入 DMA-BUF（预热前执行一次）
Frame video(const RgbImage& im, BufferPool& pool) {
    FrameDesc desc{ 1920, 1080, PixelFormat::NV12 };
    BufferHandle slot;
    check(pool.Acquire(desc.RequiredByteSize(), slot));
    check(slot.SyncStart(DmaBufSyncMode::Write));
    auto* yplane = static_cast<std::uint8_t*>(slot.Data());
    auto* uv = yplane + 1920 * 1080;
    for (int y = 0; y < 1080; y += 2) {
        for (int x = 0; x < 1920; x += 2) {
            int u = 0;
            int v = 0;
            for (int j = 0; j < 2; ++j) {
                for (int i = 0; i < 2; ++i) {
                    const int sx = (x + i) * static_cast<int>(im.width) / 1920;
                    const int sy = (y + j) * static_cast<int>(im.height) / 1080;
                    const auto* p = &im.data[(static_cast<std::size_t>(sy) * im.width + static_cast<std::size_t>(sx)) * 3];
                    const int r = p[0];
                    const int g = p[1];
                    const int b = p[2];
                    yplane[(y + j) * 1920 + x + i] = static_cast<std::uint8_t>(16 + (66 * r + 129 * g + 25 * b + 128) / 256);
                    u += -38 * r - 74 * g + 112 * b;
                    v += 112 * r - 94 * g - 18 * b;
                }
            }
            uv[(y / 2) * 1920 + x] = static_cast<std::uint8_t>((128 * 1024 + u + 512) / 1024);
            uv[(y / 2) * 1920 + x + 1] = static_cast<std::uint8_t>((128 * 1024 + v + 512) / 1024);
        }
    }
    check(slot.SyncEnd(DmaBufSyncMode::Write));
    Frame frame;
    const int fd = slot.DmaFd();
    check(Frame::FromExternalDmaBuf(desc, fd, desc.RequiredByteSize(), slot.IntoSharedOwner(), frame));
    return frame;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 7) {
        std::cerr << "step5_ab mobile|yolo jpeg|nv12 copy|dma float|native runs file.json\n";
        return 2;
    }
    const std::string model = argv[1];
    const std::string src = argv[2];
    const std::string route = argv[3];
    const std::string mode = argv[4];
    const std::string number = argv[5];
    std::size_t runs = 0;
    const auto parsed = std::from_chars(number.data(), number.data() + number.size(), runs);
    const bool yolo = (model == "yolo");
    const bool dma = (route == "dma");
    if ((!yolo && model != "mobile") || (src != "jpeg" && src != "nv12") || (!dma && route != "copy") ||
        (mode != "float" && mode != "native") || parsed.ec != std::errc{} ||
        parsed.ptr != number.data() + number.size() || !runs) {
        return 2;
    }
    constexpr std::size_t warmup = 20;
    const auto cold = SystemProbe::CollectHardwareSnapshot();

    ModelConfig cfg;
    cfg.model_path = yolo ? STEP5_YOLO : SystemProbe::kDefaultModelPath;
    cfg.backend_options["output_mode"] = mode;
    cfg.compute_model_sha256 = true;
    RknnBackend backend;
    check(backend.Load(cfg));
    RknnSdkVersion sdk;
    check(backend.QuerySdkVersion(sdk));

    const auto& desc = backend.InputDescs().at(0);
    PreprocessConfig pc;
    pc.dst_width = desc.dims.at(2);
    pc.dst_height = desc.dims.at(1);
    pc.output_name = desc.name;
    pc.resize_mode = yolo ? ResizeMode::Letterbox : ResizeMode::Stretch;

    RgbImage im;
    check(LoadJpegRgb24(yolo ? STEP5_BUS : "/usr/share/model/dog_224x224.jpg", im));

    BufferPool pool;
    BufferPoolConfig pool_cfg;
    pool_cfg.backend = BufferBackend::DmaBuf;
    pool_cfg.max_slots = 2;
    pool_cfg.max_bytes = 8 * 1024 * 1024;
    check(BufferPool::Create(pool_cfg, pool));

    Frame frame;
    if (src == "nv12") {
        frame = video(im, pool);
    } else {
        check(Frame::FromHostView({ im.width, im.height, PixelFormat::RGB888 }, im.data.data(), im.data.size(), frame));
    }

    std::vector<Tensor> in(1);
    std::vector<Tensor> out;
    if (dma) {
        check(AcquireDmaTensor(pool, desc, in[0]));
    }
    const int fd = in[0].DmaFd();
    RgaPreprocessor rga({ false });
    LetterboxInfo info;
    std::vector<float> scores;
    std::vector<ClassPrediction> cls;
    std::vector<Detection> boxes;
    std::array<std::vector<double>, 4> samples;
    for (auto& s : samples) {
        s.resize(runs, 0.0);
    }

    auto step = [&](std::size_t i) {
        const auto t0 = Clock::now();
        check(rga.Run(frame, pc, in[0], &info));
        const auto t1 = Clock::now();
        check(backend.Run(in, out));
        const auto t2 = Clock::now();
        if (yolo) {
            check(DecodeYoloV8(out, DetectionConfig{}, boxes));
            check(MapDetectionsToOriginal(info, boxes));
        } else {
            check(ReadScores(out.at(0), scores));
            check(TopKPredictions(scores, 5, cls));
        }
        const auto t3 = Clock::now();
        samples[0][i] = ms(t0, t1);
        samples[1][i] = ms(t1, t2);
        samples[2][i] = ms(t2, t3);
        samples[3][i] = ms(t0, t3);
    };

    for (std::size_t i = 0; i < warmup; ++i) {
        step(0);
    }
    std::vector<const void*> storage;
    std::size_t output_bytes = 0;
    for (const auto& t : out) {
        storage.push_back(t.RawData());
        output_bytes += t.SizeBytes();
    }
    auto active = SystemProbe::CollectHardwareSnapshot();
    sample();
    const auto before = sample();
    const auto start = Clock::now();
    for (std::size_t i = 0; i < runs; ++i) {
        step(i);
        if (i == runs / 2) {
            active = SystemProbe::CollectHardwareSnapshot();
        }
    }
    const double wall = ms(start, Clock::now());
    const auto after = sample();
    const auto hot = SystemProbe::CollectHardwareSnapshot();
    const auto delta = ProcessProbe::ComputeDelta(before, after, wall);
    const auto binds = backend.raw_context().BindingCount();
    require(binds == (dma ? 1u : 0u) && fd == in[0].DmaFd(), "unexpected DMA binding");
    require(rga.Stats().rga_runs == warmup + runs && rga.Stats().cpu_fallbacks == 0, "RGA fallback");
    for (std::size_t i = 0; i < out.size(); ++i) {
        require(storage.at(i) == out[i].RawData(), "output moved");
    }
    if (src == "jpeg") {
        if (yolo) {
            require(boxes.size() == 5, "expected five detections");
        } else {
            require(cls[0].class_id == 156 && std::abs(cls[0].score - 0.935f) < 0.01f, "wrong classification");
        }
    }

    const auto sha = backend.model_sha256();
    backend.Reset();
    if (dma) {
        require(::fcntl(fd, F_GETFD) >= 0, "external fd closed by runtime");
    }
    in.clear();
    require(pool.Stats().in_use_slots == (src == "nv12" ? 1u : 0u), "input slot not released");

    std::ostringstream json;
    json.imbue(std::locale::classic());
    json << std::setprecision(15)
         << "{\n\"model\":" << JsonQuote(model)
         << ",\"sha256\":" << JsonQuote(sha)
         << ",\"sdk\":" << JsonQuote(sdk.api_version)
         << ",\"driver\":" << JsonQuote(sdk.drv_version)
         << ",\"source\":" << JsonQuote(src)
         << ",\"input_path\":" << JsonQuote(route)
         << ",\"output_mode\":" << JsonQuote(mode)
         << ",\"warmup\":" << warmup
         << ",\"runs\":" << runs
         << ",\"dma_bindings\":" << binds
         << ",\"inputs_set_per_frame\":" << (!dma ? 1 : 0)
         << ",\"output_bytes\":" << output_bytes
         << ",\"rga_runs\":" << rga.Stats().rga_runs - warmup
         << ",\"cpu_fallbacks\":" << rga.Stats().cpu_fallbacks
         << ",\"wall_fps\":" << runs * 1000.0 / wall
         << ",\"user_ms_frame\":" << delta.cpu_user_ms / runs
         << ",\"sys_ms_frame\":" << delta.cpu_sys_ms / runs
         << ",\"cpu_ms_frame\":" << delta.cpu_total_ms / runs;
    const char* names[] = { "preprocess", "inference", "postprocess", "frame" };
    for (int k = 0; k < 4; ++k) {
        LatencyStats stats;
        check(ComputeLatencyStats(samples[k], stats));
        json << ",\n"
             << JsonQuote(names[k]) << ":";
        report::WriteLatencyStats(json, stats);
    }
    json << ",\n\"process\":";
    report::WriteProcessDelta(json, delta);
    json << ",\n\"before\":";
    report::WriteHardwareSnapshot(json, cold);
    json << ",\n\"active\":";
    report::WriteHardwareSnapshot(json, active);
    json << ",\n\"after\":";
    report::WriteHardwareSnapshot(json, hot);
    json << ",\n\"predictions\":[";
    if (yolo) {
        for (std::size_t i = 0; i < boxes.size(); ++i) {
            const auto& b = boxes[i];
            json << (i ? "," : "") << "[" << b.class_id << "," << b.score << ","
                 << b.x1 << "," << b.y1 << "," << b.x2 << "," << b.y2 << "]";
        }
    } else {
        json << "[" << cls[0].class_id << "," << cls[0].score << "]";
    }
    json << "]}\n";

    std::ofstream file(argv[6]);
    file << json.str();
    file.close();
    require(static_cast<bool>(file), "cannot write JSON");
    std::cout << model << " " << src << " " << route << " " << mode
              << " runs=" << runs << " fps=" << runs * 1000.0 / wall
              << " rss=" << delta.vm_rss_delta_kib << " fds=" << delta.open_fds_delta << "\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
