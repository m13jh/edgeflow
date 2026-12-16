// RK3576 P3 Step 0 硬件并发探针（分项可控 + 严格 fail-fast 防内核 job abort 级联崩溃）
#include "edgeflow/core/dma_buf.h"
#include "edgeflow/core/process_probe.h"
#include "rknn_api.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <mutex>
#include <rga/im2d_buffer.h>
#include <rga/im2d_common.h>
#include <rga/im2d_single.h>
#include <rga/im2d_type.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace edgeflow;

namespace {

constexpr const char* kMobileNetPath = "/usr/share/model/RK3576/mobilenet_v1.rknn";
constexpr const char* kYoloPath = "/home/kickpi/project/edgeflow/models/yolov8n.rknn";
constexpr double kFailFastTimeoutMs = 1500.0;

struct ModelTarget {
    std::string name;
    std::string path;
};

struct ModelMeta {
    rknn_input_output_num io_num{};
    rknn_tensor_attr input_attr{};
    rknn_tensor_attr native_nhwc_input{};
    std::vector<rknn_tensor_attr> output_attrs;
    std::uint32_t height = 0;
    std::uint32_t width = 0;
    std::uint32_t channels = 0;
};

using ByteOutputs = std::vector<std::vector<std::uint8_t>>;

struct ScopedRknnCtx {
    rknn_context ctx = 0;
    ScopedRknnCtx() = default;
    ~ScopedRknnCtx() {
        Reset();
    }
    ScopedRknnCtx(const ScopedRknnCtx&) = delete;
    ScopedRknnCtx& operator=(const ScopedRknnCtx&) = delete;
    void Reset() {
        if (ctx != 0) {
            (void)rknn_destroy(ctx);
            ctx = 0;
        }
    }
};

struct ScopedRknnMem {
    rknn_context ctx = 0;
    rknn_tensor_mem* mem = nullptr;
    ScopedRknnMem() = default;
    ~ScopedRknnMem() {
        Reset();
    }
    ScopedRknnMem(const ScopedRknnMem&) = delete;
    ScopedRknnMem& operator=(const ScopedRknnMem&) = delete;
    void Reset() {
        if (mem != nullptr && ctx != 0) {
            (void)rknn_destroy_mem(ctx, mem);
        }
        mem = nullptr;
        ctx = 0;
    }
};

struct ScopedRgaHandle {
    rga_buffer_handle_t handle = 0;
    explicit ScopedRgaHandle(rga_buffer_handle_t h = 0) noexcept
        : handle(h) {}
    ~ScopedRgaHandle() {
        if (handle != 0) {
            releasebuffer_handle(handle);
        }
    }
    ScopedRgaHandle(const ScopedRgaHandle&) = delete;
    ScopedRgaHandle& operator=(const ScopedRgaHandle&) = delete;
};

void CheckRknn(int rc, const char* op) {
    if (rc != RKNN_SUCC) {
        throw std::runtime_error(std::string(op) + " failed rc=" + std::to_string(rc));
    }
}

void CheckStatus(const Status& status, const char* op) {
    if (!status.ok()) {
        throw std::runtime_error(std::string(op) + " failed: " + status.message());
    }
}

std::vector<std::uint8_t> ReadFileBytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("failed to open file: " + path);
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        throw std::runtime_error("empty or invalid file: " + path);
    }
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("failed to read file: " + path);
    }
    return buf;
}

ModelMeta QueryMeta(rknn_context ctx) {
    ModelMeta m;
    CheckRknn(rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &m.io_num, sizeof(m.io_num)), "query io_num");
    if (m.io_num.n_input != 1) {
        throw std::runtime_error("expected 1 input, got " + std::to_string(m.io_num.n_input));
    }
    m.input_attr.index = 0;
    CheckRknn(rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &m.input_attr, sizeof(m.input_attr)), "query input_attr");
    m.native_nhwc_input.index = 0;
    CheckRknn(
        rknn_query(ctx, RKNN_QUERY_NATIVE_NHWC_INPUT_ATTR, &m.native_nhwc_input, sizeof(m.native_nhwc_input)),
        "query native_nhwc_input"
    );
    if (m.input_attr.n_dims != 4 || m.input_attr.fmt != RKNN_TENSOR_NHWC || m.input_attr.dims[3] != 3) {
        throw std::runtime_error("expected 4D NHWC 3-channel input");
    }
    m.height = m.input_attr.dims[1];
    m.width = m.input_attr.dims[2];
    m.channels = m.input_attr.dims[3];

    m.output_attrs.resize(m.io_num.n_output);
    for (std::uint32_t i = 0; i < m.io_num.n_output; ++i) {
        m.output_attrs[i].index = i;
        CheckRknn(
            rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &m.output_attrs[i], sizeof(rknn_tensor_attr)),
            "query output_attr"
        );
    }
    return m;
}

std::vector<std::uint8_t> MakeSyntheticRgb(std::uint32_t w, std::uint32_t h, int pattern_id) {
    std::vector<std::uint8_t> img(static_cast<std::size_t>(w) * h * 3);
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 3;
            if (pattern_id == 0) {
                img[idx + 0] = static_cast<std::uint8_t>((x * 255) / std::max(1u, w));
                img[idx + 1] = static_cast<std::uint8_t>((y * 255) / std::max(1u, h));
                img[idx + 2] = static_cast<std::uint8_t>(((x / 16 + y / 16) % 2) ? 220 : 35);
            } else {
                img[idx + 0] = static_cast<std::uint8_t>(255 - (y * 255) / std::max(1u, h));
                img[idx + 1] = static_cast<std::uint8_t>(((x / 8) ^ (y / 8)) & 1 ? 240 : 15);
                img[idx + 2] = static_cast<std::uint8_t>((x * 255) / std::max(1u, w));
            }
        }
    }
    return img;
}

ByteOutputs AllocOutputs(const ModelMeta& m) {
    ByteOutputs outs(m.io_num.n_output);
    for (std::uint32_t i = 0; i < m.io_num.n_output; ++i) {
        outs[i].resize(m.output_attrs[i].size);
    }
    return outs;
}

bool OutputsEqual(const ByteOutputs& a, const ByteOutputs& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) {
            return false;
        }
        if (!a[i].empty() && std::memcmp(a[i].data(), b[i].data(), a[i].size()) != 0) {
            return false;
        }
    }
    return true;
}

std::uint64_t HashOutputs(const ByteOutputs& outs) {
    std::uint64_t h = 14695981039346656037ULL;
    for (const auto& v : outs) {
        for (std::uint8_t x : v) {
            h = (h ^ x) * 1099511628211ULL;
        }
    }
    return h;
}

int RunHostOnce(
    rknn_context ctx,
    const ModelMeta& m,
    const std::vector<std::uint8_t>& rgb,
    ByteOutputs& outs,
    double& elapsed_ms
) {
    rknn_input in{};
    in.index = 0;
    in.buf = const_cast<std::uint8_t*>(rgb.data());
    in.size = static_cast<std::uint32_t>(rgb.size());
    in.pass_through = 0;
    in.type = RKNN_TENSOR_UINT8;
    in.fmt = RKNN_TENSOR_NHWC;

    int rc = rknn_inputs_set(ctx, 1, &in);
    if (rc != RKNN_SUCC) {
        return rc;
    }
    const auto t0 = std::chrono::steady_clock::now();
    rc = rknn_run(ctx, nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (rc != RKNN_SUCC) {
        return rc;
    }

    std::vector<rknn_output> ro(m.io_num.n_output);
    for (std::uint32_t i = 0; i < m.io_num.n_output; ++i) {
        ro[i].want_float = 0;
        ro[i].is_prealloc = 1;
        ro[i].index = i;
        ro[i].buf = outs[i].data();
        ro[i].size = static_cast<std::uint32_t>(outs[i].size());
    }
    rc = rknn_outputs_get(ctx, m.io_num.n_output, ro.data(), nullptr);
    if (rc != RKNN_SUCC) {
        return rc;
    }
    return rknn_outputs_release(ctx, m.io_num.n_output, ro.data());
}

int RunBoundDmaOnce(rknn_context ctx, const ModelMeta& m, ByteOutputs& outs, double& elapsed_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    int rc = rknn_run(ctx, nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (rc != RKNN_SUCC) {
        return rc;
    }
    std::vector<rknn_output> ro(m.io_num.n_output);
    for (std::uint32_t i = 0; i < m.io_num.n_output; ++i) {
        ro[i].want_float = 0;
        ro[i].is_prealloc = 1;
        ro[i].index = i;
        ro[i].buf = outs[i].data();
        ro[i].size = static_cast<std::uint32_t>(outs[i].size());
    }
    rc = rknn_outputs_get(ctx, m.io_num.n_output, ro.data(), nullptr);
    if (rc != RKNN_SUCC) {
        return rc;
    }
    return rknn_outputs_release(ctx, m.io_num.n_output, ro.data());
}

void BindDmaInput(rknn_context ctx, const ModelMeta& m, const DmaBuf& dma, ScopedRknnMem& out_mem) {
    out_mem.Reset();
    rknn_tensor_mem* mem = rknn_create_mem_from_fd(
        ctx, dma.Fd(), const_cast<void*>(dma.Data()), static_cast<std::uint32_t>(dma.SizeBytes()), 0
    );
    if (!mem) {
        throw std::runtime_error("rknn_create_mem_from_fd returned nullptr");
    }
    out_mem.ctx = ctx;
    out_mem.mem = mem;
    rknn_tensor_attr attr = m.input_attr;
    attr.type = RKNN_TENSOR_UINT8;
    attr.fmt = RKNN_TENSOR_NHWC;
    attr.pass_through = 0;
    CheckRknn(rknn_set_io_mem(ctx, mem, &attr), "rknn_set_io_mem");
}

std::uint64_t ReadVmRssKib() {
    ProcessSample s;
    CheckStatus(ProcessProbe::CollectSelf(s), "ProcessProbe::CollectSelf");
    return s.vm_rss_kib;
}

// =========================================================================
// Fact 1: Memory comparison (fork-isolated per mode)
// =========================================================================
enum class MemMode { Single,
                     DupContext,
                     ShareWeight,
                     DualInit };

struct MemResult {
    int ok = 0;
    int rc = 0;
    std::uint64_t rss_base_kib = 0;
    std::uint64_t rss_after_c0_kib = 0;
    std::uint64_t rss_after_c1_kib = 0;
    std::uint64_t rss_after_run_kib = 0;
    std::uint64_t c0_weight = 0;
    std::uint64_t c0_internal = 0;
    std::uint64_t c0_dma = 0;
    std::uint64_t c1_weight = 0;
    std::uint64_t c1_internal = 0;
    std::uint64_t c1_dma = 0;
    double init_c0_ms = 0.0;
    double init_c1_ms = 0.0;
    int signal_num = 0;
    char err[160]{};
};

const char* MemModeName(MemMode m) {
    switch (m) {
    case MemMode::Single:
        return "single      ";
    case MemMode::DupContext:
        return "dup_context ";
    case MemMode::ShareWeight:
        return "share_weight";
    case MemMode::DualInit:
        return "dual_init   ";
    }
    return "unknown";
}

MemResult RunMemProbeChild(const ModelTarget& target, MemMode mode) {
    void* shared = mmap(nullptr, sizeof(MemResult), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shared == MAP_FAILED) {
        throw std::runtime_error("mmap shared failed");
    }
    auto* res = new (shared) MemResult();
    std::cout.flush();
    std::cerr.flush();

    pid_t pid = fork();
    if (pid < 0) {
        munmap(shared, sizeof(MemResult));
        throw std::runtime_error("fork failed");
    }
    if (pid == 0) {
        try {
            malloc_trim(0);
            res->rss_base_kib = ReadVmRssKib();

            std::vector<std::uint8_t> model = ReadFileBytes(target.path);
            ScopedRknnCtx c0;
            ScopedRknnCtx c1;

            auto t0 = std::chrono::steady_clock::now();
            res->rc = rknn_init(&c0.ctx, model.data(), static_cast<std::uint32_t>(model.size()), 0, nullptr);
            auto t1 = std::chrono::steady_clock::now();
            res->init_c0_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (res->rc != RKNN_SUCC) {
                std::snprintf(res->err, sizeof(res->err), "rknn_init(c0) rc=%d", res->rc);
                _exit(1);
            }

            if (mode == MemMode::Single) {
                model.clear();
                model.shrink_to_fit();
                malloc_trim(0);
                res->rss_after_c0_kib = ReadVmRssKib();
                res->rss_after_c1_kib = res->rss_after_c0_kib;
            } else if (mode == MemMode::DupContext) {
                model.clear();
                model.shrink_to_fit();
                malloc_trim(0);
                res->rss_after_c0_kib = ReadVmRssKib();

                auto t2 = std::chrono::steady_clock::now();
                res->rc = rknn_dup_context(&c0.ctx, &c1.ctx);
                auto t3 = std::chrono::steady_clock::now();
                res->init_c1_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
                if (res->rc != RKNN_SUCC) {
                    std::snprintf(res->err, sizeof(res->err), "rknn_dup_context rc=%d", res->rc);
                    _exit(1);
                }
                malloc_trim(0);
                res->rss_after_c1_kib = ReadVmRssKib();
            } else if (mode == MemMode::ShareWeight) {
                res->rss_after_c0_kib = ReadVmRssKib();
                rknn_init_extend ext{};
                ext.ctx = c0.ctx;
                auto t2 = std::chrono::steady_clock::now();
                res->rc = rknn_init(
                    &c1.ctx, model.data(), static_cast<std::uint32_t>(model.size()), RKNN_FLAG_SHARE_WEIGHT_MEM, &ext
                );
                auto t3 = std::chrono::steady_clock::now();
                res->init_c1_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
                model.clear();
                model.shrink_to_fit();
                malloc_trim(0);
                if (res->rc != RKNN_SUCC) {
                    std::snprintf(res->err, sizeof(res->err), "rknn_init(SHARE_WEIGHT) rc=%d", res->rc);
                    _exit(1);
                }
                res->rss_after_c1_kib = ReadVmRssKib();
            } else { // DualInit
                res->rss_after_c0_kib = ReadVmRssKib();
                auto t2 = std::chrono::steady_clock::now();
                res->rc = rknn_init(&c1.ctx, model.data(), static_cast<std::uint32_t>(model.size()), 0, nullptr);
                auto t3 = std::chrono::steady_clock::now();
                res->init_c1_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
                model.clear();
                model.shrink_to_fit();
                malloc_trim(0);
                if (res->rc != RKNN_SUCC) {
                    std::snprintf(res->err, sizeof(res->err), "rknn_init(c1) rc=%d", res->rc);
                    _exit(1);
                }
                res->rss_after_c1_kib = ReadVmRssKib();
            }

            rknn_mem_size ms0{};
            if (rknn_query(c0.ctx, RKNN_QUERY_MEM_SIZE, &ms0, sizeof(ms0)) == RKNN_SUCC) {
                res->c0_weight = ms0.total_weight_size;
                res->c0_internal = ms0.total_internal_size;
                res->c0_dma = ms0.total_dma_allocated_size;
            }
            if (c1.ctx != 0) {
                rknn_mem_size ms1{};
                if (rknn_query(c1.ctx, RKNN_QUERY_MEM_SIZE, &ms1, sizeof(ms1)) == RKNN_SUCC) {
                    res->c1_weight = ms1.total_weight_size;
                    res->c1_internal = ms1.total_internal_size;
                    res->c1_dma = ms1.total_dma_allocated_size;
                }
            }

            // Single sequential inference on c0 (and c1 if present) to measure post-run RSS
            ModelMeta meta = QueryMeta(c0.ctx);
            auto img = MakeSyntheticRgb(meta.width, meta.height, 0);
            auto out0 = AllocOutputs(meta);
            double ms = 0.0;
            res->rc = RunHostOnce(c0.ctx, meta, img, out0, ms);
            if (res->rc != RKNN_SUCC) {
                std::snprintf(res->err, sizeof(res->err), "run(c0) rc=%d", res->rc);
                _exit(1);
            }
            if (c1.ctx != 0) {
                auto out1 = AllocOutputs(meta);
                res->rc = RunHostOnce(c1.ctx, meta, img, out1, ms);
                if (res->rc != RKNN_SUCC) {
                    std::snprintf(res->err, sizeof(res->err), "run(c1) rc=%d", res->rc);
                    _exit(1);
                }
                if (!OutputsEqual(out0, out1)) {
                    std::snprintf(res->err, sizeof(res->err), "c0 vs c1 sequential output mismatch");
                    _exit(1);
                }
            }
            malloc_trim(0);
            res->rss_after_run_kib = ReadVmRssKib();
            res->ok = 1;
            // Important: destroy c1 before c0!
            c1.Reset();
            c0.Reset();
            _exit(0);
        } catch (const std::exception& e) {
            std::snprintf(res->err, sizeof(res->err), "%s", e.what());
            _exit(1);
        }
    }

    int status = 0;
    waitpid(pid, &status, 0);
    MemResult copy = *res;
    if (WIFSIGNALED(status)) {
        copy.ok = 0;
        copy.signal_num = WTERMSIG(status);
    }
    munmap(shared, sizeof(MemResult));
    return copy;
}

void RunFactMem(const std::vector<ModelTarget>& targets) {
    std::cout << "=== [Fact 1] Memory & Init Comparison (fork-isolated, sequential run) ===\n";
    for (const auto& t : targets) {
        std::cout << "\nModel: " << t.name << " (" << t.path << ")\n";
        MemResult r_single = RunMemProbeChild(t, MemMode::Single);
        MemResult r_dup = RunMemProbeChild(t, MemMode::DupContext);
        MemResult r_share = RunMemProbeChild(t, MemMode::ShareWeight);
        MemResult r_dual = RunMemProbeChild(t, MemMode::DualInit);

        auto print_one = [](MemMode mode, const MemResult& r) {
            std::cout << "  " << MemModeName(mode) << " | ";
            if (!r.ok) {
                std::cout << "FAILED (rc=" << r.rc << ", sig=" << r.signal_num << ", err=" << r.err << ")\n";
                return;
            }
            const auto d_init = static_cast<std::int64_t>(r.rss_after_c1_kib) - static_cast<std::int64_t>(r.rss_base_kib);
            const auto d_run = static_cast<std::int64_t>(r.rss_after_run_kib) - static_cast<std::int64_t>(r.rss_base_kib);
            std::cout << "OK | init_ms=(" << std::fixed << std::setprecision(2) << r.init_c0_ms << "/" << r.init_c1_ms
                      << ") | VmRSS_delta(post_init/post_run)=(" << d_init << "/" << d_run << ") KiB"
                      << " | c0(w=" << r.c0_weight << ",int=" << r.c0_internal << ",dma=" << r.c0_dma << ")"
                      << " c1(w=" << r.c1_weight << ",int=" << r.c1_internal << ",dma=" << r.c1_dma << ")\n";
        };
        print_one(MemMode::Single, r_single);
        print_one(MemMode::DupContext, r_dup);
        print_one(MemMode::ShareWeight, r_share);
        print_one(MemMode::DualInit, r_dual);

        if (r_dup.ok && r_dual.ok) {
            const auto dup_d = static_cast<std::int64_t>(r_dup.rss_after_run_kib) - static_cast<std::int64_t>(r_dup.rss_base_kib);
            const auto dual_d = static_cast<std::int64_t>(r_dual.rss_after_run_kib) - static_cast<std::int64_t>(r_dual.rss_base_kib);
            std::cout << "  => dup vs dual_init: VmRSS_saved(post_run)=" << (dual_d - dup_d) << " KiB ("
                      << std::fixed << std::setprecision(2) << (static_cast<double>(dual_d - dup_d) / 1024.0)
                      << " MiB), DMA_sum(dup=" << (r_dup.c0_dma + r_dup.c1_dma)
                      << " vs dual=" << (r_dual.c0_dma + r_dual.c1_dma) << " B)\n";
        }
        if (r_share.ok && r_dual.ok) {
            const auto share_d = static_cast<std::int64_t>(r_share.rss_after_run_kib) - static_cast<std::int64_t>(r_share.rss_base_kib);
            const auto dual_d = static_cast<std::int64_t>(r_dual.rss_after_run_kib) - static_cast<std::int64_t>(r_dual.rss_base_kib);
            std::cout << "  => share_weight vs dual_init: VmRSS_saved(post_run)=" << (dual_d - share_d) << " KiB ("
                      << std::fixed << std::setprecision(2) << (static_cast<double>(dual_d - share_d) / 1024.0)
                      << " MiB), DMA_sum(share=" << (r_share.c0_dma + r_share.c1_dma)
                      << " vs dual=" << (r_dual.c0_dma + r_dual.c1_dma) << " B)\n";
        }
    }
}

// =========================================================================
// Sanity: Single-threaded sequential CORE_0, CORE_1, CORE_0_1
// =========================================================================
void RunFactSingleCore(const std::vector<ModelTarget>& targets, int iters) {
    std::cout << "=== [Sanity] Single-Threaded CORE_0 / CORE_1 / CORE_0_1 (fail-fast) ===\n";
    const struct {
        const char* name;
        rknn_core_mask mask;
    } masks[] = {
        { "CORE_0  ", RKNN_NPU_CORE_0 },
        { "CORE_1  ", RKNN_NPU_CORE_1 },
        { "CORE_0_1", RKNN_NPU_CORE_0_1 },
    };

    for (const auto& t : targets) {
        std::cout << "\nModel: " << t.name << "\n";
        auto model = ReadFileBytes(t.path);
        ByteOutputs ref_out;
        bool has_ref = false;

        for (const auto& cm : masks) {
            ScopedRknnCtx ctx;
            CheckRknn(
                rknn_init(&ctx.ctx, model.data(), static_cast<std::uint32_t>(model.size()), 0, nullptr),
                "rknn_init"
            );
            int mrc = rknn_set_core_mask(ctx.ctx, cm.mask);
            if (mrc != RKNN_SUCC) {
                std::cout << "  " << cm.name << " | set_core_mask FAILED rc=" << mrc << "\n";
                continue;
            }
            ModelMeta meta = QueryMeta(ctx.ctx);
            auto img = MakeSyntheticRgb(meta.width, meta.height, 0);
            auto out = AllocOutputs(meta);

            // Warmup 1
            double ms = 0.0;
            int rc = RunHostOnce(ctx.ctx, meta, img, out, ms);
            if (rc != RKNN_SUCC || ms > kFailFastTimeoutMs) {
                std::cout << "  " << cm.name << " | FAIL-FAST on warmup rc=" << rc << " elapsed_ms=" << ms << "\n";
                return;
            }
            if (!has_ref) {
                ref_out = out;
                has_ref = true;
            }

            double sum_ms = 0.0;
            int mismatches = 0;
            for (int i = 0; i < iters; ++i) {
                rc = RunHostOnce(ctx.ctx, meta, img, out, ms);
                if (rc != RKNN_SUCC || ms > kFailFastTimeoutMs) {
                    std::cout << "  " << cm.name << " | FAIL-FAST on iter=" << i << " rc=" << rc
                              << " elapsed_ms=" << ms << "\n";
                    return;
                }
                sum_ms += ms;
                if (!OutputsEqual(out, ref_out)) {
                    ++mismatches;
                }
            }
            const double mean_ms = sum_ms / std::max(1, iters);
            std::cout << "  " << cm.name << " | OK | iters=" << iters << " mean=" << std::fixed
                      << std::setprecision(2) << mean_ms << " ms (" << (1000.0 / mean_ms) << " FPS)"
                      << " | exact_vs_core0=" << (mismatches == 0 ? "YES" : "NO")
                      << " | hash=" << std::hex << HashOutputs(out) << std::dec << "\n";
        }
    }
}

// =========================================================================
// Fact 2: Dual-thread concurrent CORE_0 + CORE_1 (fail-fast!)
// =========================================================================
enum class ConcurMode { DualInit,
                        DupProperOrder,
                        ShareWeight };

const char* ConcurModeName(ConcurMode m) {
    switch (m) {
    case ConcurMode::DualInit:
        return "dual_init";
    case ConcurMode::DupProperOrder:
        return "dup_context(init->dup)";
    case ConcurMode::ShareWeight:
        return "share_weight";
    }
    return "unknown";
}

void RunFactConcur(const std::vector<ModelTarget>& targets, ConcurMode mode, int iters) {
    std::cout << "=== [Fact 2] Dual-Thread Concurrent CORE_0 + CORE_1 | mode=" << ConcurModeName(mode)
              << " | iters=" << iters << "/thread (STRICT FAIL-FAST) ===\n";

    for (const auto& t : targets) {
        std::cout << "\nModel: " << t.name << "\n";
        auto model = ReadFileBytes(t.path);

        // Step A: Compute golden refA & refB AND 1T CORE_0 baseline in a SEPARATE temp context,
        // then destroy it BEFORE creating ctx0/ctx1 so dup_context sees a 100% untouched primary!
        ModelMeta meta;
        std::vector<std::uint8_t> imgA;
        std::vector<std::uint8_t> imgB;
        ByteOutputs refA;
        ByteOutputs refB;
        double single_mean_ms = 0.0;
        {
            ScopedRknnCtx tmp;
            CheckRknn(
                rknn_init(&tmp.ctx, model.data(), static_cast<std::uint32_t>(model.size()), 0, nullptr),
                "temp rknn_init"
            );
            CheckRknn(rknn_set_core_mask(tmp.ctx, RKNN_NPU_CORE_0), "temp set_core_mask(0)");
            meta = QueryMeta(tmp.ctx);
            imgA = MakeSyntheticRgb(meta.width, meta.height, 0);
            imgB = MakeSyntheticRgb(meta.width, meta.height, 1);
            refA = AllocOutputs(meta);
            refB = AllocOutputs(meta);

            double ms = 0.0;
            CheckRknn(RunHostOnce(tmp.ctx, meta, imgA, refA, ms), "refA run");
            CheckRknn(RunHostOnce(tmp.ctx, meta, imgB, refB, ms), "refB run");
            if (OutputsEqual(refA, refB)) {
                throw std::runtime_error("refA == refB; cannot detect cross-talk");
            }
            const int base_iters = std::min(iters, 20);
            double sum_ms = 0.0;
            auto tmp_out = AllocOutputs(meta);
            for (int i = 0; i < base_iters; ++i) {
                int rc = RunHostOnce(tmp.ctx, meta, (i % 2 == 0) ? imgA : imgB, tmp_out, ms);
                if (rc != RKNN_SUCC || ms > kFailFastTimeoutMs) {
                    std::cout << "  1T baseline FAIL-FAST rc=" << rc << " ms=" << ms << "\n";
                    return;
                }
                sum_ms += ms;
            }
            single_mean_ms = sum_ms / std::max(1, base_iters);
        }

        // Step B: Create ctx0 & ctx1 in the cleanest possible order
        ScopedRknnCtx c0;
        ScopedRknnCtx c1;
        CheckRknn(
            rknn_init(&c0.ctx, model.data(), static_cast<std::uint32_t>(model.size()), 0, nullptr),
            "rknn_init(c0)"
        );
        if (mode == ConcurMode::DupProperOrder) {
            // CRITICAL: Call rknn_dup_context IMMEDIATELY after rknn_init, BEFORE any query/mask/run!
            int rc = rknn_dup_context(&c0.ctx, &c1.ctx);
            if (rc != RKNN_SUCC) {
                std::cout << "  rknn_dup_context FAILED rc=" << rc << "\n";
                continue;
            }
        } else if (mode == ConcurMode::ShareWeight) {
            rknn_init_extend ext{};
            ext.ctx = c0.ctx;
            int rc = rknn_init(
                &c1.ctx, model.data(), static_cast<std::uint32_t>(model.size()), RKNN_FLAG_SHARE_WEIGHT_MEM, &ext
            );
            if (rc != RKNN_SUCC) {
                std::cout << "  rknn_init(SHARE_WEIGHT) FAILED rc=" << rc << "\n";
                continue;
            }
        } else {
            int rc = rknn_init(&c1.ctx, model.data(), static_cast<std::uint32_t>(model.size()), 0, nullptr);
            if (rc != RKNN_SUCC) {
                std::cout << "  rknn_init(c1) FAILED rc=" << rc << "\n";
                continue;
            }
        }

        CheckRknn(rknn_set_core_mask(c0.ctx, RKNN_NPU_CORE_0), "set_core_mask(c0, CORE_0)");
        CheckRknn(rknn_set_core_mask(c1.ctx, RKNN_NPU_CORE_1), "set_core_mask(c1, CORE_1)");

        // Step C: Barrier-synchronized 2-thread concurrent execution with strict fail-fast
        std::mutex mu;
        std::condition_variable cv;
        int ready = 0;
        bool go = false;
        std::atomic<bool> stop{ false };
        std::atomic<int> rc_errors{ 0 };
        std::atomic<int> mismatches{ 0 };
        std::atomic<int> completed{ 0 };
        double t0_sum_ms = 0.0;
        double t1_sum_ms = 0.0;
        int t0_done = 0;
        int t1_done = 0;
        int t0_last_rc = 0;
        int t1_last_rc = 0;

        auto worker = [&](rknn_context ctx,
                          const std::vector<std::uint8_t>& img,
                          const ByteOutputs& expected,
                          double& sum_ms,
                          int& done_cnt,
                          int& last_rc) {
            auto out = AllocOutputs(meta);
            {
                std::unique_lock<std::mutex> lk(mu);
                ++ready;
                cv.notify_all();
                cv.wait(lk, [&] {
                    return go;
                });
            }
            for (int i = 0; i < iters; ++i) {
                if (stop.load(std::memory_order_acquire)) {
                    break;
                }
                double ms = 0.0;
                int rc = RunHostOnce(ctx, meta, img, out, ms);
                if (rc != RKNN_SUCC || ms > kFailFastTimeoutMs) {
                    last_rc = (rc != RKNN_SUCC) ? rc : -999;
                    rc_errors.fetch_add(1, std::memory_order_relaxed);
                    stop.store(true, std::memory_order_release);
                    break;
                }
                sum_ms += ms;
                ++done_cnt;
                completed.fetch_add(1, std::memory_order_relaxed);
                if (!OutputsEqual(out, expected)) {
                    mismatches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        };

        std::thread th0(worker, c0.ctx, std::cref(imgA), std::cref(refA), std::ref(t0_sum_ms), std::ref(t0_done), std::ref(t0_last_rc));
        std::thread th1(worker, c1.ctx, std::cref(imgB), std::cref(refB), std::ref(t1_sum_ms), std::ref(t1_done), std::ref(t1_last_rc));

        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] {
                return ready == 2;
            });
            go = true;
        }
        const auto wall0 = std::chrono::steady_clock::now();
        cv.notify_all();
        th0.join();
        th1.join();
        const auto wall1 = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count();

        // Always destroy c1 before c0
        c1.Reset();
        c0.Reset();

        const double fps_1t = 1000.0 / single_mean_ms;
        const double fps_2t = (completed.load() > 0 && wall_ms > 0.0) ? (1000.0 * completed.load() / wall_ms) : 0.0;
        const double speedup = (fps_1t > 0.0) ? (fps_2t / fps_1t) : 0.0;

        std::cout << "  Result: " << (rc_errors.load() == 0 && mismatches.load() == 0 ? "PASS" : "FAIL")
                  << " | completed=" << completed.load() << "/" << (2 * iters)
                  << " (t0=" << t0_done << ", t1=" << t1_done << ")"
                  << " | rc_errors=" << rc_errors.load() << " (t0_rc=" << t0_last_rc << ", t1_rc=" << t1_last_rc << ")"
                  << " | mismatches=" << mismatches.load()
                  << " | 1T=" << std::fixed << std::setprecision(2) << single_mean_ms << " ms (" << fps_1t << " FPS)"
                  << " | 2T_wall=" << wall_ms << " ms (" << fps_2t << " FPS, speedup=" << speedup << "x)\n";

        if (rc_errors.load() > 0) {
            std::cout << "  [FAIL-FAST] Aborting remaining models immediately to protect rknpu kernel driver!\n";
            return;
        }
    }
}

// =========================================================================
// Fact 3: DMA-BUF zero-copy + want_float=0 byte-exactness
// =========================================================================
void RunFactDma(const std::vector<ModelTarget>& targets, ConcurMode mode, int iters) {
    std::cout << "=== [Fact 3] DMA-BUF Zero-Copy (rknn_create_mem_from_fd + set_io_mem + want_float=0) | mode="
              << ConcurModeName(mode) << " ===\n";

    DmaBufAllocator heap;
    CheckStatus(DmaBufAllocator::Open(heap), "DmaBufAllocator::Open");

    for (const auto& t : targets) {
        std::cout << "\nModel: " << t.name << "\n";
        auto model = ReadFileBytes(t.path);

        // Compute host refA & refB in temporary context
        ModelMeta meta;
        std::vector<std::uint8_t> imgA;
        std::vector<std::uint8_t> imgB;
        ByteOutputs refA;
        ByteOutputs refB;
        {
            ScopedRknnCtx tmp;
            CheckRknn(rknn_init(&tmp.ctx, model.data(), static_cast<std::uint32_t>(model.size()), 0, nullptr), "ref init");
            meta = QueryMeta(tmp.ctx);
            imgA = MakeSyntheticRgb(meta.width, meta.height, 0);
            imgB = MakeSyntheticRgb(meta.width, meta.height, 1);
            refA = AllocOutputs(meta);
            refB = AllocOutputs(meta);
            double ms = 0.0;
            CheckRknn(RunHostOnce(tmp.ctx, meta, imgA, refA, ms), "refA");
            CheckRknn(RunHostOnce(tmp.ctx, meta, imgB, refB, ms), "refB");
        }

        const std::size_t dma_bytes = std::max<std::size_t>(meta.native_nhwc_input.size_with_stride, meta.input_attr.n_elems);
        DmaBuf dmaA;
        DmaBuf dmaB;
        CheckStatus(heap.Allocate(dma_bytes, dmaA, true), "alloc dmaA");
        CheckStatus(heap.Allocate(dma_bytes, dmaB, true), "alloc dmaB");
        CheckStatus(dmaA.SyncStart(DmaBufSyncMode::Write), "syncA start");
        std::memcpy(dmaA.Data(), imgA.data(), imgA.size());
        CheckStatus(dmaA.SyncEnd(DmaBufSyncMode::Write), "syncA end");
        CheckStatus(dmaB.SyncStart(DmaBufSyncMode::Write), "syncB start");
        std::memcpy(dmaB.Data(), imgB.data(), imgB.size());
        CheckStatus(dmaB.SyncEnd(DmaBufSyncMode::Write), "syncB end");

        ScopedRknnCtx c0;
        ScopedRknnCtx c1;
        CheckRknn(rknn_init(&c0.ctx, model.data(), static_cast<std::uint32_t>(model.size()), 0, nullptr), "init c0");
        if (mode == ConcurMode::DupProperOrder) {
            CheckRknn(rknn_dup_context(&c0.ctx, &c1.ctx), "dup c1");
        } else if (mode == ConcurMode::ShareWeight) {
            rknn_init_extend ext{};
            ext.ctx = c0.ctx;
            CheckRknn(
                rknn_init(&c1.ctx, model.data(), static_cast<std::uint32_t>(model.size()), RKNN_FLAG_SHARE_WEIGHT_MEM, &ext),
                "share_weight c1"
            );
        } else {
            CheckRknn(rknn_init(&c1.ctx, model.data(), static_cast<std::uint32_t>(model.size()), 0, nullptr), "init c1");
        }
        CheckRknn(rknn_set_core_mask(c0.ctx, RKNN_NPU_CORE_0), "mask c0");
        CheckRknn(rknn_set_core_mask(c1.ctx, RKNN_NPU_CORE_1), "mask c1");

        // 1) Sequential check on c1: bind A, run, rebind B, run
        ScopedRknnMem m0;
        ScopedRknnMem m1;
        BindDmaInput(c1.ctx, meta, dmaA, m1);
        auto out_seq = AllocOutputs(meta);
        double ms = 0.0;
        int rc = RunBoundDmaOnce(c1.ctx, meta, out_seq, ms);
        if (rc != RKNN_SUCC || ms > kFailFastTimeoutMs) {
            std::cout << "  Sequential c1 DMA A FAIL-FAST rc=" << rc << " ms=" << ms << "\n";
            return;
        }
        const bool seq_a_ok = OutputsEqual(out_seq, refA);

        BindDmaInput(c1.ctx, meta, dmaB, m1);
        rc = RunBoundDmaOnce(c1.ctx, meta, out_seq, ms);
        if (rc != RKNN_SUCC || ms > kFailFastTimeoutMs) {
            std::cout << "  Sequential c1 DMA B rebind FAIL-FAST rc=" << rc << " ms=" << ms << "\n";
            return;
        }
        const bool seq_b_ok = OutputsEqual(out_seq, refB);
        std::cout << "  Sequential c1 DMA: bind_A_exact=" << (seq_a_ok ? "YES" : "NO")
                  << " | rebind_B_exact=" << (seq_b_ok ? "YES" : "NO") << "\n";

        // 2) Concurrent 2T DMA zero-copy (c0->dmaA on CORE_0, c1->dmaB on CORE_1)
        BindDmaInput(c0.ctx, meta, dmaA, m0);
        // c1 is already bound to dmaB
        std::mutex mu;
        std::condition_variable cv;
        int ready = 0;
        bool go = false;
        std::atomic<bool> stop{ false };
        std::atomic<int> rc_errors{ 0 };
        std::atomic<int> mismatches{ 0 };
        std::atomic<int> completed{ 0 };

        auto worker = [&](rknn_context ctx, const ByteOutputs& expected) {
            auto out = AllocOutputs(meta);
            {
                std::unique_lock<std::mutex> lk(mu);
                ++ready;
                cv.notify_all();
                cv.wait(lk, [&] {
                    return go;
                });
            }
            for (int i = 0; i < iters; ++i) {
                if (stop.load(std::memory_order_acquire)) {
                    break;
                }
                double ems = 0.0;
                int wrc = RunBoundDmaOnce(ctx, meta, out, ems);
                if (wrc != RKNN_SUCC || ems > kFailFastTimeoutMs) {
                    rc_errors.fetch_add(1, std::memory_order_relaxed);
                    stop.store(true, std::memory_order_release);
                    break;
                }
                completed.fetch_add(1, std::memory_order_relaxed);
                if (!OutputsEqual(out, expected)) {
                    mismatches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        };

        std::thread th0(worker, c0.ctx, std::cref(refA));
        std::thread th1(worker, c1.ctx, std::cref(refB));
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] {
                return ready == 2;
            });
            go = true;
        }
        const auto w0 = std::chrono::steady_clock::now();
        cv.notify_all();
        th0.join();
        th1.join();
        const auto w1 = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();

        m1.Reset();
        m0.Reset();
        c1.Reset();
        c0.Reset();

        const bool fd_ok = (::fcntl(dmaA.Fd(), F_GETFD) >= 0) && (::fcntl(dmaB.Fd(), F_GETFD) >= 0);
        const double fps_2t = (completed.load() > 0 && wall_ms > 0.0) ? (1000.0 * completed.load() / wall_ms) : 0.0;
        std::cout << "  Concurrent 2T DMA: " << (rc_errors.load() == 0 && mismatches.load() == 0 ? "PASS" : "FAIL")
                  << " | completed=" << completed.load() << "/" << (2 * iters)
                  << " | rc_errors=" << rc_errors.load() << " | mismatches=" << mismatches.load()
                  << " | wall=" << std::fixed << std::setprecision(2) << wall_ms << " ms (" << fps_2t << " FPS)"
                  << " | external_fds_intact=" << (fd_ok ? "YES" : "NO") << "\n";
        if (rc_errors.load() > 0) {
            return;
        }
    }
}

// =========================================================================
// Fact 5: Dual-thread concurrent librga (1920x1080 NV12 DMA -> 640x640 RGB888 DMA)
// =========================================================================
bool RunRgaNv12ToRgbLetterbox(int src_fd, int dst_fd) {
    constexpr int kSrcW = 1920;
    constexpr int kSrcH = 1080;
    constexpr int kDstW = 640;
    constexpr int kDstH = 640;
    constexpr int kSrcBytes = kSrcW * kSrcH * 3 / 2;
    constexpr int kDstBytes = kDstW * kDstH * 3;

    ScopedRgaHandle h_src(importbuffer_fd(src_fd, kSrcBytes));
    if (!h_src.handle) {
        return false;
    }
    ScopedRgaHandle h_dst(importbuffer_fd(dst_fd, kDstBytes));
    if (!h_dst.handle) {
        return false;
    }

    auto src_buf = wrapbuffer_handle(h_src.handle, kSrcW, kSrcH, RK_FORMAT_YCbCr_420_SP, kSrcW, kSrcH);
    auto dst_buf = wrapbuffer_handle(h_dst.handle, kDstW, kDstH, RK_FORMAT_RGB_888);
    imsetColorSpace(&src_buf, IM_YUV_TO_RGB_BT601_LIMIT);

    const im_rect srect{ 0, 0, kSrcW, kSrcH };
    const im_rect drect{ 0, 140, 640, 360 };
    im_rect borders[2] = { { 0, 0, 640, 140 }, { 0, 500, 640, 140 } };
    const std::uint32_t gray = 0xff727272u;
    if (imfillArray(dst_buf, borders, 2, gray) != IM_STATUS_SUCCESS) {
        return false;
    }
    im_opt_t opt{};
    opt.interp = IM_INTERP(IM_INTERP_LINEAR, IM_INTERP_LINEAR);
    return improcess(src_buf, dst_buf, {}, srect, drect, {}, -1, nullptr, &opt, IM_SYNC) == IM_STATUS_SUCCESS;
}

void FillNv12Pattern(DmaBuf& dma, int pattern_id) {
    constexpr std::size_t kYSize = 1920 * 1080;
    constexpr std::size_t kUvSize = 1920 * 1080 / 2;
    CheckStatus(dma.SyncStart(DmaBufSyncMode::Write), "nv12 sync write start");
    auto* p = static_cast<std::uint8_t*>(dma.Data());
    for (std::size_t i = 0; i < kYSize; ++i) {
        p[i] = static_cast<std::uint8_t>(pattern_id == 0 ? ((i * 7 + i / 1920) & 0xff) : ((255 - (i * 3)) & 0xff));
    }
    for (std::size_t i = 0; i < kUvSize; ++i) {
        p[kYSize + i] = static_cast<std::uint8_t>(pattern_id == 0 ? (64 + (i % 128)) : (192 - (i % 128)));
    }
    CheckStatus(dma.SyncEnd(DmaBufSyncMode::Write), "nv12 sync write end");
}

std::vector<std::uint8_t> ReadBackDma(const DmaBuf& dma, std::size_t bytes) {
    std::vector<std::uint8_t> out(bytes);
    CheckStatus(dma.SyncStart(DmaBufSyncMode::Read), "dma sync read start");
    std::memcpy(out.data(), dma.Data(), bytes);
    CheckStatus(dma.SyncEnd(DmaBufSyncMode::Read), "dma sync read end");
    return out;
}

void RunFactRga(int iters) {
    std::cout << "=== [Fact 5] Dual-Thread Concurrent librga (1920x1080 NV12 DMA -> 640x640 RGB888 DMA) ===\n";
    constexpr std::size_t kSrcBytes = 1920 * 1080 * 3 / 2;
    constexpr std::size_t kDstBytes = 640 * 640 * 3;

    DmaBufAllocator heap;
    CheckStatus(DmaBufAllocator::Open(heap), "RGA open heap");

    DmaBuf srcA, srcB, dstA, dstB;
    CheckStatus(heap.Allocate(kSrcBytes, srcA, true), "alloc srcA");
    CheckStatus(heap.Allocate(kSrcBytes, srcB, true), "alloc srcB");
    CheckStatus(heap.Allocate(kDstBytes, dstA, true), "alloc dstA");
    CheckStatus(heap.Allocate(kDstBytes, dstB, true), "alloc dstB");
    FillNv12Pattern(srcA, 0);
    FillNv12Pattern(srcB, 1);

    // Golden single-threaded refs
    if (!RunRgaNv12ToRgbLetterbox(srcA.Fd(), dstA.Fd())) {
        throw std::runtime_error("RGA ref A failed");
    }
    auto refA = ReadBackDma(dstA, kDstBytes);
    if (!RunRgaNv12ToRgbLetterbox(srcB.Fd(), dstB.Fd())) {
        throw std::runtime_error("RGA ref B failed");
    }
    auto refB = ReadBackDma(dstB, kDstBytes);
    if (refA == refB) {
        throw std::runtime_error("RGA refA == refB");
    }

    // 1T throughput baseline
    for (int i = 0; i < 10; ++i) {
        if (!RunRgaNv12ToRgbLetterbox(srcA.Fd(), dstA.Fd())) {
            throw std::runtime_error("RGA 1T warmup failed");
        }
    }
    const auto s0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (!RunRgaNv12ToRgbLetterbox(srcA.Fd(), dstA.Fd())) {
            throw std::runtime_error("RGA 1T timed failed");
        }
    }
    const auto s1 = std::chrono::steady_clock::now();
    const double t1_wall_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    const double t1_mean_ms = t1_wall_ms / std::max(1, iters);
    const double t1_fps = 1000.0 / t1_mean_ms;

    // 2T throughput & correctness (distinct src FDs)
    auto run_2t = [&](const char* label, const DmaBuf& sA, const DmaBuf& sB, const std::vector<std::uint8_t>& eA, const std::vector<std::uint8_t>& eB, int n, bool check_bytes) {
        std::mutex mu;
        std::condition_variable cv;
        int ready = 0;
        bool go = false;
        std::atomic<int> errs{ 0 };
        std::atomic<int> mm{ 0 };

        auto worker = [&](const DmaBuf& s, DmaBuf& d, const std::vector<std::uint8_t>& exp) {
            {
                std::unique_lock<std::mutex> lk(mu);
                ++ready;
                cv.notify_all();
                cv.wait(lk, [&] {
                    return go;
                });
            }
            for (int i = 0; i < n; ++i) {
                if (!RunRgaNv12ToRgbLetterbox(s.Fd(), d.Fd())) {
                    errs.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                if (check_bytes) {
                    auto got = ReadBackDma(d, kDstBytes);
                    if (got != exp) {
                        mm.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        };

        std::thread th0(worker, std::cref(sA), std::ref(dstA), std::cref(eA));
        std::thread th1(worker, std::cref(sB), std::ref(dstB), std::cref(eB));
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] {
                return ready == 2;
            });
            go = true;
        }
        const auto w0 = std::chrono::steady_clock::now();
        cv.notify_all();
        th0.join();
        th1.join();
        const auto w1 = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
        const double fps_2t = (2.0 * n * 1000.0) / wall_ms;
        const double speedup = fps_2t / t1_fps;
        std::cout << "  " << label << " (" << n << "x2): errs=" << errs.load() << " mismatches=" << mm.load()
                  << " wall=" << std::fixed << std::setprecision(2) << wall_ms << " ms";
        if (!check_bytes) {
            std::cout << " | 2T_FPS=" << fps_2t << " (1T_FPS=" << t1_fps << ", speedup=" << speedup << "x -> "
                      << (speedup >= 1.35 ? "PARALLEL" : "SERIALIZED") << ")";
        }
        std::cout << "\n";
    };

    std::cout << "  1T baseline (" << iters << " iters): mean=" << std::fixed << std::setprecision(2) << t1_mean_ms
              << " ms (" << t1_fps << " FPS)\n";
    run_2t("Throughput (distinct src FDs)", srcA, srcB, refA, refB, iters, false);
    run_2t("Correctness (distinct src FDs)", srcA, srcB, refA, refB, std::min(iters, 50), true);
    run_2t("Correctness (shared src FD)  ", srcA, srcA, refA, refA, std::min(iters, 50), true);
}

// =========================================================================
// Fact 4: Destroy primary BEFORE using dup (explicit --allow-unsafe, fork-isolated)
// =========================================================================
void RunFactLifecycle(const ModelTarget& target, const std::string& lcase) {
    std::cout << "=== [Fact 4] Destroy primary BEFORE using dup (fork-isolated, case=" << lcase << ") ===\n";
    std::cout.flush();

    pid_t pid = fork();
    if (pid < 0) {
        throw std::runtime_error("fork failed");
    }
    if (pid == 0) {
        try {
            auto model = ReadFileBytes(target.path);
            rknn_context primary = 0;
            rknn_context dup = 0;
            CheckRknn(rknn_init(&primary, model.data(), static_cast<std::uint32_t>(model.size()), 0, nullptr), "init primary");
            CheckRknn(rknn_dup_context(&primary, &dup), "dup_context");
            ModelMeta meta = QueryMeta(dup);
            auto img = MakeSyntheticRgb(meta.width, meta.height, 0);
            auto ref = AllocOutputs(meta);
            double ms = 0.0;
            CheckRknn(RunHostOnce(dup, meta, img, ref, ms), "pre-destroy dup run");

            int drc = rknn_destroy(primary);
            std::cout << "  rknn_destroy(primary) rc=" << drc << "\n";

            rknn_input_output_num cnt{};
            int qrc = rknn_query(dup, RKNN_QUERY_IN_OUT_NUM, &cnt, sizeof(cnt));
            std::cout << "  post-destroy rknn_query(dup) rc=" << qrc << "\n";

            if (lcase == "host") {
                auto out = AllocOutputs(meta);
                int rrc = RunHostOnce(dup, meta, img, out, ms);
                std::cout << "  post-destroy host RunHostOnce(dup) rc=" << rrc << " ms=" << ms
                          << " exact=" << (rrc == RKNN_SUCC && OutputsEqual(out, ref) ? "YES" : "NO") << "\n";
            } else {
                std::cout << "  skipping post-destroy DMA test unless case==host\n";
            }
            int d2 = rknn_destroy(dup);
            std::cout << "  rknn_destroy(dup) rc=" << d2 << "\n";
            _exit(0);
        } catch (const std::exception& e) {
            std::cerr << "  [child exception] " << e.what() << "\n";
            _exit(1);
        }
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFSIGNALED(status)) {
        std::cout << "  Child CRASHED with signal=" << WTERMSIG(status) << "\n";
    } else {
        std::cout << "  Child exited with code=" << WEXITSTATUS(status) << "\n";
    }
}

void PrintUsage() {
    std::cout << "Usage: p3_probe --fact <name> [--model mobilenet|yolov8n|both] [--iters N] [--allow-unsafe]\n"
              << "  --fact mem                  Fact 1: single / dup / share_weight / dual_init VmRSS & DMA\n"
              << "  --fact single-core          Sanity: sequential CORE_0 / CORE_1 / CORE_0_1\n"
              << "  --fact rga                  Fact 5: 1T vs 2T concurrent librga (distinct & shared FD)\n"
              << "  --fact dual-init-concur     Fact 2: dual independent rknn_init CORE_0+CORE_1 concurrent\n"
              << "  --fact dup-concur           Fact 2: rknn_dup_context (init->dup order) CORE_0+CORE_1 concurrent\n"
              << "  --fact share-weight-concur  Fact 2: RKNN_FLAG_SHARE_WEIGHT_MEM CORE_0+CORE_1 concurrent\n"
              << "  --fact dma-dup              Fact 3: dup + DMA-BUF zero-copy + want_float=0\n"
              << "  --fact dma-dual             Fact 3: dual_init + DMA-BUF zero-copy + want_float=0\n"
              << "  --fact dma-share            Fact 3: share_weight + DMA-BUF zero-copy + want_float=0\n"
              << "  --fact lifecycle            Fact 4 (requires --allow-unsafe): destroy primary before dup\n";
}

} // namespace

int main(int argc, char** argv) try {
    std::cout << std::unitbuf;
    std::cerr << std::unitbuf;

    std::string fact;
    std::string model_sel = "both";
    int iters = 20;
    bool allow_unsafe = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--fact" && i + 1 < argc) {
            fact = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model_sel = argv[++i];
        } else if (arg == "--iters" && i + 1 < argc) {
            iters = std::stoi(argv[++i]);
        } else if (arg == "--allow-unsafe") {
            allow_unsafe = true;
        } else {
            PrintUsage();
            return 2;
        }
    }

    if (fact.empty()) {
        PrintUsage();
        return 2;
    }

    std::vector<ModelTarget> targets;
    if (model_sel == "mobilenet" || model_sel == "both") {
        targets.push_back({ "mobilenet_v1", kMobileNetPath });
    }
    if (model_sel == "yolov8n" || model_sel == "both") {
        targets.push_back({ "yolov8n", kYoloPath });
    }
    if (targets.empty()) {
        throw std::runtime_error("invalid --model value: " + model_sel);
    }

    if (fact == "mem") {
        RunFactMem(targets);
    } else if (fact == "single-core") {
        // 单核 NPU 推理测试
        RunFactSingleCore(targets, iters);
    } else if (fact == "rga") {
        // RGA 单独测试, 不依赖模型
        RunFactRga(iters);
    } else if (fact == "dual-init-concur") {
        // 并发推理测试: 独立初始化多个上下文
        RunFactConcur(targets, ConcurMode::DualInit, iters);
    } else if (fact == "dup-concur") {
        // 并发推理测试: 通过 dup 方式并发
        RunFactConcur(targets, ConcurMode::DupProperOrder, iters);
    } else if (fact == "share-weight-concur") {
        // 并发推理测试: 共享权重方式并发
        RunFactConcur(targets, ConcurMode::ShareWeight, iters);
    } else if (fact == "dma-dup") {
        RunFactDma(targets, ConcurMode::DupProperOrder, iters);
    } else if (fact == "dma-dual") {
        RunFactDma(targets, ConcurMode::DualInit, iters);
    } else if (fact == "dma-share") {
        RunFactDma(targets, ConcurMode::ShareWeight, iters);
    } else if (fact == "lifecycle") {
        if (!allow_unsafe) {
            std::cerr << "[REFUSED] --fact lifecycle requires --allow-unsafe\n";
            return 2;
        }
        RunFactLifecycle(targets.front(), "host");
    } else {
        PrintUsage();
        return 2;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "[ERROR] " << e.what() << "\n";
    return 1;
}
