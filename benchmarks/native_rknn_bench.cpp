/**
 * native_rknn_bench.cpp
 *
 * 零 EdgeFlow 依赖的纯净原生 RKNN C API 对照基准程序。
 * 仅直接调用 rknn_api.h / libjpeg / Linux procfs & sysfs，用于与 `edgeflow bench rknn`
 * 在完全一致的采样口径下做公平性能对照，量化：
 *   1. 模型加载分阶段耗时 (file_read / rknn_init / query_attr / set_core_mask)
 *   2. 单次推理 P50 / P95 / P99 / Mean / Min / Max 与墙钟吞吐 FPS
 *   3. 进程 CPU 使用率 (getrusage user/sys/total/pct)
 *   4. 进程物理内存 (VmRSS / VmHWM) 与 FD 泄漏差值
 *   5. NPU 频率 / 温度 / debugfs 实时使用率 (before / active / after)
 *   6. 连续长稳运行稳定性 (默认 10,000 次)
 */

#include "rknn_api.h"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <jpeglib.h>
#include <limits>
#include <locale>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;
using SteadyClock = std::chrono::steady_clock;

constexpr const char* kDefaultModelPath = "/usr/share/model/RK3576/mobilenet_v1.rknn";
constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitUsage = 2;

enum class OutputMode {
    View, // 原生裸调最佳实践: 直接读 rknn_output.buf, 不做额外堆分配与 memcpy
    Copy, // 同语义对照: 每帧按输出字节数分配并 memcpy 一份, 用于剥离拷贝开销与封装开销
};

struct CliOptions {
    std::string model_path = kDefaultModelPath;
    std::string input_path;
    std::string core_mask = "auto";
    std::size_t warmup_runs = 20;
    std::size_t timed_runs = 10000;
    OutputMode output_mode = OutputMode::View;
    bool want_float = true;
    std::string output_path;
};

struct ProcessSample {
    std::uint64_t vm_rss_kib = 0;
    std::uint64_t vm_hwm_kib = 0;
    std::size_t open_fds = 0;
    double cpu_user_ms = 0.0;
    double cpu_sys_ms = 0.0;
};

struct ProcessDelta {
    std::int64_t vm_rss_delta_kib = 0;
    std::uint64_t peak_vm_hwm_kib = 0;
    std::int64_t open_fds_delta = 0;
    double cpu_user_ms = 0.0;
    double cpu_sys_ms = 0.0;
    double cpu_total_ms = 0.0;
    double cpu_usage_pct = 0.0;
};

struct HardwareSnapshot {
    std::optional<double> npu_frequency_mhz;
    std::optional<double> npu_temperature_c;
    std::optional<double> soc_temperature_c;
    std::optional<double> npu_load_pct;
};

struct LoadBreakdown {
    double file_read_ms = 0.0;
    double rknn_init_ms = 0.0;
    double query_attr_ms = 0.0;
    double set_core_mask_ms = 0.0;
    double total_load_ms = 0.0;
};

struct LatencyStats {
    std::size_t count = 0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double throughput_fps = 0.0;
};

struct RgbImage {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint8_t> data;
};

double DurationMs(SteadyClock::time_point start, SteadyClock::time_point end) {
    return std::chrono::duration<double, std::milli>{ end - start }.count();
}

template <std::size_t N>
std::string BoundedCString(const char (&bytes)[N]) {
    const char* end = std::find(bytes, bytes + N, '\0');
    return std::string(bytes, end);
}

std::string JsonQuote(std::string_view value) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(value.size() + 2);
    out += '"';
    for (unsigned char ch : value) {
        switch (ch) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (ch < 0x20) {
                out += "\\u00";
                out += hex[ch >> 4];
                out += hex[ch & 0x0f];
            } else {
                out += static_cast<char>(ch);
            }
        }
    }
    out += '"';
    return out;
}

void WriteOptionalNumber(std::ostringstream& out, const std::optional<double>& value) {
    if (value) {
        out << *value;
    } else {
        out << "null";
    }
}

bool ParseSize(std::string_view text, std::size_t& out) {
    if (text.empty()) {
        return false;
    }
    std::size_t value = 0;
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        return false;
    }
    out = value;
    return true;
}

bool IsValidCoreMask(std::string_view value) noexcept {
    return value == "auto" || value == "0" || value == "1" || value == "0_1";
}

rknn_core_mask ToRknnCoreMask(std::string_view value) noexcept {
    if (value == "0") {
        return RKNN_NPU_CORE_0;
    }
    if (value == "1") {
        return RKNN_NPU_CORE_1;
    }
    if (value == "0_1") {
        return RKNN_NPU_CORE_0_1;
    }
    return RKNN_NPU_CORE_AUTO;
}

const char* RknnTypeName(rknn_tensor_type type) noexcept {
    switch (type) {
    case RKNN_TENSOR_FLOAT32:
        return "Float32";
    case RKNN_TENSOR_FLOAT16:
        return "Float16";
    case RKNN_TENSOR_INT8:
        return "Int8";
    case RKNN_TENSOR_UINT8:
        return "UInt8";
    case RKNN_TENSOR_INT16:
        return "Int16";
    case RKNN_TENSOR_UINT16:
        return "UInt16";
    case RKNN_TENSOR_INT32:
        return "Int32";
    case RKNN_TENSOR_UINT32:
        return "UInt32";
    case RKNN_TENSOR_INT64:
        return "Int64";
    case RKNN_TENSOR_BOOL:
        return "Bool";
    default:
        return "Unknown";
    }
}

void PrintUsage(std::ostream& os) {
    os << "native_rknn_bench - standalone native RKNN C API baseline benchmark\n\n"
       << "Usage:\n"
       << "  native_rknn_bench [--model <path>] [--input <jpeg>]\n"
       << "                    [--core-mask <auto|0|1|0_1>]\n"
       << "                    [--warmup <N>] [--runs <N>]\n"
       << "                    [--output-mode <view|copy>] [--want-float <1|0>]\n"
       << "                    [--output <json_path>]\n\n"
       << "Options:\n"
       << "  --model <path>             RKNN model path (default: " << kDefaultModelPath << ")\n"
       << "  --input <jpeg>             Optional RGB JPEG (omit to use deterministic synthetic input)\n"
       << "  --core-mask <auto|0|1|0_1> NPU core mask (default: auto)\n"
       << "  --warmup <N>               Warmup iterations, N >= 0 (default: 20)\n"
       << "  --runs <N>                 Timed iterations, N >= 1 (default: 10000)\n"
       << "  --output-mode <view|copy>  view: zero extra output copy (default); copy: memcpy each output\n"
       << "  --want-float <1|0>         1: dequantize output to Float32 (default); 0: raw quantized output\n"
       << "  --output <json_path>       Write JSON report to file instead of stdout\n";
}

// ============================================================================
// 1. 进程资源探针 (/proc/self/status, /proc/self/fd, getrusage)
// ============================================================================

class DirCloser {
public:
    explicit DirCloser(DIR* dir) noexcept
        : dir_(dir) {}
    ~DirCloser() noexcept {
        if (dir_ != nullptr) {
            (void)::closedir(dir_);
        }
    }
    DirCloser(const DirCloser&) = delete;
    DirCloser& operator=(const DirCloser&) = delete;

private:
    DIR* dir_ = nullptr;
};

bool ParseFdNumber(std::string_view name, int& out_fd) noexcept {
    if (name.empty() || (name.size() > 1 && name[0] == '0')) {
        return false;
    }
    int value = -1;
    const auto result = std::from_chars(name.begin(), name.end(), value);
    if (result.ec != std::errc{} || result.ptr != name.end() || value < 0) {
        return false;
    }
    out_fd = value;
    return true;
}

bool CollectProcessSample(ProcessSample& out, std::string& err_msg) {
    // 1. /proc/self/status -> VmRSS, VmHWM
    std::ifstream in("/proc/self/status");
    if (!in) {
        err_msg = "cannot open /proc/self/status";
        return false;
    }
    std::optional<std::uint64_t> rss;
    std::optional<std::uint64_t> hwm;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string key, val_str, unit;
        if (!(row >> key >> val_str >> unit) || unit != "kB") {
            continue;
        }
        if (key != "VmRSS:" && key != "VmHWM:") {
            continue;
        }
        std::uint64_t parsed = 0;
        const auto res = std::from_chars(val_str.data(), val_str.data() + val_str.size(), parsed);
        if (res.ec != std::errc{} || res.ptr != val_str.data() + val_str.size()) {
            continue;
        }
        if (key == "VmRSS:") {
            rss = parsed;
        } else {
            hwm = parsed;
        }
        if (rss && hwm) {
            break;
        }
    }
    if (!rss || !hwm) {
        err_msg = "missing VmRSS or VmHWM in /proc/self/status";
        return false;
    }

    // 2. /proc/self/fd -> open_fds (扣除 opendir 自身 dirfd)
    DIR* dir = ::opendir("/proc/self/fd");
    if (dir == nullptr) {
        err_msg = std::string("opendir(/proc/self/fd) failed: ") + std::strerror(errno);
        return false;
    }
    DirCloser guard(dir);
    const int self_dir_fd = ::dirfd(dir);
    std::size_t fd_count = 0;
    while (true) {
        errno = 0;
        const dirent* entry = ::readdir(dir);
        if (entry == nullptr) {
            if (errno != 0) {
                err_msg = std::string("readdir(/proc/self/fd) failed: ") + std::strerror(errno);
                return false;
            }
            break;
        }
        int fd_num = -1;
        if (ParseFdNumber(entry->d_name, fd_num) && fd_num != self_dir_fd) {
            ++fd_count;
        }
    }

    // 3. getrusage(RUSAGE_SELF) -> cpu_user_ms, cpu_sys_ms
    rusage usage{};
    if (::getrusage(RUSAGE_SELF, &usage) != 0) {
        err_msg = std::string("getrusage failed: ") + std::strerror(errno);
        return false;
    }

    out.vm_rss_kib = *rss;
    out.vm_hwm_kib = *hwm;
    out.open_fds = fd_count;
    out.cpu_user_ms = static_cast<double>(usage.ru_utime.tv_sec) * 1000.0 +
                      static_cast<double>(usage.ru_utime.tv_usec) / 1000.0;
    out.cpu_sys_ms = static_cast<double>(usage.ru_stime.tv_sec) * 1000.0 +
                     static_cast<double>(usage.ru_stime.tv_usec) / 1000.0;
    return true;
}

constexpr std::int64_t SaturatedSignedDiff(std::uint64_t before, std::uint64_t after) noexcept {
    constexpr std::uint64_t kMaxInt64 = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (after >= before) {
        const std::uint64_t diff = after - before;
        return diff > kMaxInt64 ? std::numeric_limits<std::int64_t>::max()
                                : static_cast<std::int64_t>(diff);
    }
    const std::uint64_t diff = before - after;
    if (diff > kMaxInt64) {
        return std::numeric_limits<std::int64_t>::min();
    }
    return -static_cast<std::int64_t>(diff);
}

ProcessDelta ComputeProcessDelta(const ProcessSample& before, const ProcessSample& after, double total_wall_ms) noexcept {
    ProcessDelta delta;
    delta.vm_rss_delta_kib = SaturatedSignedDiff(before.vm_rss_kib, after.vm_rss_kib);
    delta.peak_vm_hwm_kib = std::max(before.vm_hwm_kib, after.vm_hwm_kib);
    delta.open_fds_delta = SaturatedSignedDiff(
        static_cast<std::uint64_t>(before.open_fds),
        static_cast<std::uint64_t>(after.open_fds)
    );
    delta.cpu_user_ms = std::max(0.0, after.cpu_user_ms - before.cpu_user_ms);
    delta.cpu_sys_ms = std::max(0.0, after.cpu_sys_ms - before.cpu_sys_ms);
    delta.cpu_total_ms = delta.cpu_user_ms + delta.cpu_sys_ms;
    delta.cpu_usage_pct = (std::isfinite(total_wall_ms) && total_wall_ms > 0.0)
                              ? (delta.cpu_total_ms / total_wall_ms) * 100.0
                              : 0.0;
    return delta;
}

// ============================================================================
// 2. 硬件温频与 NPU 使用率探针 (与 EdgeFlow SystemProbe 同口径)
// ============================================================================

std::optional<std::string> ReadFirstLine(const fs::path& path) {
    std::ifstream in(path);
    std::string line;
    if (!in || !std::getline(in, line)) {
        return std::nullopt;
    }
    const auto not_space = [](unsigned char ch) {
        return !std::isspace(ch);
    };
    const auto first = std::find_if(line.begin(), line.end(), not_space);
    const auto last = std::find_if(line.rbegin(), line.rend(), not_space).base();
    return first < last ? std::string(first, last) : std::string{};
}

std::optional<std::int64_t> ReadInteger(const fs::path& path) {
    const auto line = ReadFirstLine(path);
    if (!line) {
        return std::nullopt;
    }
    std::istringstream stream(*line);
    std::int64_t value = 0;
    std::string extra;
    if (!(stream >> value) || (stream >> extra)) {
        return std::nullopt;
    }
    return value;
}

std::optional<double> ReadDebugfsRknpuLoad() {
    std::ifstream in("/sys/kernel/debug/rknpu/load");
    if (!in) {
        return std::nullopt;
    }
    double sum = 0.0;
    std::size_t count = 0;
    std::string token;
    while (in >> token) {
        const std::size_t pct_pos = token.find('%');
        if (pct_pos == std::string::npos || pct_pos == 0) {
            continue;
        }
        const std::size_t colon_pos = token.rfind(':', pct_pos - 1);
        const std::size_t start = (colon_pos == std::string::npos) ? 0 : (colon_pos + 1);
        if (start >= pct_pos) {
            continue;
        }
        const std::string num_str = token.substr(start, pct_pos - start);
        char* end_ptr = nullptr;
        const double val = std::strtod(num_str.c_str(), &end_ptr);
        if (end_ptr == num_str.c_str() + num_str.size() &&
            std::isfinite(val) && val >= 0.0 && val <= 100.0) {
            sum += val;
            ++count;
        }
    }
    if (count == 0) {
        return std::nullopt;
    }
    return sum / static_cast<double>(count);
}

HardwareSnapshot CollectHardwareSnapshot() {
    HardwareSnapshot snap;
    if (const auto freq_hz = ReadInteger("/sys/class/devfreq/27700000.npu/cur_freq");
        freq_hz && *freq_hz >= 0) {
        snap.npu_frequency_mhz = static_cast<double>(*freq_hz) / 1'000'000.0;
    }
    snap.npu_load_pct = ReadDebugfsRknpuLoad();
    std::error_code ec;
    fs::directory_iterator it("/sys/class/thermal", fs::directory_options::skip_permission_denied, ec);
    const fs::directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) {
        const fs::path path = it->path();
        const std::string name = path.filename().string();
        if (name.compare(0, 12, "thermal_zone") != 0) {
            continue;
        }
        const std::string type = ReadFirstLine(path / "type").value_or("");
        if (type == "npu-thermal" && !snap.npu_temperature_c) {
            if (const auto milli_c = ReadInteger(path / "temp")) {
                snap.npu_temperature_c = static_cast<double>(*milli_c) / 1000.0;
            }
        } else if (type == "soc-thermal" && !snap.soc_temperature_c) {
            if (const auto milli_c = ReadInteger(path / "temp")) {
                snap.soc_temperature_c = static_cast<double>(*milli_c) / 1000.0;
            }
        }
        if (snap.npu_temperature_c && snap.soc_temperature_c) {
            break;
        }
    }
    return snap;
}

// ============================================================================
// 3. JPEG 解码 (直接使用 libjpeg, 不依赖 EdgeFlow ImageIO)
// ============================================================================

struct FileCloser {
    void operator()(std::FILE* f) const noexcept {
        if (f != nullptr) {
            std::fclose(f);
        }
    }
};

struct JpegErrorState {
    jpeg_error_mgr base{};
    jmp_buf jump{};
    char message[JMSG_STR_PARM_MAX]{};
};

void JpegErrorExit(j_common_ptr info) {
    auto* error = reinterpret_cast<JpegErrorState*>(info->err);
    (*info->err->format_message)(info, error->message);
    longjmp(error->jump, 1);
}

class JpegDestroyGuard {
public:
    explicit JpegDestroyGuard(jpeg_decompress_struct& info) noexcept
        : info_(info) {}
    ~JpegDestroyGuard() noexcept {
        jpeg_destroy_decompress(&info_);
    }
    JpegDestroyGuard(const JpegDestroyGuard&) = delete;
    JpegDestroyGuard& operator=(const JpegDestroyGuard&) = delete;

private:
    jpeg_decompress_struct& info_;
};

bool LoadJpegRgb24(const std::string& path, RgbImage& out, std::string& err_msg) {
    std::unique_ptr<std::FILE, FileCloser> file(std::fopen(path.c_str(), "rb"));
    if (!file) {
        err_msg = "cannot open JPEG '" + path + "': " + std::strerror(errno);
        return false;
    }
    jpeg_decompress_struct info{};
    JpegErrorState error{};
    info.err = jpeg_std_error(&error.base);
    error.base.error_exit = JpegErrorExit;
    JpegDestroyGuard guard(info);

    if (setjmp(error.jump) != 0) {
        err_msg = std::string("JPEG decode failed: ") + (error.message[0] ? error.message : "unknown error");
        return false;
    }
    jpeg_create_decompress(&info);
    jpeg_stdio_src(&info, file.get());
    if (jpeg_read_header(&info, TRUE) != JPEG_HEADER_OK) {
        err_msg = "invalid JPEG header";
        return false;
    }
    info.out_color_space = JCS_RGB;
    if (!jpeg_start_decompress(&info) || info.output_components != 3 ||
        info.output_width == 0 || info.output_height == 0) {
        err_msg = "JPEG cannot produce valid RGB24 image";
        return false;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(info.output_width) * 3;
    RgbImage img;
    img.width = info.output_width;
    img.height = info.output_height;
    img.data.resize(static_cast<std::size_t>(info.output_height) * row_bytes);
    while (info.output_scanline < info.output_height) {
        JSAMPROW row[1] = {
            reinterpret_cast<JSAMPROW>(img.data.data() + static_cast<std::size_t>(info.output_scanline) * row_bytes)
        };
        if (jpeg_read_scanlines(&info, row, 1) != 1) {
            err_msg = "JPEG short scanline read";
            return false;
        }
    }
    if (!jpeg_finish_decompress(&info)) {
        err_msg = "jpeg_finish_decompress failed";
        return false;
    }
    out = std::move(img);
    return true;
}

// ============================================================================
// 4. 延迟分位统计 (Nearest-rank 法, 与 EdgeFlow LatencyStats 同口径)
// ============================================================================

double NearestRank(const std::vector<double>& sorted, double percentile) {
    const std::size_t n = sorted.size();
    const auto rank = static_cast<std::size_t>(std::ceil(static_cast<double>(n) * percentile));
    const std::size_t safe_rank = std::clamp(rank, std::size_t{ 1 }, n);
    return sorted[safe_rank - 1];
}

LatencyStats ComputeLatencyStats(const std::vector<double>& samples_ms) {
    std::vector<double> sorted = samples_ms;
    std::sort(sorted.begin(), sorted.end());
    LatencyStats stats;
    stats.count = sorted.size();
    stats.min_ms = sorted.front();
    stats.max_ms = sorted.back();
    stats.p50_ms = NearestRank(sorted, 0.50);
    stats.p95_ms = NearestRank(sorted, 0.95);
    stats.p99_ms = NearestRank(sorted, 0.99);
    stats.mean_ms = std::accumulate(sorted.begin(), sorted.end(), 0.0) / static_cast<double>(stats.count);
    if (stats.mean_ms > 0.0) {
        stats.throughput_fps = 1000.0 / stats.mean_ms;
    }
    return stats;
}

// ============================================================================
// 5. 原生 RKNN 上下文 RAII 守卫与推理循环
// ============================================================================

class RknnCtxGuard {
public:
    ~RknnCtxGuard() noexcept {
        if (ctx_ != 0) {
            (void)rknn_destroy(ctx_);
            ctx_ = 0;
        }
    }
    rknn_context& get() noexcept {
        return ctx_;
    }
    rknn_context value() const noexcept {
        return ctx_;
    }

private:
    rknn_context ctx_ = 0;
};

struct SyntheticBuffer {
    std::vector<std::uint8_t> bytes;
    rknn_tensor_type type = RKNN_TENSOR_UINT8;
    rknn_tensor_format fmt = RKNN_TENSOR_NHWC;
};

bool PrepareSyntheticInput(const rknn_tensor_attr& attr, SyntheticBuffer& out, std::string& err_msg) {
    if (attr.fmt != RKNN_TENSOR_NHWC && attr.fmt != RKNN_TENSOR_NCHW) {
        err_msg = "unsupported input format for synthetic tensor";
        return false;
    }
    out.fmt = attr.fmt;
    const std::size_t count = attr.n_elems;
    if (attr.type == RKNN_TENSOR_INT8 || attr.type == RKNN_TENSOR_UINT8) {
        out.type = RKNN_TENSOR_UINT8;
        out.bytes.resize(count);
        for (std::size_t idx = 0; idx < count; ++idx) {
            out.bytes[idx] = static_cast<std::uint8_t>((idx * 31 + 17) & 0xff);
        }
        return true;
    }
    if (attr.type == RKNN_TENSOR_FLOAT16 || attr.type == RKNN_TENSOR_FLOAT32) {
        out.type = RKNN_TENSOR_FLOAT32;
        out.bytes.resize(count * sizeof(float));
        auto* dst = reinterpret_cast<float*>(out.bytes.data());
        for (std::size_t idx = 0; idx < count; ++idx) {
            dst[idx] = 0.5f;
        }
        return true;
    }
    err_msg = "unsupported native input dtype for synthetic tensor";
    return false;
}

bool CheckJpegMatchesAttr(const rknn_tensor_attr& attr, const RgbImage& img, std::string& err_msg) {
    const bool nhwc = (attr.fmt == RKNN_TENSOR_NHWC);
    if ((!nhwc && attr.fmt != RKNN_TENSOR_NCHW) || attr.n_dims != 4 ||
        attr.dims[0] != 1 || attr.dims[nhwc ? 3 : 1] != 3) {
        err_msg = "model input is not a 4D batch=1 3-channel RGB tensor";
        return false;
    }
    const std::uint32_t expected_h = attr.dims[nhwc ? 1 : 2];
    const std::uint32_t expected_w = attr.dims[nhwc ? 2 : 3];
    if (img.width != expected_w || img.height != expected_h) {
        err_msg = "JPEG is " + std::to_string(img.width) + "x" + std::to_string(img.height) +
                  ", model expects " + std::to_string(expected_w) + "x" + std::to_string(expected_h);
        return false;
    }
    return true;
}

bool RunSingleNativeStep(
    rknn_context ctx,
    std::vector<rknn_input>& raw_inputs,
    const std::vector<rknn_tensor_attr>& output_attrs,
    bool want_float,
    OutputMode output_mode,
    std::vector<std::vector<std::uint8_t>>& copied_outputs,
    std::string& err_msg
) {
    int ret = rknn_inputs_set(ctx, static_cast<std::uint32_t>(raw_inputs.size()), raw_inputs.data());
    if (ret != RKNN_SUCC) {
        err_msg = "rknn_inputs_set failed (ret=" + std::to_string(ret) + ")";
        return false;
    }
    ret = rknn_run(ctx, nullptr);
    if (ret != RKNN_SUCC) {
        err_msg = "rknn_run failed (ret=" + std::to_string(ret) + ")";
        return false;
    }
    std::vector<rknn_output> raw_outputs(output_attrs.size());
    for (std::size_t i = 0; i < raw_outputs.size(); ++i) {
        raw_outputs[i].index = static_cast<std::uint32_t>(i);
        raw_outputs[i].want_float = want_float ? 1 : 0;
        raw_outputs[i].is_prealloc = 0;
    }
    const auto out_count = static_cast<std::uint32_t>(raw_outputs.size());
    ret = rknn_outputs_get(ctx, out_count, raw_outputs.data(), nullptr);
    const bool any_buf = std::any_of(raw_outputs.begin(), raw_outputs.end(), [](const rknn_output& o) {
        return o.buf != nullptr;
    });
    if (ret != RKNN_SUCC) {
        if (any_buf) {
            (void)rknn_outputs_release(ctx, out_count, raw_outputs.data());
        }
        err_msg = "rknn_outputs_get failed (ret=" + std::to_string(ret) + ")";
        return false;
    }

    bool ok = true;
    std::vector<std::vector<std::uint8_t>> local_copies;
    if (output_mode == OutputMode::Copy) {
        local_copies.reserve(raw_outputs.size());
    }
    for (std::size_t i = 0; i < raw_outputs.size(); ++i) {
        const auto& raw = raw_outputs[i];
        const auto& attr = output_attrs[i];
        const std::size_t expected_bytes = want_float
                                               ? (static_cast<std::size_t>(attr.n_elems) * sizeof(float))
                                               : static_cast<std::size_t>(attr.size);
        if (raw.buf == nullptr || (want_float ? (raw.size != expected_bytes) : (raw.size < expected_bytes))) {
            err_msg = "unexpected output size at index " + std::to_string(i);
            ok = false;
            break;
        }
        if (output_mode == OutputMode::Copy) {
            std::vector<std::uint8_t> buf(raw.size);
            std::memcpy(buf.data(), raw.buf, raw.size);
            local_copies.push_back(std::move(buf));
        }
    }

    const int rel_ret = rknn_outputs_release(ctx, out_count, raw_outputs.data());
    if (!ok) {
        return false;
    }
    if (rel_ret != RKNN_SUCC) {
        err_msg = "rknn_outputs_release failed (ret=" + std::to_string(rel_ret) + ")";
        return false;
    }
    if (output_mode == OutputMode::Copy) {
        copied_outputs = std::move(local_copies);
    }
    return true;
}

// ============================================================================
// 6. JSON 序列化 (与 EdgeFlow BenchmarkReport 对齐)
// ============================================================================

void WriteTensorAttrsJson(
    std::ostringstream& out,
    const std::vector<rknn_tensor_attr>& attrs,
    bool is_output,
    bool want_float
) {
    out << "[\n";
    for (std::size_t i = 0; i < attrs.size(); ++i) {
        const auto& a = attrs[i];
        const char* dtype_name = (is_output && want_float)
                                     ? "Float32"
                                     : ((!is_output && (a.type == RKNN_TENSOR_INT8 || a.type == RKNN_TENSOR_UINT8))
                                            ? "UInt8"
                                            : RknnTypeName(a.type));
        out << "      {\"name\": " << JsonQuote(BoundedCString(a.name))
            << ", \"dtype\": " << JsonQuote(dtype_name)
            << ", \"shape\": [";
        for (std::uint32_t d = 0; d < a.n_dims; ++d) {
            out << a.dims[d] << (d + 1 < a.n_dims ? ", " : "");
        }
        out << "]}" << (i + 1 < attrs.size() ? "," : "") << '\n';
    }
    out << "    ]";
}

void WriteProcessSampleJson(std::ostringstream& out, const ProcessSample& s) {
    out << "{\"vm_rss_kib\": " << s.vm_rss_kib
        << ", \"vm_hwm_kib\": " << s.vm_hwm_kib
        << ", \"open_fds\": " << s.open_fds
        << ", \"cpu_user_ms\": " << s.cpu_user_ms
        << ", \"cpu_sys_ms\": " << s.cpu_sys_ms << "}";
}

void WriteHardwareSnapshotJson(std::ostringstream& out, const HardwareSnapshot& snap) {
    out << "{\"npu_frequency_mhz\": ";
    WriteOptionalNumber(out, snap.npu_frequency_mhz);
    out << ", \"npu_temperature_c\": ";
    WriteOptionalNumber(out, snap.npu_temperature_c);
    out << ", \"soc_temperature_c\": ";
    WriteOptionalNumber(out, snap.soc_temperature_c);
    out << ", \"npu_load_pct\": ";
    WriteOptionalNumber(out, snap.npu_load_pct);
    out << "}";
}

std::string FormatReportJson(
    const CliOptions& opts,
    const LoadBreakdown& load,
    const std::string& input_source,
    const std::string& sdk_version,
    const std::string& driver_version,
    const std::vector<rknn_tensor_attr>& input_attrs,
    const std::vector<rknn_tensor_attr>& output_attrs,
    double total_wall_ms,
    double wall_fps,
    const LatencyStats& latency,
    const ProcessSample& proc_before,
    const ProcessSample& proc_after,
    const ProcessDelta& proc_delta,
    const HardwareSnapshot& hw_before,
    const HardwareSnapshot& hw_active,
    const HardwareSnapshot& hw_after
) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(15);
    out << "{\n"
        << "  \"options\": {\n"
        << "    \"warmup_runs\": " << opts.warmup_runs << ",\n"
        << "    \"timed_runs\": " << opts.timed_runs << ",\n"
        << "    \"model_path\": " << JsonQuote(opts.model_path) << ",\n"
        << "    \"model_load_ms\": " << load.total_load_ms << ",\n"
        << "    \"input_source\": " << JsonQuote(input_source) << ",\n"
        << "    \"sdk_version\": " << JsonQuote(sdk_version) << ",\n"
        << "    \"driver_version\": " << JsonQuote(driver_version) << ",\n"
        << "    \"core_mask\": " << JsonQuote(opts.core_mask) << ",\n"
        << "    \"output_mode\": " << JsonQuote(opts.output_mode == OutputMode::View ? "view" : "copy") << ",\n"
        << "    \"want_float\": " << (opts.want_float ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"load_breakdown\": {\n"
        << "    \"file_read_ms\": " << load.file_read_ms << ",\n"
        << "    \"rknn_init_ms\": " << load.rknn_init_ms << ",\n"
        << "    \"query_attr_ms\": " << load.query_attr_ms << ",\n"
        << "    \"set_core_mask_ms\": " << load.set_core_mask_ms << ",\n"
        << "    \"total_load_ms\": " << load.total_load_ms << "\n"
        << "  },\n"
        << "  \"backend\": {\n"
        << "    \"name\": \"native_rknn\",\n"
        << "    \"inputs\": ";
    WriteTensorAttrsJson(out, input_attrs, false, opts.want_float);
    out << ",\n    \"outputs\": ";
    WriteTensorAttrsJson(out, output_attrs, true, opts.want_float);
    out << "\n  },\n"
        << "  \"throughput\": {\n"
        << "    \"total_wall_ms\": " << total_wall_ms << ",\n"
        << "    \"wall_throughput_fps\": " << wall_fps << "\n"
        << "  },\n"
        << "  \"latency\": {\n"
        << "    \"min_ms\": " << latency.min_ms << ",\n"
        << "    \"mean_ms\": " << latency.mean_ms << ",\n"
        << "    \"p50_ms\": " << latency.p50_ms << ",\n"
        << "    \"p95_ms\": " << latency.p95_ms << ",\n"
        << "    \"p99_ms\": " << latency.p99_ms << ",\n"
        << "    \"max_ms\": " << latency.max_ms << ",\n"
        << "    \"throughput_fps\": " << latency.throughput_fps << "\n"
        << "  },\n"
        << "  \"process\": {\n"
        << "    \"before\": ";
    WriteProcessSampleJson(out, proc_before);
    out << ",\n    \"after\": ";
    WriteProcessSampleJson(out, proc_after);
    out << ",\n    \"delta\": {\n"
        << "      \"vm_rss_delta_kib\": " << proc_delta.vm_rss_delta_kib << ",\n"
        << "      \"peak_vm_hwm_kib\": " << proc_delta.peak_vm_hwm_kib << ",\n"
        << "      \"open_fds_delta\": " << proc_delta.open_fds_delta << ",\n"
        << "      \"cpu_user_ms\": " << proc_delta.cpu_user_ms << ",\n"
        << "      \"cpu_sys_ms\": " << proc_delta.cpu_sys_ms << ",\n"
        << "      \"cpu_total_ms\": " << proc_delta.cpu_total_ms << ",\n"
        << "      \"cpu_usage_pct\": " << proc_delta.cpu_usage_pct << "\n"
        << "    }\n"
        << "  },\n"
        << "  \"telemetry\": {\n"
        << "    \"before\": ";
    WriteHardwareSnapshotJson(out, hw_before);
    out << ",\n    \"active\": ";
    WriteHardwareSnapshotJson(out, hw_active);
    out << ",\n    \"after\": ";
    WriteHardwareSnapshotJson(out, hw_after);
    out << "\n  }\n"
        << "}\n";
    return out.str();
}

} // namespace

int main(int argc, char* argv[]) {
    CliOptions opts;
    bool model_set = false;
    bool input_set = false;
    bool output_set = false;
    bool mask_set = false;
    bool warmup_set = false;
    bool runs_set = false;
    bool mode_set = false;
    bool want_float_set = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--help" || flag == "-h") {
            PrintUsage(std::cout);
            return kExitOk;
        }
        if (flag == "--model" || flag == "--input" || flag == "--output") {
            bool& seen = (flag == "--model" ? model_set : (flag == "--input" ? input_set : output_set));
            std::string& dst = (flag == "--model" ? opts.model_path : (flag == "--input" ? opts.input_path : opts.output_path));
            if (seen) {
                std::cerr << "native_rknn_bench: duplicate option: " << flag << '\n';
                return kExitUsage;
            }
            if (i + 1 == argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                std::cerr << "native_rknn_bench: " << flag << " requires a path\n";
                return kExitUsage;
            }
            dst = argv[++i];
            seen = true;
        } else if (flag == "--core-mask") {
            if (mask_set) {
                std::cerr << "native_rknn_bench: duplicate option: --core-mask\n";
                return kExitUsage;
            }
            if (i + 1 == argc || !IsValidCoreMask(argv[i + 1])) {
                std::cerr << "native_rknn_bench: --core-mask must be one of: auto, 0, 1, 0_1\n";
                return kExitUsage;
            }
            opts.core_mask = argv[++i];
            mask_set = true;
        } else if (flag == "--warmup" || flag == "--runs") {
            bool& seen = (flag == "--warmup" ? warmup_set : runs_set);
            std::size_t& dst = (flag == "--warmup" ? opts.warmup_runs : opts.timed_runs);
            if (seen) {
                std::cerr << "native_rknn_bench: duplicate option: " << flag << '\n';
                return kExitUsage;
            }
            if (i + 1 == argc) {
                std::cerr << "native_rknn_bench: " << flag << " requires an integer\n";
                return kExitUsage;
            }
            std::size_t parsed = 0;
            if (!ParseSize(argv[++i], parsed) || (flag == "--runs" && parsed == 0)) {
                std::cerr << "native_rknn_bench: invalid value for " << flag << '\n';
                return kExitUsage;
            }
            dst = parsed;
            seen = true;
        } else if (flag == "--output-mode") {
            if (mode_set) {
                std::cerr << "native_rknn_bench: duplicate option: --output-mode\n";
                return kExitUsage;
            }
            if (i + 1 == argc) {
                std::cerr << "native_rknn_bench: --output-mode requires view or copy\n";
                return kExitUsage;
            }
            const std::string_view val(argv[++i]);
            if (val == "view") {
                opts.output_mode = OutputMode::View;
            } else if (val == "copy") {
                opts.output_mode = OutputMode::Copy;
            } else {
                std::cerr << "native_rknn_bench: --output-mode must be view or copy\n";
                return kExitUsage;
            }
            mode_set = true;
        } else if (flag == "--want-float") {
            if (want_float_set) {
                std::cerr << "native_rknn_bench: duplicate option: --want-float\n";
                return kExitUsage;
            }
            if (i + 1 == argc) {
                std::cerr << "native_rknn_bench: --want-float requires 1 or 0\n";
                return kExitUsage;
            }
            const std::string_view val(argv[++i]);
            if (val == "1") {
                opts.want_float = true;
            } else if (val == "0") {
                opts.want_float = false;
            } else {
                std::cerr << "native_rknn_bench: --want-float must be 1 or 0\n";
                return kExitUsage;
            }
            want_float_set = true;
        } else {
            std::cerr << "native_rknn_bench: unknown argument: " << flag << '\n';
            return kExitUsage;
        }
    }

    // ------------------------------------------------------------------------
    // 1. 分阶段加载模型 (不计算 SHA-256, 精确拆解各阶段原生耗时)
    // ------------------------------------------------------------------------
    LoadBreakdown load{};
    const auto load_total_start = SteadyClock::now();

    std::error_code ec;
    const fs::path model_fs_path(opts.model_path);
    if (!fs::is_regular_file(model_fs_path, ec) || ec) {
        std::cerr << "native_rknn_bench: model file is missing or not a regular file: " << opts.model_path << '\n';
        return kExitError;
    }
    const std::uintmax_t file_size = fs::file_size(model_fs_path, ec);
    if (ec || file_size == 0 || file_size > std::numeric_limits<std::uint32_t>::max()) {
        std::cerr << "native_rknn_bench: invalid model file size: " << opts.model_path << '\n';
        return kExitError;
    }

    const auto read_start = SteadyClock::now();
    std::vector<std::uint8_t> model_bytes(static_cast<std::size_t>(file_size));
    {
        std::ifstream model_in(model_fs_path, std::ios::binary);
        if (!model_in) {
            std::cerr << "native_rknn_bench: cannot open model file: " << opts.model_path << '\n';
            return kExitError;
        }
        const auto to_read = static_cast<std::streamsize>(file_size);
        model_in.read(reinterpret_cast<char*>(model_bytes.data()), to_read);
        if (model_in.gcount() != to_read) {
            std::cerr << "native_rknn_bench: short read on model file: " << opts.model_path << '\n';
            return kExitError;
        }
    }
    load.file_read_ms = DurationMs(read_start, SteadyClock::now());

    RknnCtxGuard ctx_guard;
    const auto init_start = SteadyClock::now();
    int ret = rknn_init(
        &ctx_guard.get(),
        model_bytes.data(),
        static_cast<std::uint32_t>(model_bytes.size()),
        0,
        nullptr
    );
    load.rknn_init_ms = DurationMs(init_start, SteadyClock::now());
    if (ret != RKNN_SUCC || ctx_guard.value() == 0) {
        std::cerr << "native_rknn_bench: rknn_init failed (ret=" << ret << ")\n";
        return kExitError;
    }
    // 释放 model_bytes 以对齐 EdgeFlow (EdgeFlow 在 LoadFromFile 返回前即销毁 model_bytes)
    model_bytes.clear();
    model_bytes.shrink_to_fit();

    const auto query_start = SteadyClock::now();
    rknn_input_output_num io_num{};
    ret = rknn_query(ctx_guard.value(), RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC || io_num.n_input == 0 || io_num.n_output == 0) {
        std::cerr << "native_rknn_bench: rknn_query(IN_OUT_NUM) failed (ret=" << ret << ")\n";
        return kExitError;
    }
    std::vector<rknn_tensor_attr> input_attrs(io_num.n_input);
    for (std::uint32_t i = 0; i < io_num.n_input; ++i) {
        input_attrs[i].index = i;
        ret = rknn_query(ctx_guard.value(), RKNN_QUERY_INPUT_ATTR, &input_attrs[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            std::cerr << "native_rknn_bench: rknn_query(INPUT_ATTR, " << i << ") failed (ret=" << ret << ")\n";
            return kExitError;
        }
    }
    std::vector<rknn_tensor_attr> output_attrs(io_num.n_output);
    for (std::uint32_t i = 0; i < io_num.n_output; ++i) {
        output_attrs[i].index = i;
        ret = rknn_query(ctx_guard.value(), RKNN_QUERY_OUTPUT_ATTR, &output_attrs[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            std::cerr << "native_rknn_bench: rknn_query(OUTPUT_ATTR, " << i << ") failed (ret=" << ret << ")\n";
            return kExitError;
        }
    }
    load.query_attr_ms = DurationMs(query_start, SteadyClock::now());

    const auto mask_start = SteadyClock::now();
    ret = rknn_set_core_mask(ctx_guard.value(), ToRknnCoreMask(opts.core_mask));
    load.set_core_mask_ms = DurationMs(mask_start, SteadyClock::now());
    if (ret != RKNN_SUCC) {
        std::cerr << "native_rknn_bench: rknn_set_core_mask failed (ret=" << ret << ")\n";
        return kExitError;
    }
    load.total_load_ms = DurationMs(load_total_start, SteadyClock::now());

    // 查询 SDK / 驱动版本
    rknn_sdk_version sdk_ver{};
    ret = rknn_query(ctx_guard.value(), RKNN_QUERY_SDK_VERSION, &sdk_ver, sizeof(sdk_ver));
    if (ret != RKNN_SUCC) {
        std::cerr << "native_rknn_bench: rknn_query(SDK_VERSION) failed (ret=" << ret << ")\n";
        return kExitError;
    }
    const std::string api_version = BoundedCString(sdk_ver.api_version);
    const std::string drv_version = BoundedCString(sdk_ver.drv_version);

    // ------------------------------------------------------------------------
    // 2. 准备输入缓冲 (JPEG 或确定性合成张量)
    // ------------------------------------------------------------------------
    RgbImage jpeg_image;
    std::vector<SyntheticBuffer> synth_buffers;
    std::vector<rknn_input> raw_inputs(input_attrs.size());
    std::string input_source;
    std::string err_msg;

    if (!opts.input_path.empty()) {
        if (input_attrs.size() != 1) {
            std::cerr << "native_rknn_bench: --input JPEG requires single-input model\n";
            return kExitError;
        }
        if (!LoadJpegRgb24(opts.input_path, jpeg_image, err_msg)) {
            std::cerr << "native_rknn_bench: " << err_msg << '\n';
            return kExitError;
        }
        if (!CheckJpegMatchesAttr(input_attrs[0], jpeg_image, err_msg)) {
            std::cerr << "native_rknn_bench: " << err_msg << '\n';
            return kExitError;
        }
        raw_inputs[0].index = input_attrs[0].index;
        raw_inputs[0].buf = jpeg_image.data.data();
        raw_inputs[0].size = static_cast<std::uint32_t>(jpeg_image.data.size());
        raw_inputs[0].pass_through = 0;
        raw_inputs[0].type = RKNN_TENSOR_UINT8;
        raw_inputs[0].fmt = RKNN_TENSOR_NHWC;
        input_source = opts.input_path;
    } else {
        synth_buffers.resize(input_attrs.size());
        for (std::size_t i = 0; i < input_attrs.size(); ++i) {
            if (!PrepareSyntheticInput(input_attrs[i], synth_buffers[i], err_msg)) {
                std::cerr << "native_rknn_bench: " << err_msg << '\n';
                return kExitError;
            }
            raw_inputs[i].index = input_attrs[i].index;
            raw_inputs[i].buf = synth_buffers[i].bytes.data();
            raw_inputs[i].size = static_cast<std::uint32_t>(synth_buffers[i].bytes.size());
            raw_inputs[i].pass_through = 0;
            raw_inputs[i].type = synth_buffers[i].type;
            raw_inputs[i].fmt = synth_buffers[i].fmt;
        }
        input_source = "synthetic";
    }

    // ------------------------------------------------------------------------
    // 3. 预热 -> 采样基线 -> 正式压测 -> 采样终态 (与 EdgeFlow RunBenchmark 完全对齐)
    // ------------------------------------------------------------------------
    std::vector<double> samples_ms(opts.timed_runs, 0.0);
    std::vector<std::vector<std::uint8_t>> copied_outputs;

    const HardwareSnapshot hw_before = CollectHardwareSnapshot();

    for (std::size_t i = 0; i < opts.warmup_runs; ++i) {
        copied_outputs.clear();
        if (!RunSingleNativeStep(
                ctx_guard.value(), raw_inputs, output_attrs, opts.want_float, opts.output_mode, copied_outputs, err_msg
            )) {
            std::cerr << "native_rknn_bench: warmup failed: " << err_msg << '\n';
            return kExitError;
        }
    }

    ProcessSample proc_before{};
    if (!CollectProcessSample(proc_before, err_msg)) {
        std::cerr << "native_rknn_bench: process probe before failed: " << err_msg << '\n';
        return kExitError;
    }

    const std::size_t mid_index = opts.timed_runs / 2;
    HardwareSnapshot hw_active{};
    const auto wall_start = SteadyClock::now();
    for (std::size_t i = 0; i < opts.timed_runs; ++i) {
        copied_outputs.clear();
        const auto iter_start = SteadyClock::now();
        if (!RunSingleNativeStep(
                ctx_guard.value(), raw_inputs, output_attrs, opts.want_float, opts.output_mode, copied_outputs, err_msg
            )) {
            std::cerr << "native_rknn_bench: timed run " << i << " failed: " << err_msg << '\n';
            return kExitError;
        }
        const auto iter_end = SteadyClock::now();
        samples_ms[i] = DurationMs(iter_start, iter_end);
        if (i == mid_index) {
            hw_active = CollectHardwareSnapshot();
        }
    }
    const auto wall_end = SteadyClock::now();

    ProcessSample proc_after{};
    if (!CollectProcessSample(proc_after, err_msg)) {
        std::cerr << "native_rknn_bench: process probe after failed: " << err_msg << '\n';
        return kExitError;
    }
    const HardwareSnapshot hw_after = CollectHardwareSnapshot();

    const double total_wall_ms = DurationMs(wall_start, wall_end);
    const double wall_fps = total_wall_ms > 0.0
                                ? (static_cast<double>(opts.timed_runs) * 1000.0 / total_wall_ms)
                                : 0.0;
    const LatencyStats latency = ComputeLatencyStats(samples_ms);
    const ProcessDelta proc_delta = ComputeProcessDelta(proc_before, proc_after, total_wall_ms);

    const std::string json = FormatReportJson(
        opts,
        load,
        input_source,
        api_version,
        drv_version,
        input_attrs,
        output_attrs,
        total_wall_ms,
        wall_fps,
        latency,
        proc_before,
        proc_after,
        proc_delta,
        hw_before,
        hw_active,
        hw_after
    );

    if (opts.output_path.empty()) {
        std::cout << json;
    } else {
        std::ofstream out_file(opts.output_path, std::ios::binary | std::ios::trunc);
        out_file << json;
        out_file.flush();
        if (!out_file) {
            std::cerr << "native_rknn_bench: failed to write report to " << opts.output_path << '\n';
            return kExitError;
        }
        std::cerr << "native_rknn_bench: saved report to " << opts.output_path
                  << std::fixed << std::setprecision(3)
                  << " (P50=" << latency.p50_ms << " ms"
                  << ", P99=" << latency.p99_ms << " ms"
                  << ", FPS=" << wall_fps
                  << ", CPU=" << proc_delta.cpu_usage_pct << "%)\n";
    }
    return kExitOk;
}
