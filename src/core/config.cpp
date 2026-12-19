#include "edgeflow/core/config.h"
#include "edgeflow/core/sha256.h"
#include "edgeflow/core/system_probe.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <system_error>
#include <type_traits>
#include <utility>
#include <yaml-cpp/yaml.h>

namespace edgeflow {
namespace {

namespace fs = std::filesystem;
using Allowed = std::initializer_list<std::string_view>;

constexpr std::uint64_t kMaxTimeoutMs = 600'000;
constexpr std::uint64_t kMaxDurationMs = 3'600'000;
constexpr std::uint64_t kMaxCount = 10'000'000;

bool OneOf(std::string_view v, Allowed allowed) noexcept {
    for (std::string_view a : allowed) {
        if (v == a) {
            return true;
        }
    }
    return false;
}

YAML::Node Child(const YAML::Node& n, const char* k) {
    return (n && n.IsMap()) ? n[k] : YAML::Node(YAML::NodeType::Undefined);
}

// 轻量 YAML 字段读取器: 记录首个错误, 避免重复的 if (!st.ok()) 样板
struct Reader {
    std::string src;
    Status err = Status::Ok();

    void Fail(const YAML::Node& n, std::string_view sec, std::string_view k, const std::string& msg) {
        if (!err.ok()) {
            return;
        }
        std::string p = src;
        if (n && n.Mark().line >= 0) {
            p += ":" + std::to_string(n.Mark().line + 1);
        }
        p += ": ";
        if (!sec.empty()) {
            p += std::string(sec) + (k.empty() ? "" : ".");
        } else if (k.empty()) {
            p += "<root>";
        }
        p += std::string(k) + ": " + msg;
        err = Status::InvalidArgument(std::move(p));
    }

    // 校验映射内所有字段名均在白名单中, 拦截拼写错误
    void Keys(const YAML::Node& n, std::string_view sec, Allowed allowed) {
        if (!err.ok() || !n || n.IsNull()) {
            return;
        }
        if (!n.IsMap()) {
            Fail(n, sec, "", "expected mapping");
            return;
        }
        for (const auto& kv : n) {
            if (!kv.first.IsScalar() || !OneOf(kv.first.Scalar(), allowed)) {
                Fail(kv.first, sec, kv.first.IsScalar() ? kv.first.Scalar() : "<key>", "unknown field");
                return;
            }
        }
    }

    void Str(const YAML::Node& n, std::string_view sec, const char* k, std::string& out, bool allow_empty = false) {
        const YAML::Node v = Child(n, k);
        if (!err.ok() || !v) {
            return;
        }
        if (v.IsNull()) {
            if (allow_empty) {
                out.clear();
            } else {
                Fail(v, sec, k, "must not be empty");
            }
            return;
        }
        if (!v.IsScalar() || (!allow_empty && v.Scalar().empty())) {
            Fail(v, sec, k, "expected non-empty string");
            return;
        }
        out = v.Scalar();
    }

    void Sha256(const YAML::Node& n, std::string_view sec, const char* k, std::string& out) {
        std::string raw;
        Str(n, sec, k, raw, /*allow_empty=*/true);
        if (!err.ok() || raw.empty()) {
            return;
        }
        const Status st = NormalizeSha256Hex(raw, out);
        if (!st.ok()) {
            Fail(Child(n, k), sec, k, st.message());
        }
    }

    void Enum(const YAML::Node& n, std::string_view sec, const char* k, Allowed allowed, std::string& out) {
        std::string val;
        Str(n, sec, k, val);
        if (!err.ok() || val.empty()) {
            return;
        }
        if (!OneOf(val, allowed)) {
            Fail(Child(n, k), sec, k, "invalid value '" + val + "'");
            return;
        }
        out = std::move(val);
    }

    void Bool(const YAML::Node& n, std::string_view sec, const char* k, bool& out) {
        const YAML::Node v = Child(n, k);
        if (!err.ok() || !v) {
            return;
        }
        if (!v.IsScalar() || v.Tag() != "?" || (v.Scalar() != "true" && v.Scalar() != "false")) {
            Fail(v, sec, k, "expected true or false");
            return;
        }
        out = (v.Scalar() == "true");
    }

    template <typename T>
    void Num(const YAML::Node& n, std::string_view sec, const char* k, T lo, T hi, T& out, bool lo_open = false) {
        const YAML::Node v = Child(n, k);
        if (!err.ok() || !v) {
            return;
        }
        if (!v.IsScalar() || v.Tag() != "?" || (std::is_unsigned_v<T> && (v.Scalar().empty() || v.Scalar()[0] == '-' || v.Scalar()[0] == '+'))) {
            Fail(v, sec, k, "invalid number");
            return;
        }
        try {
            const T val = v.as<T>();
            if constexpr (std::is_floating_point_v<T>) {
                if (!std::isfinite(val)) {
                    Fail(v, sec, k, "invalid finite number");
                    return;
                }
            }
            if ((lo_open ? val <= lo : val < lo) || val > hi) {
                Fail(v, sec, k, "out of range");
                return;
            }
            out = val;
        } catch (const YAML::BadConversion&) {
            Fail(v, sec, k, "invalid number");
        }
    }

    // 读取 FrameSpec 公共字段 (width / height / format)
    void Frame(const YAML::Node& n, std::string_view sec, Allowed fmts, FrameSpec& out) {
        Num<std::uint32_t>(n, sec, "width", 2, 8192, out.width);
        Num<std::uint32_t>(n, sec, "height", 2, 8192, out.height);
        Enum(n, sec, "format", fmts, out.format);
    }
};

Status CheckFrameSpec(std::string_view field, const FrameSpec& f) {
    if (f.format == "nv12" && ((f.width % 2) != 0 || (f.height % 2) != 0)) {
        return Status::InvalidArgument(std::string(field) + ": nv12 requires even width and height");
    }
    return Status::Ok();
}

Status CheckDistinctIO(const std::string& input_path, const std::string& output_path) {
    std::error_code ec;
    if (!input_path.empty() && !output_path.empty() && fs::equivalent(input_path, output_path, ec) && !ec) {
        return Status::InvalidArgument("bench.input and bench.output refer to the same file");
    }
    return Status::Ok();
}

// ==================== 各场景直接解析 ====================

Status ParseInfer(Reader& r, const YAML::Node& root, InferConfig& c) {
    const YAML::Node m = Child(root, "model"), p = Child(root, "preprocess"), pp = Child(root, "postprocess"), in = Child(root, "infer");
    std::string backend = "rknn";
    r.Str(m, "model", "path", c.model_path, /*allow_empty=*/true);
    r.Sha256(m, "model", "sha256", c.expected_sha256);
    r.Enum(m, "model", "backend", { "rknn", "mock" }, backend);
    r.Enum(m, "model", "output_mode", { "float", "native" }, c.output_mode);
    r.Bool(m, "model", "zero_copy", c.zero_copy);
    r.Enum(p, "preprocess", "backend", { "auto", "rga", "cpu" }, c.preprocess);
    r.Enum(p, "preprocess", "resize", { "auto", "stretch", "letterbox" }, c.resize);
    r.Enum(pp, "postprocess", "task", { "auto", "classify", "detect" }, c.task);
    r.Num<std::size_t>(pp, "postprocess", "topk", 1, 1000, c.topk);
    r.Num<float>(pp, "postprocess", "conf_threshold", 0.0f, 1.0f, c.conf_threshold, /*lo_open=*/true);
    r.Num<float>(pp, "postprocess", "iou_threshold", 0.0f, 1.0f, c.iou_threshold);
    r.Str(in, "infer", "input", c.input_path);
    r.Num<std::size_t>(in, "infer", "warmup", 0, kMaxCount, c.warmup);
    r.Num<std::size_t>(in, "infer", "runs", 1, kMaxCount, c.runs);
    if (!r.err.ok()) {
        return r.err;
    }
    if (c.model_path.empty()) {
        c.model_path = SystemProbe::kDefaultModelPath;
    }
    if (c.input_path.empty()) {
        return Status::InvalidArgument("infer.input is required");
    }
    if (backend != "rknn") {
        return Status::InvalidArgument("infer requires model.backend=rknn");
    }
    if (c.zero_copy && c.preprocess == "cpu") {
        return Status::InvalidArgument("model.zero_copy=true requires RGA preprocessing");
    }
    return Status::Ok();
}

Status ParseBenchRknn(Reader& r, const YAML::Node& root, BenchRknnConfig& c) {
    const YAML::Node m = Child(root, "model"), b = Child(root, "bench");
    std::string backend = "rknn";
    r.Str(m, "model", "path", c.model_path, /*allow_empty=*/true);
    r.Sha256(m, "model", "sha256", c.expected_sha256);
    r.Enum(m, "model", "backend", { "rknn", "mock" }, backend);
    r.Enum(m, "model", "core_mask", { "auto", "0", "1", "0_1" }, c.core_mask);
    r.Str(b, "bench", "input", c.input_path, /*allow_empty=*/true);
    r.Str(b, "bench", "output", c.output_path, /*allow_empty=*/true);
    r.Num<std::size_t>(b, "bench", "warmup", 0, kMaxCount, c.warmup);
    r.Num<std::size_t>(b, "bench", "runs", 1, kMaxCount, c.runs);
    if (!r.err.ok()) {
        return r.err;
    }
    if (c.model_path.empty()) {
        c.model_path = SystemProbe::kDefaultModelPath;
    }
    if (backend != "rknn") {
        return Status::InvalidArgument("bench target 'rknn' requires model.backend=rknn");
    }
    return CheckDistinctIO(c.input_path, c.output_path);
}

Status ParseBenchPreprocess(Reader& r, const YAML::Node& root, BenchPreprocessConfig& c) {
    const YAML::Node p = Child(root, "preprocess"), src = Child(p, "src"), dst = Child(p, "dst"), b = Child(root, "bench");
    r.Enum(b, "bench", "backends", { "both", "cpu", "rga" }, c.backends);
    r.Enum(p, "preprocess", "resize", { "stretch", "letterbox" }, c.resize);
    r.Str(b, "bench", "input", c.input_path, /*allow_empty=*/true);
    r.Str(b, "bench", "output", c.output_path, /*allow_empty=*/true);
    r.Num<std::size_t>(b, "bench", "warmup", 0, kMaxCount, c.warmup);
    r.Num<std::size_t>(b, "bench", "runs", 1, kMaxCount, c.runs);
    r.Frame(src, "preprocess.src", { "rgb888", "bgr888", "rgba8888", "nv12" }, c.src);
    r.Enum(src, "preprocess.src", "memory", { "host", "dmabuf" }, c.src_memory);
    r.Frame(dst, "preprocess.dst", { "rgb888", "bgr888" }, c.dst);
    if (!r.err.ok()) {
        return r.err;
    }
    if (!c.input_path.empty() && (Child(src, "width") || Child(src, "height") || Child(src, "format"))) {
        return Status::InvalidArgument("bench.input conflicts with preprocess.src width/height/format");
    }
    if (c.src_memory == "dmabuf" && c.backends == "cpu") {
        return Status::InvalidArgument("preprocess.src.memory=dmabuf requires RGA backend");
    }
    if (c.input_path.empty()) {
        if (Status st = CheckFrameSpec("preprocess.src", c.src); !st.ok()) {
            return st;
        }
    }
    return CheckDistinctIO(c.input_path, c.output_path);
}

Status ParseBenchScheduler(Reader& r, const YAML::Node& root, BenchSchedulerConfig& c) {
    const YAML::Node m = Child(root, "model"), p = Child(root, "preprocess"), src = Child(p, "src");
    const YAML::Node s = Child(root, "scheduler"), b = Child(root, "bench"), burst = Child(b, "burst"), mock = Child(b, "mock");

    c.backend = EDGEFLOW_WITH_RKNN ? "rknn" : "mock";
    r.Enum(m, "model", "backend", { "rknn", "mock" }, c.backend);
    r.Str(m, "model", "path", c.model_path, /*allow_empty=*/true);
    r.Sha256(m, "model", "sha256", c.expected_sha256);
    r.Enum(m, "model", "output_mode", { "float", "native" }, c.output_mode);
    r.Bool(m, "model", "zero_copy", c.zero_copy);
    r.Bool(m, "model", "bind_native_outputs", c.bind_native_outputs);
    r.Num<std::uint64_t>(m, "model", "run_timeout_ms", 0, kMaxTimeoutMs, c.run_timeout_ms);

    r.Enum(p, "preprocess", "backend", { "auto", "rga", "cpu" }, c.preprocess);
    r.Enum(p, "preprocess", "resize", { "auto", "stretch", "letterbox" }, c.resize);
    r.Frame(src, "preprocess.src", { "rgb888", "bgr888", "rgba8888", "nv12" }, c.src);
    r.Enum(src, "preprocess.src", "memory", { "host", "dmabuf" }, c.src_memory);

    std::string npu_mode = "dual_core";
    std::size_t workers = 0;
    r.Enum(s, "scheduler", "npu_mode", { "core0_1", "dual_core", "auto" }, npu_mode);
    r.Num<std::size_t>(s, "scheduler", "workers", 1, 32, workers);
    r.Enum(s, "scheduler", "context_mode", { "dup", "dual_init" }, c.context_mode);
    r.Num<std::size_t>(s, "scheduler", "queue_size", 1, 65536, c.queue_size);
    r.Enum(s, "scheduler", "backpressure", { "block", "reject", "drop_oldest", "drop_newest" }, c.backpressure);
    r.Num<std::uint64_t>(s, "scheduler", "deadline_ms", 0, kMaxTimeoutMs, c.deadline_ms);

    r.Enum(b, "bench", "workload", { "sustained", "burst" }, c.workload);
    r.Num<std::size_t>(b, "bench", "streams", 1, 64, c.streams);
    r.Num<std::size_t>(b, "bench", "inflight", 0, 1024, c.inflight_per_stream);
    r.Num<std::uint32_t>(b, "bench", "high_priority_pct", 0, 50, c.high_priority_pct);
    r.Num<std::size_t>(b, "bench", "warmup", 0, kMaxCount, c.warmup);
    r.Num<std::size_t>(b, "bench", "requests", 1, kMaxCount, c.requests);
    r.Str(b, "bench", "output", c.output_path, /*allow_empty=*/true);
    r.Num<double>(burst, "bench.burst", "steady_fps", 0.0, 100'000.0, c.steady_fps, /*lo_open=*/true);
    r.Num<double>(burst, "bench.burst", "burst_fps", 0.0, 100'000.0, c.burst_fps, /*lo_open=*/true);
    r.Num<std::uint64_t>(burst, "bench.burst", "steady_ms", 1, kMaxDurationMs, c.steady_ms);
    r.Num<std::uint64_t>(burst, "bench.burst", "burst_ms", 1, kMaxDurationMs, c.burst_ms);
    r.Num<std::uint64_t>(burst, "bench.burst", "recovery_ms", 1, kMaxDurationMs, c.recovery_ms);
    r.Num<std::uint64_t>(mock, "bench.mock", "delay_us", 0, 10'000'000, c.mock_delay_us);
    r.Num<std::uint32_t>(mock, "bench.mock", "dst_size", 16, 2048, c.mock_dst_size);

    if (!r.err.ok()) {
        return r.err;
    }

    // 解析或展开逐 Worker 核掩码 (core_masks 与 npu_mode/workers 互斥)
    if (const YAML::Node cm = Child(s, "core_masks"); cm) {
        if (Child(s, "npu_mode") || Child(s, "workers")) {
            return Status::InvalidArgument("scheduler.core_masks conflicts with scheduler.npu_mode and scheduler.workers");
        }
        if (!cm.IsSequence() || cm.size() == 0 || cm.size() > 32) {
            return Status::InvalidArgument("scheduler.core_masks must be a sequence of 1..32 items");
        }
        for (const auto& item : cm) {
            if (!item.IsScalar() || !OneOf(item.Scalar(), { "auto", "0", "1", "0_1" })) {
                return Status::InvalidArgument("scheduler.core_masks contains invalid core mask");
            }
            c.core_masks.push_back(item.Scalar());
        }
    } else {
        const std::size_t n = (workers != 0) ? workers : (npu_mode == "core0_1" ? 1 : 2);
        for (std::size_t i = 0; i < n; ++i) {
            c.core_masks.emplace_back(npu_mode == "core0_1" ? "0_1" : (npu_mode == "auto" ? "auto" : (i % 2 == 0 ? "0" : "1")));
        }
    }

    const bool is_mock = (c.backend == "mock");
    if (!is_mock && c.model_path.empty()) {
        c.model_path = SystemProbe::kDefaultModelPath;
    }
    if (c.preprocess.empty()) {
        c.preprocess = (!is_mock && (EDGEFLOW_WITH_RGA || c.zero_copy || c.src_memory == "dmabuf")) ? "rga" : "cpu";
    }
    if (c.src_memory.empty()) {
        c.src_memory = (!is_mock && EDGEFLOW_WITH_RGA && c.preprocess != "cpu") ? "dmabuf" : "host";
    }
    if (Status st = CheckFrameSpec("preprocess.src", c.src); !st.ok()) {
        return st;
    }
    if ((c.zero_copy || c.src_memory == "dmabuf") && c.preprocess == "cpu") {
        return Status::InvalidArgument("zero_copy and dmabuf require RGA preprocessing");
    }
    if (c.bind_native_outputs && (is_mock || c.output_mode != "native" || !c.zero_copy)) {
        return Status::InvalidArgument("model.bind_native_outputs=true requires rknn + native + zero_copy=true");
    }
    if (c.workload == "burst" && c.burst_fps < c.steady_fps) {
        return Status::InvalidArgument("bench.burst.burst_fps must be >= steady_fps");
    }
    return Status::Ok();
}

} // namespace

// ==================== 公共入口 ====================

Status LoadConfigFromFile(const std::string& path, ScenarioConfig& out) {
    if (path.empty()) {
        return Status::InvalidArgument("config path must not be empty");
    }
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        return ec ? Status::IoError("cannot stat config: " + ec.message()) : Status::NotFound("config file does not exist: " + path);
    }
    if (!fs::is_regular_file(path, ec) || ec) {
        return ec ? Status::IoError("cannot inspect config: " + ec.message()) : Status::InvalidArgument("config path is not a regular file: " + path);
    }
    const auto size = fs::file_size(path, ec);
    if (ec || size > kMaxConfigFileBytes) {
        return ec ? Status::IoError("cannot read config size: " + ec.message()) : Status::InvalidArgument("config file exceeds 1 MiB limit: " + path);
    }
    std::ifstream in(path, std::ios::binary);
    std::string content(static_cast<std::size_t>(size), '\0');
    if (!in || (size > 0 && !in.read(content.data(), static_cast<std::streamsize>(size)))) {
        return Status::IoError("cannot read config file: " + path);
    }
    return LoadConfigFromString(content, out, path);
}

Status LoadConfigFromString(std::string_view yaml_text, ScenarioConfig& out, std::string_view source) {
    try {
        const YAML::Node root = YAML::Load(std::string(yaml_text));
        if (!root || root.IsNull()) {
            return Status::InvalidArgument(std::string(source) + ": config is empty");
        }
        Reader r{ std::string(source) };
        r.Keys(root, "", { "version", "model", "preprocess", "postprocess", "scheduler", "infer", "bench" });
        r.Keys(Child(root, "model"), "model", { "path", "sha256", "backend", "core_mask", "output_mode", "zero_copy", "bind_native_outputs", "run_timeout_ms" });
        r.Keys(Child(root, "preprocess"), "preprocess", { "backend", "resize", "src", "dst" });
        r.Keys(Child(Child(root, "preprocess"), "src"), "preprocess.src", { "width", "height", "format", "memory" });
        r.Keys(Child(Child(root, "preprocess"), "dst"), "preprocess.dst", { "width", "height", "format" });
        r.Keys(Child(root, "postprocess"), "postprocess", { "task", "topk", "conf_threshold", "iou_threshold" });
        r.Keys(Child(root, "scheduler"), "scheduler", { "npu_mode", "workers", "core_masks", "context_mode", "queue_size", "backpressure", "deadline_ms" });
        r.Keys(Child(root, "infer"), "infer", { "input", "warmup", "runs" });
        r.Keys(Child(root, "bench"), "bench", { "target", "input", "output", "backends", "warmup", "runs", "requests", "workload", "streams", "inflight", "high_priority_pct", "burst", "mock" });
        r.Keys(Child(Child(root, "bench"), "burst"), "bench.burst", { "steady_fps", "burst_fps", "steady_ms", "burst_ms", "recovery_ms" });
        r.Keys(Child(Child(root, "bench"), "mock"), "bench.mock", { "delay_us", "dst_size" });

        std::uint32_t ver = 0;
        r.Num<std::uint32_t>(root, "", "version", 1, 1000, ver);
        if (!r.err.ok()) {
            return r.err;
        }
        if (ver != kConfigSchemaVersion) {
            return Status::InvalidArgument(std::string(source) + ": version must be " + std::to_string(kConfigSchemaVersion));
        }

        auto parse_as = [&](auto cfg, auto fn) -> Status {
            Status st = fn(r, root, cfg);
            if (st.ok()) {
                out = std::move(cfg);
            }
            return st;
        };

        const bool has_infer = Child(root, "infer").IsDefined();
        const bool has_bench = Child(root, "bench").IsDefined();
        if (has_infer && has_bench) {
            return Status::InvalidArgument(std::string(source) + ": 'infer' and 'bench' sections are mutually exclusive");
        }
        if (has_infer) {
            return parse_as(InferConfig{}, ParseInfer);
        }
        if (has_bench) {
            std::string target;
            r.Enum(Child(root, "bench"), "bench", "target", { "rknn", "preprocess", "scheduler" }, target);
            if (!r.err.ok()) {
                return r.err;
            }
            if (target == "rknn") {
                return parse_as(BenchRknnConfig{}, ParseBenchRknn);
            }
            if (target == "preprocess") {
                return parse_as(BenchPreprocessConfig{}, ParseBenchPreprocess);
            }
            if (target == "scheduler") {
                return parse_as(BenchSchedulerConfig{}, ParseBenchScheduler);
            }
            return Status::InvalidArgument(std::string(source) + ": bench.target is required (rknn | preprocess | scheduler)");
        }

        DoctorConfig cfg{ SystemProbe::kDefaultModelPath };
        r.Str(Child(root, "model"), "model", "path", cfg.model_path, /*allow_empty=*/true);
        if (!r.err.ok()) {
            return r.err;
        }
        if (cfg.model_path.empty()) {
            cfg.model_path = SystemProbe::kDefaultModelPath;
        }
        out = std::move(cfg);
        return Status::Ok();
    } catch (const YAML::Exception& e) {
        return Status::InvalidArgument(std::string(source) + ": YAML error: " + e.msg);
    }
}

const char* ConfigScenarioName(const ScenarioConfig& cfg) noexcept {
    static constexpr const char* kNames[] = { "doctor", "infer", "bench/rknn", "bench/preprocess", "bench/scheduler" };
    return (cfg.index() < 5) ? kNames[cfg.index()] : "unknown";
}

} // namespace edgeflow
