#include "edgeflow/core/config.h"
#include "edgeflow/core/system_probe.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <unistd.h>

namespace {

using namespace edgeflow;
namespace fs = std::filesystem;

int g_failures = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

Status Load(const std::string& text, ScenarioConfig& cfg) {
    return LoadConfigFromString(text, cfg, "test.yaml");
}

// 断言配置返回 InvalidArgument, 且报错包含预期关键字
bool Rejects(const std::string& text, const char* needle) {
    ScenarioConfig cfg;
    const Status st = Load(text, cfg);
    if (st.ok()) {
        std::fprintf(stderr, "  expected rejection, got OK for:\n%s\n", text.c_str());
        return false;
    }
    if (st.code() != ErrorCode::InvalidArgument || st.message().find(needle) == std::string::npos) {
        std::fprintf(stderr, "  unexpected error: '%s' (want '%s')\n", st.message().c_str(), needle);
        return false;
    }
    return true;
}

const std::string kRknnModel = "version: 1\nmodel:\n  path: m.rknn\n";
const std::string kSchedBench = "bench:\n  target: scheduler\n";

void TestValidInferAndDefaults() {
    ScenarioConfig cfg;
    CHECK(Load(R"(version: 1
model:
  path: ./models/yolov8n.rknn
  sha256: ""
  output_mode: native
  zero_copy: true
preprocess:
  backend: rga
  resize: letterbox
postprocess:
  task: detect
  conf_threshold: 0.3
  iou_threshold: 0.5
infer:
  input: ./models/bus.jpg
  runs: 5
)",
               cfg)
              .ok());
    CHECK(std::string(ConfigScenarioName(cfg)) == "infer");
    const auto* r = std::get_if<InferConfig>(&cfg);
    CHECK(r != nullptr);
    if (r) {
        CHECK(r->model_path == "./models/yolov8n.rknn");
        CHECK(r->expected_sha256.empty());
        CHECK(r->input_path == "./models/bus.jpg");
        CHECK(r->zero_copy && r->runs == 5 && r->warmup == 0);
        CHECK(r->output_mode == "native" && r->task == "detect");
        CHECK(std::fabs(r->conf_threshold - 0.3f) < 1e-6f);
        CHECK(std::fabs(r->iou_threshold - 0.5f) < 1e-6f);
    }

    // 省略 model.path 时回退默认模型路径
    ScenarioConfig minimal;
    CHECK(Load("version: 1\ninfer:\n  input: dog.jpg\n", minimal).ok());
    const auto* mr = std::get_if<InferConfig>(&minimal);
    CHECK(mr != nullptr && mr->model_path == SystemProbe::kDefaultModelPath);
    CHECK(mr && mr->output_mode == "float" && mr->runs == 1 && mr->topk == 5);
}

void TestUnknownFieldsAndDocumentChecks() {
    CHECK(Rejects("version: 1\npostprocess:\n  conf_thres: 0.25\n", "test.yaml:3: postprocess.conf_thres: unknown field"));
    CHECK(Rejects("version: 1\nschedular:\n  workers: 2\n", "test.yaml:2: schedular: unknown field"));
    CHECK(Rejects("version: 1\npreprocess:\n  src:\n    widht: 1280\n", "preprocess.src.widht: unknown field"));
    CHECK(Rejects("", "config is empty"));
    CHECK(Rejects("# comment only\n", "config is empty"));
    CHECK(Rejects("- a\n- b\n", "expected mapping"));
    CHECK(Rejects("model:\n  path: a\n", "version must be 1"));
    CHECK(Rejects("version: 2\n", "version must be 1"));
    CHECK(Rejects("version: 1\nmodel: [\n", "YAML error"));
    CHECK(Rejects("version: 1\ninfer:\n  input: a.jpg\nbench:\n  target: rknn\n", "mutually exclusive"));
    CHECK(Rejects("version: 1\nbench:\n  runs: 10\n", "bench.target is required"));
}

void TestTypesRangesAndSha256() {
    CHECK(Rejects(kRknnModel + "  zero_copy: \"true\"\ninfer:\n  input: a.jpg\n", "expected true or false"));
    CHECK(Rejects(kRknnModel + "  zero_copy: yes\ninfer:\n  input: a.jpg\n", "expected true or false"));
    CHECK(Rejects(kRknnModel + "infer:\n  input: a.jpg\n  runs: \"5\"\n", "invalid number"));
    CHECK(Rejects(kRknnModel + "infer:\n  input: a.jpg\n  runs: -1\n", "invalid number"));
    CHECK(Rejects(kRknnModel + "infer:\n  input: a.jpg\n  runs: 1.5\n", "invalid number"));
    CHECK(Rejects(kRknnModel + "infer:\n  input: a.jpg\n  runs: 0\n", "out of range"));
    CHECK(Rejects(kRknnModel + "postprocess:\n  conf_threshold: 0.0\ninfer:\n  input: a.jpg\n", "out of range"));
    CHECK(Rejects(kRknnModel + "postprocess:\n  conf_threshold: .nan\ninfer:\n  input: a.jpg\n", "invalid finite number"));
    CHECK(Rejects(kRknnModel + "postprocess:\n  iou_threshold: 1.1\ninfer:\n  input: a.jpg\n", "out of range"));
    CHECK(Rejects(kRknnModel + "  sha256: abc\ninfer:\n  input: a.jpg\n", "64 characters"));

    // 合法大写 SHA-256 自动转小写
    ScenarioConfig cfg;
    const std::string upper_hex(64, 'A');
    const std::string lower_hex(64, 'a');
    CHECK(Load("version: 1\nmodel:\n  sha256: " + upper_hex + "\ninfer:\n  input: a.jpg\n", cfg).ok());
    const auto* r = std::get_if<InferConfig>(&cfg);
    CHECK(r != nullptr && r->expected_sha256 == lower_hex);
}

void TestInferAndBenchRknnRules() {
    CHECK(Rejects(kRknnModel + "infer:\n  runs: 1\n", "infer.input is required"));
    CHECK(Rejects(kRknnModel + "  zero_copy: true\npreprocess:\n  backend: cpu\ninfer:\n  input: a.jpg\n", "RGA preprocessing"));

    for (const char* v : { "0", "\"0\"", "1", "0_1", "auto" }) {
        ScenarioConfig cfg;
        CHECK(Load(kRknnModel + "  core_mask: " + v + "\nbench:\n  target: rknn\n  output: \"\"\n", cfg).ok());
        const auto* r = std::get_if<BenchRknnConfig>(&cfg);
        CHECK(r != nullptr && r->runs == 10000 && r->warmup == 20 && r->output_path.empty());
    }
    CHECK(Rejects(kRknnModel + "  core_mask: 2\nbench:\n  target: rknn\n", "invalid value '2'"));
}

void TestBenchPreprocessRules() {
    ScenarioConfig cfg;
    CHECK(Load(R"(version: 1
preprocess:
  resize: letterbox
  src:
    width: 1920
    height: 1080
    format: nv12
    memory: dmabuf
  dst:
    width: 640
    height: 640
    format: rgb888
bench:
  target: preprocess
  backends: both
  warmup: 20
  runs: 500
)",
               cfg)
              .ok());
    const auto* r = std::get_if<BenchPreprocessConfig>(&cfg);
    CHECK(r != nullptr);
    if (r) {
        CHECK(r->backends == "both" && r->resize == "letterbox" && r->runs == 500);
        CHECK(r->src.width == 1920 && r->src.format == "nv12" && r->src_memory == "dmabuf");
        CHECK(r->dst.width == 640 && r->dst.format == "rgb888");
    }

    CHECK(Rejects("version: 1\npreprocess:\n  src:\n    width: 1280\nbench:\n  target: preprocess\n  input: a.jpg\n", "conflicts"));
    CHECK(Rejects("version: 1\npreprocess:\n  src:\n    memory: dmabuf\nbench:\n  target: preprocess\n  backends: cpu\n", "requires RGA"));
    CHECK(Rejects("version: 1\npreprocess:\n  resize: auto\nbench:\n  target: preprocess\n", "invalid value 'auto'"));
}

void TestBenchSchedulerRules() {
    // 1. 4W 双核持续压测配置
    {
        ScenarioConfig cfg;
        CHECK(Load(R"(version: 1
model:
  path: ./models/yolov8n.rknn
  backend: rknn
  output_mode: native
  zero_copy: true
  bind_native_outputs: true
  run_timeout_ms: 0
preprocess:
  backend: rga
  resize: auto
  src:
    width: 1920
    height: 1080
    format: nv12
    memory: dmabuf
scheduler:
  npu_mode: dual_core
  workers: 4
  context_mode: dup
  queue_size: 32
  backpressure: block
  deadline_ms: 0
bench:
  target: scheduler
  workload: sustained
  streams: 4
  inflight: 4
  warmup: 40
  requests: 5000
  output: ./benchmarks/b5.json
)",
                   cfg)
                  .ok());
        const auto* r = std::get_if<BenchSchedulerConfig>(&cfg);
        CHECK(r != nullptr && r->backend == "rknn" && r->core_masks.size() == 4);
        if (r && r->core_masks.size() == 4) {
            CHECK(r->core_masks[0] == "0" && r->core_masks[1] == "1" && r->core_masks[2] == "0" && r->core_masks[3] == "1");
            CHECK(r->run_timeout_ms == 0 && r->bind_native_outputs && r->zero_copy);
            CHECK(r->requests == 5000 && r->warmup == 40);
        }
    }

    // 2. core0_1 默认 1 Worker, Burst + 显式 core_masks, Mock 模式
    {
        ScenarioConfig cfg;
        CHECK(Load(kRknnModel + "  backend: rknn\nscheduler:\n  npu_mode: core0_1\n" + kSchedBench, cfg).ok());
        const auto* r = std::get_if<BenchSchedulerConfig>(&cfg);
        CHECK(r != nullptr && r->core_masks.size() == 1 && r->core_masks[0] == "0_1");
    }
    {
        ScenarioConfig cfg;
        CHECK(Load(kRknnModel + R"(  backend: rknn
scheduler:
  core_masks: ["0", "1"]
  backpressure: drop_oldest
  deadline_ms: 120
bench:
  target: scheduler
  workload: burst
  high_priority_pct: 15
  burst:
    steady_fps: 80
    burst_fps: 320
    steady_ms: 5000
    burst_ms: 12000
    recovery_ms: 8000
)",
                   cfg)
                  .ok());
        const auto* r = std::get_if<BenchSchedulerConfig>(&cfg);
        CHECK(r != nullptr && r->core_masks.size() == 2 && r->workload == "burst" && r->high_priority_pct == 15);
        CHECK(r && r->steady_fps == 80.0 && r->burst_fps == 320.0 && r->recovery_ms == 8000);
    }
    {
        ScenarioConfig cfg;
        CHECK(Load("version: 1\nmodel:\n  backend: mock\nbench:\n  target: scheduler\n  inflight: 0\n  mock:\n    delay_us: 200\n    dst_size: 32\n", cfg).ok());
        const auto* r = std::get_if<BenchSchedulerConfig>(&cfg);
        CHECK(r != nullptr && r->backend == "mock" && r->inflight_per_stream == 0 && r->mock_delay_us == 200 && r->mock_dst_size == 32);
    }

    // 3. 互斥与范围拦截
    CHECK(Rejects(kRknnModel + "  backend: rknn\nscheduler:\n  core_masks: [\"0\"]\n  workers: 2\n" + kSchedBench, "conflicts"));
    CHECK(Rejects(kRknnModel + "  backend: rknn\nscheduler:\n  core_masks: [\"0\"]\n  npu_mode: auto\n" + kSchedBench, "conflicts"));
    CHECK(Rejects(kRknnModel + "  backend: rknn\n  output_mode: native\n  bind_native_outputs: true\n" + kSchedBench, "zero_copy=true"));
    CHECK(Rejects(kRknnModel + "  backend: rknn\npreprocess:\n  backend: cpu\n  src:\n    memory: dmabuf\n" + kSchedBench, "RGA preprocessing"));
    CHECK(Rejects(kRknnModel + "  backend: rknn\n" + kSchedBench + "  high_priority_pct: 51\n", "out of range"));
    CHECK(Rejects(kRknnModel + "  backend: rknn\n" + kSchedBench + "  workload: burst\n  burst:\n    steady_fps: 100\n    burst_fps: 50\n", "burst_fps must be >="));
    CHECK(Rejects(kRknnModel + "  backend: rknn\npreprocess:\n  src:\n    width: 1281\n" + kSchedBench, "even width and height"));
}

void TestFileLoadingAndSameIoProtection() {
    ScenarioConfig cfg;
    CHECK(Load(kRknnModel + "infer:\n  input: a.jpg\n", cfg).ok());
    CHECK(LoadConfigFromFile("/nonexistent/edgeflow_missing.yaml", cfg).code() == ErrorCode::NotFound);
    CHECK(LoadConfigFromFile("/tmp", cfg).code() == ErrorCode::InvalidArgument);
    CHECK(LoadConfigFromFile("", cfg).code() == ErrorCode::InvalidArgument);
    CHECK(std::holds_alternative<InferConfig>(cfg)); // 失败不污染原对象

    const fs::path tmp_file = fs::temp_directory_path() / ("edgeflow_cfg_same_" + std::to_string(::getpid()) + ".tmp");
    {
        std::ofstream out(tmp_file);
        out << "test";
    }
    ScenarioConfig same_io;
    CHECK(Load("version: 1\nbench:\n  target: preprocess\n  backends: cpu\n  input: " + tmp_file.string() + "\n  output: " + tmp_file.string() + "\n", same_io).code() == ErrorCode::InvalidArgument);
    std::error_code ec;
    fs::remove(tmp_file, ec);
}

} // namespace

int main() {
    TestValidInferAndDefaults();
    TestUnknownFieldsAndDocumentChecks();
    TestTypesRangesAndSha256();
    TestInferAndBenchRknnRules();
    TestBenchPreprocessRules();
    TestBenchSchedulerRules();
    TestFileLoadingAndSameIoProtection();

    if (g_failures != 0) {
        std::fprintf(stderr, "[FAIL] %d config test check(s) failed\n", g_failures);
        return 1;
    }
    std::puts("[PASS] all edgeflow_config_tests passed");
    return 0;
}
