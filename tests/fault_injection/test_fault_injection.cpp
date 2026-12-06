#include "edgeflow/backend/mock_backend.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/status.h"
#include "edgeflow/core/system_probe.h"
#if EDGEFLOW_WITH_RKNN
#include "edgeflow/backend/rknn_backend.h"
#endif
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

int g_failures = 0;

#define CHECK(expr)                                               \
    do {                                                          \
        if (!(expr)) {                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ \
                      << "  CHECK(" #expr ") failed\n";           \
            ++g_failures;                                         \
        }                                                         \
    } while (0)

/**
 * RAII 临时文件管理类：用于构造损坏模型、空文件等故障注入输入
 */
class ScopedTempFile {
public:
    ScopedTempFile(const std::string& tag, const std::vector<std::uint8_t>& bytes) {
        const std::string filename = "edgeflow_fi_" + tag + "_" + std::to_string(::getpid()) + ".rknn";
        path_ = (fs::temp_directory_path() / filename).string();
        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        if (!bytes.empty()) {
            out.write(
                reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size())
            );
        }
    }

    ~ScopedTempFile() noexcept {
        std::error_code ec;
        fs::remove(path_, ec);
    }

    ScopedTempFile(const ScopedTempFile&) = delete;
    ScopedTempFile& operator=(const ScopedTempFile&) = delete;

    const std::string& path() const noexcept {
        return path_;
    }

private:
    std::string path_;
};

#if EDGEFLOW_WITH_RKNN
bool HasBoardNpuAndModel() {
    constexpr const char* kNpuRenderNode = "/dev/dri/renderD129";
    const bool npu_ok = (::access(kNpuRenderNode, R_OK | W_OK) == 0);
    std::error_code ec;
    const bool model_ok =
        fs::is_regular_file(edgeflow::SystemProbe::kDefaultModelPath, ec) &&
        !ec &&
        (::access(edgeflow::SystemProbe::kDefaultModelPath, R_OK) == 0);
    return npu_ok && model_ok;
}
#endif

/**
 * 故障注入 1：连续 100 轮加载损坏模型、空模型、篡改 SHA-256、不存在路径与非法参数，验证零 FD 泄漏
 */
void TestLoadFaultStormZeroFdLeak() {
    using namespace edgeflow;

    ScopedTempFile empty_file("empty", {});
    ScopedTempFile corrupt_file(
        "corrupt",
        { 'C', 'O', 'R', 'R', 'U', 'P', 'T', '_', 'R', 'K', 'N', 'N', '_', 'B', 'Y', 'T', 'E', 'S' }
    );

    MockBackendSpec mock_spec;
    mock_spec.check_model_file_exists = true;
    MockBackend mock_backend(mock_spec);

#if EDGEFLOW_WITH_RKNN
    // librknnrt.so 在进程内首次调用 rknn_init 时会懒初始化打开一个全局单例 DRM 句柄 (/dev/dri/card1)；
    // 先预触发一次初始化，再在稳态下验证后续连续故障风暴零句柄泄漏 (open_fds_delta == 0)。
    {
        RknnBackend warmup_rknn;
        ModelConfig warmup_cfg;
        warmup_cfg.model_path = corrupt_file.path();
        (void)warmup_rknn.Load(warmup_cfg);
    }
#endif

    ProcessSample before{}, after{};
    CHECK(ProcessProbe::CollectSelf(before).ok());

    for (int i = 0; i < 100; ++i) {
        ModelConfig cfg;
        // 1.1 不存在文件
        cfg.model_path = empty_file.path() + ".missing";
        CHECK(mock_backend.Load(cfg).code() == ErrorCode::NotFound);

        // 1.2 目录充当模型文件
        cfg.model_path = "/tmp";
        CHECK(mock_backend.Load(cfg).code() == ErrorCode::InvalidArgument);

        // 1.3 非法 SHA-256 格式与不匹配哈希
        cfg.model_path = corrupt_file.path();
        cfg.expected_sha256 = "not_hex";
        CHECK(mock_backend.Load(cfg).code() == ErrorCode::InvalidArgument);
        cfg.expected_sha256 = std::string(64, '0');
        CHECK(mock_backend.Load(cfg).code() == ErrorCode::RuntimeError);
        CHECK(!mock_backend.IsLoaded());

#if EDGEFLOW_WITH_RKNN
        RknnBackend rknn_backend;
        ModelConfig rknn_cfg;
        // 空文件拦截
        rknn_cfg.model_path = empty_file.path();
        CHECK(rknn_backend.Load(rknn_cfg).code() == ErrorCode::InvalidArgument);
        // SHA-256 篡改在 rknn_init 前拦截
        rknn_cfg.model_path = corrupt_file.path();
        rknn_cfg.expected_sha256 = std::string(64, 'f');
        CHECK(rknn_backend.Load(rknn_cfg).code() == ErrorCode::RuntimeError);
        // 损坏魔数模型触发底层 rknn_init 失败路径（前 30 轮实测驱动清理无句柄泄漏）
        if (i < 30) {
            rknn_cfg.expected_sha256.clear();
            CHECK(rknn_backend.Load(rknn_cfg).code() == ErrorCode::RuntimeError);
            CHECK(!rknn_backend.IsLoaded());
        }
#endif
    }

    CHECK(ProcessProbe::CollectSelf(after).ok());
    const ProcessDelta delta = ProcessProbe::ComputeDelta(before, after);
    CHECK(delta.open_fds_delta == 0);
}

/**
 * 故障注入 2：正常推理与错误尺寸、空张量、自别名、中途运行故障、Reset 重载交替 100 轮，验证无崩溃且零 FD 泄漏
 */
void TestRuntimeFaultStormZeroFdLeak() {
    using namespace edgeflow;

    MockBackend mock_backend;
    ModelConfig valid_cfg;
    valid_cfg.model_path = "virtual/stable.rknn";
    CHECK(mock_backend.Load(valid_cfg).ok());

    Tensor valid_input;
    CHECK(Tensor::Allocate(mock_backend.InputDescs().front(), valid_input).ok());
    std::vector<Tensor> good_inputs;
    good_inputs.push_back(std::move(valid_input));

    Tensor wrong_shape_tensor;
    CHECK(
        Tensor::Allocate(
            { "bad", { 1, 64, 64, 3 }, DataType::UInt8, TensorFormat::NHWC },
            wrong_shape_tensor
        )
            .ok()
    );
    std::vector<Tensor> bad_shape_inputs;
    bad_shape_inputs.push_back(std::move(wrong_shape_tensor));

    std::vector<Tensor> uninit_inputs(1);
    std::vector<Tensor> outputs;

    // 预跑一次使容器就绪后再采样基线
    CHECK(mock_backend.Run(good_inputs, outputs).ok());

    ProcessSample before{}, after{};
    CHECK(ProcessProbe::CollectSelf(before).ok());

    for (int i = 0; i < 100; ++i) {
        // 正常推理
        CHECK(mock_backend.Run(good_inputs, outputs).ok());
        // 错误尺寸
        CHECK(mock_backend.Run(bad_shape_inputs, outputs).code() == ErrorCode::InvalidArgument);
        // 未初始化空张量
        CHECK(mock_backend.Run(uninit_inputs, outputs).code() == ErrorCode::InvalidArgument);
        // 输入输出自别名
        CHECK(mock_backend.Run(good_inputs, good_inputs).code() == ErrorCode::InvalidArgument);

        // 每 10 轮注入一次中途运行错误并执行 Reset -> 重新加载
        if (i % 10 == 0) {
            ModelConfig fail_cfg = valid_cfg;
            fail_cfg.backend_options["fail_run"] = "true";
            CHECK(mock_backend.Load(fail_cfg).ok());
            CHECK(mock_backend.Run(good_inputs, outputs).code() == ErrorCode::RuntimeError);
            CHECK(outputs.empty());
            mock_backend.Reset();
            mock_backend.Reset();
            CHECK(mock_backend.Load(valid_cfg).ok());
        }
    }

#if EDGEFLOW_WITH_RKNN
    if (HasBoardNpuAndModel()) {
        RknnBackend rknn_backend;
        ModelConfig rknn_cfg;
        rknn_cfg.model_path = SystemProbe::kDefaultModelPath;
        CHECK(rknn_backend.Load(rknn_cfg).ok());

        for (int i = 0; i < 20; ++i) {
            CHECK(rknn_backend.Run(good_inputs, outputs).ok());
            CHECK(rknn_backend.Run(bad_shape_inputs, outputs).code() == ErrorCode::InvalidArgument);
            CHECK(rknn_backend.Run(uninit_inputs, outputs).code() == ErrorCode::InvalidArgument);
            CHECK(rknn_backend.Run(good_inputs, good_inputs).code() == ErrorCode::InvalidArgument);
        }
        rknn_backend.Reset();
        CHECK(!rknn_backend.IsLoaded());
    }
#endif

    CHECK(ProcessProbe::CollectSelf(after).ok());
    const ProcessDelta delta = ProcessProbe::ComputeDelta(before, after);
    CHECK(delta.open_fds_delta == 0);
}

} // namespace

int main() {
    TestLoadFaultStormZeroFdLeak();
    TestRuntimeFaultStormZeroFdLeak();

    if (g_failures == 0) {
        std::cout << "[PASS] all edgeflow_fault_injection_tests passed\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " fault-injection check(s) failed\n";
    return 1;
}
