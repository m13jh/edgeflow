#include "edgeflow/backend/rknn_backend.h"
#include "edgeflow/backend/rknn_context.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/image_io.h"
#include "edgeflow/core/process_probe.h"
#include "edgeflow/core/sha256.h"
#include "edgeflow/core/status.h"
#include "edgeflow/core/system_probe.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <malloc.h>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr const char* kNpuRenderNode = "/dev/dri/renderD129";
constexpr const char* kDogImagePath = "/usr/share/model/dog_224x224.jpg";

int g_failures = 0;

// 轻量断言宏：Release 模式下也不会被 NDEBUG 屏蔽
#define CHECK(expr)                                               \
    do {                                                          \
        if (!(expr)) {                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ \
                      << "  CHECK(" #expr ") failed\n";           \
            ++g_failures;                                         \
        }                                                         \
    } while (0)

/**
 * RAII 临时文件管理类：用于构造空模型、损坏模型等错误注入用例，离开作用域自动清理
 */
class ScopedTempFile {
public:
    /**
     * 在系统临时目录下按标签与进程 PID 创建临时模型文件并写入字节内容
     */
    ScopedTempFile(const std::string& tag, const std::vector<std::uint8_t>& bytes) {
        const std::string filename = "edgeflow_rknn_test_" + tag + "_" + std::to_string(::getpid()) + ".rknn";
        path_ = (fs::temp_directory_path() / filename).string();
        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        if (!bytes.empty()) {
            out.write(
                reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size())
            );
        }
    }

    /**
     * 析构时自动移除临时测试模型文件并忽略删除异常
     */
    ~ScopedTempFile() noexcept {
        std::error_code ec;
        fs::remove(path_, ec);
    }

    ScopedTempFile(const ScopedTempFile&) = delete;
    ScopedTempFile& operator=(const ScopedTempFile&) = delete;

    /**
     * 获取临时测试模型文件的完整路径
     */
    const std::string& path() const noexcept {
        return path_;
    }

private:
    std::string path_;
};

/**
 * 判断当前运行环境是否具备可访问的 RK3576 NPU 设备与默认测试模型
 */
bool HasBoardNpuAndModel() {
    const bool npu_accessible = (::access(kNpuRenderNode, R_OK | W_OK) == 0);
    std::error_code ec;
    const bool model_exists =
        ((fs::is_regular_file(edgeflow::SystemProbe::kDefaultModelPath, ec)) &&
         (!ec) &&
         (::access(edgeflow::SystemProbe::kDefaultModelPath, R_OK) == 0));
    return npu_accessible && model_exists;
}

/**
 * 1. 测试空上下文的默认构造、重复 Reset、空移动以及未加载状态调用拦截
 */
void TestEmptyContextLifecycle() {
    edgeflow::RknnContext ctx;
    CHECK(!ctx.IsLoaded());
    CHECK(ctx.inputs().empty());
    CHECK(ctx.outputs().empty());

    // 空状态下重复调用 Reset() 应当完全幂等、安全
    ctx.Reset();
    ctx.Reset();
    CHECK(!ctx.IsLoaded());

    // 未加载模型时调用查询与推理必须返回 RuntimeError，不能把 0 句柄传给底层 C API
    edgeflow::RknnSdkVersion ver;
    const auto ver_status = ctx.QuerySdkVersion(ver);
    CHECK(!ver_status.ok());
    CHECK(ver_status.code() == edgeflow::ErrorCode::RuntimeError);

    const std::vector<edgeflow::Tensor> inputs;
    std::vector<edgeflow::Tensor> outputs;
    const auto run_status = ctx.RunTensors(inputs, outputs);
    CHECK(!run_status.ok());
    CHECK(run_status.code() == edgeflow::ErrorCode::RuntimeError);

    // 空对象的移动构造与移动赋值
    edgeflow::RknnContext moved_ctor(std::move(ctx));
    CHECK(!moved_ctor.IsLoaded());
    edgeflow::RknnContext moved_assign;
    moved_assign = std::move(moved_ctor);
    CHECK(!moved_assign.IsLoaded());
}

/**
 * 2. 测试 LoadFromFile 的文件系统校验与损坏模型错误注入
 */
void TestLoadFromFileErrorPaths() {
    edgeflow::RknnContext ctx;

    // 2.1 空路径 -> InvalidArgument
    const auto empty_path_status = ctx.LoadFromFile("");
    CHECK(!empty_path_status.ok());
    CHECK(empty_path_status.code() == edgeflow::ErrorCode::InvalidArgument);
    CHECK(!ctx.IsLoaded());

    // 2.2 不存在的文件 -> NotFound
    const auto missing_status = ctx.LoadFromFile("/tmp/edgeflow_nonexistent_model_99999.rknn");
    CHECK(!missing_status.ok());
    CHECK(missing_status.code() == edgeflow::ErrorCode::NotFound);
    CHECK(!ctx.IsLoaded());

    // 2.3 传入目录而非普通文件 -> InvalidArgument
    const auto dir_status = ctx.LoadFromFile("/tmp");
    CHECK(!dir_status.ok());
    CHECK(dir_status.code() == edgeflow::ErrorCode::InvalidArgument);
    CHECK(!ctx.IsLoaded());

    // 2.4 0 字节空文件 -> InvalidArgument
    ScopedTempFile zero_model("zero", {});
    const auto zero_status = ctx.LoadFromFile(zero_model.path());
    CHECK(!zero_status.ok());
    CHECK(zero_status.code() == edgeflow::ErrorCode::InvalidArgument);
    CHECK(!ctx.IsLoaded());

    // 2.5 伪造魔数的损坏模型文件 -> rknn_init 拦截并返回 RuntimeError，句柄保持未加载
    const std::vector<std::uint8_t> corrupt_bytes = {
        'B', 'A', 'D', '_', 'R', 'K', 'N', 'N', '_', 'M', 'O', 'D', 'E', 'L'
    };
    ScopedTempFile corrupt_model("corrupt", corrupt_bytes);
    const auto corrupt_status = ctx.LoadFromFile(corrupt_model.path());
    CHECK(!corrupt_status.ok());
    CHECK(corrupt_status.code() == edgeflow::ErrorCode::RuntimeError);
    CHECK(!ctx.IsLoaded());
}

/**
 * 3. 测试板端真实模型加载、RAII 移动语义与强异常安全 (加载失败不破坏原已加载上下文)
 */
void TestBoardModelLifecycleAndMoveSemantics() {
    edgeflow::RknnContext ctx;
    const auto load_status = ctx.LoadFromFile(edgeflow::SystemProbe::kDefaultModelPath);
    CHECK(load_status.ok());
    if (!load_status.ok()) {
        return;
    }
    CHECK(ctx.IsLoaded());
    // 默认不传 expected_sha256 且 compute_sha256=false 时跳过软件 SHA-256 计算
    CHECK(ctx.model_sha256().empty());

    // 显式开启 compute_sha256=true 时计算并返回 64 位模型指纹
    {
        edgeflow::RknnContext hashed_ctx;
        std::string file_sha256;
        CHECK(edgeflow::ComputeFileSha256Hex(edgeflow::SystemProbe::kDefaultModelPath, file_sha256).ok());
        CHECK(hashed_ctx.LoadFromFile(edgeflow::SystemProbe::kDefaultModelPath, "", true).ok());
        CHECK(hashed_ctx.model_sha256() == file_sha256);
    }

    // 3.1 校验 SDK/驱动版本与 MobileNetV1 输入输出张量元数据
    edgeflow::RknnSdkVersion ver;
    const auto ver_status = ctx.QuerySdkVersion(ver);
    CHECK(ver_status.ok());
    CHECK(!ver.api_version.empty());
    CHECK(!ver.drv_version.empty());

    CHECK(ctx.inputs().size() == 1);
    CHECK(ctx.outputs().size() == 1);
    if (ctx.inputs().size() == 1 && ctx.outputs().size() == 1) {
        const auto& in = ctx.inputs()[0];
        const auto& out = ctx.outputs()[0];
        const std::vector<std::uint32_t> expected_dims = { 1, 224, 224, 3 };
        CHECK(in.dims == expected_dims);
        CHECK(in.n_elems == 224U * 224U * 3U);
        CHECK(in.format == "NHWC");
        CHECK(out.n_elems == 1001U);
    }

    // 3.2 移动构造：源对象必须被置空（防止析构时 double-free），新对象接管上下文
    edgeflow::RknnContext moved_ctor(std::move(ctx));
    CHECK(!ctx.IsLoaded());
    CHECK(ctx.inputs().empty());
    CHECK(ctx.outputs().empty());
    CHECK(moved_ctor.IsLoaded());
    CHECK(moved_ctor.inputs().size() == 1);
    CHECK(moved_ctor.outputs().size() == 1);

    // 3.3 移动赋值：新对象接管后依然能正常调用底层 rknn_query
    edgeflow::RknnContext moved_assign;
    moved_assign = std::move(moved_ctor);
    CHECK(!moved_ctor.IsLoaded());
    CHECK(moved_assign.IsLoaded());
    CHECK(moved_assign.QuerySdkVersion(ver).ok());

    // 3.4 强保证验证：在已加载的上下文上加载不存在的模型失败后，原有上下文不应被破坏
    const auto failed_reload =
        moved_assign.LoadFromFile("/tmp/edgeflow_reload_missing_99999.rknn");
    CHECK(!failed_reload.ok());
    CHECK(failed_reload.code() == edgeflow::ErrorCode::NotFound);
    CHECK(moved_assign.IsLoaded());
    CHECK(moved_assign.inputs().size() == 1);

    // 3.5 显式 Reset() 后彻底释放
    moved_assign.Reset();
    CHECK(!moved_assign.IsLoaded());
    CHECK(moved_assign.inputs().empty());
    CHECK(moved_assign.outputs().empty());
}

/**
 * 4. 测试 RunTensors 参数边界拦截与 dog_224x224.jpg 实机推理精度对齐
 */
void TestInferenceValidationAndAccuracy() {
    edgeflow::RknnContext ctx;
    const auto load_status = ctx.LoadFromFile(edgeflow::SystemProbe::kDefaultModelPath);
    CHECK(load_status.ok());
    if (!load_status.ok() || ctx.inputs().empty()) {
        return;
    }

    const auto& input_attr = ctx.inputs()[0];
    const std::size_t expected_bytes = input_attr.n_elems;
    std::vector<edgeflow::Tensor> outputs;

    // 4.1 空输入列表 -> InvalidArgument
    {
        const std::vector<edgeflow::Tensor> empty_inputs;
        const auto status = ctx.RunTensors(empty_inputs, outputs);
        CHECK(!status.ok());
        CHECK(status.code() == edgeflow::ErrorCode::InvalidArgument);
    }

    // 4.2 未初始化空张量 -> InvalidArgument
    {
        std::vector<edgeflow::Tensor> uninit_inputs(1);
        const auto status = ctx.RunTensors(uninit_inputs, outputs);
        CHECK(!status.ok());
        CHECK(status.code() == edgeflow::ErrorCode::InvalidArgument);
    }

    // 4.3 尺寸不匹配张量 -> InvalidArgument
    {
        edgeflow::Tensor wrong_tensor;
        const auto alloc_status = edgeflow::Tensor::Allocate(
            { input_attr.name, { 1, 100, 100, 3 }, edgeflow::DataType::UInt8, edgeflow::TensorFormat::NHWC },
            wrong_tensor
        );
        CHECK(alloc_status.ok());
        if (alloc_status.ok()) {
            std::vector<edgeflow::Tensor> wrong_inputs;
            wrong_inputs.push_back(std::move(wrong_tensor));
            const auto status = ctx.RunTensors(wrong_inputs, outputs);
            CHECK(!status.ok());
            CHECK(status.code() == edgeflow::ErrorCode::InvalidArgument);
        }
    }

    // 4.4 实机样本图推理并与 rknn_common_test 基线（Top-1 类别 156，分数 ~0.935）对齐
    std::error_code ec;
    if (!fs::is_regular_file(kDogImagePath, ec) || ec) {
        std::cout << "[SKIP] sample image not found: " << kDogImagePath << '\n';
        return;
    }

    edgeflow::RgbImage dog;
    const auto img_status = edgeflow::LoadJpegRgb24(kDogImagePath, dog);
    CHECK(img_status.ok());
    if (!img_status.ok()) {
        return;
    }
    CHECK(dog.data.size() == expected_bytes);

    edgeflow::Tensor dog_tensor;
    const auto tensor_status = edgeflow::Tensor::FromBytes(
        { input_attr.name,
          { 1, static_cast<std::uint32_t>(dog.height), static_cast<std::uint32_t>(dog.width), 3 },
          edgeflow::DataType::UInt8,
          edgeflow::TensorFormat::NHWC },
        dog.data.data(),
        dog.data.size(),
        dog_tensor
    );
    CHECK(tensor_status.ok());
    if (!tensor_status.ok()) {
        return;
    }

    std::vector<edgeflow::Tensor> inputs;
    inputs.push_back(std::move(dog_tensor));
    const auto infer_status = ctx.RunTensors(inputs, outputs);
    CHECK(infer_status.ok());
    if (!infer_status.ok()) {
        return;
    }

    CHECK(outputs.size() == 1);
    if (outputs.size() == 1) {
        const auto& out_tensor = outputs[0];
        CHECK(out_tensor.Validate().ok());
        CHECK(out_tensor.Desc().NumElements() == 1001U);
        const float* scores = out_tensor.Data<float>();
        CHECK(scores != nullptr);
        if (scores != nullptr && out_tensor.Desc().NumElements() == 1001U) {
            const bool all_finite = std::all_of(scores, scores + 1001U, [](float v) {
                return std::isfinite(v);
            });
            CHECK(all_finite);

            const auto* best_it = std::max_element(scores, scores + 1001U);
            const auto best_index = static_cast<std::size_t>(best_it - scores);
            // 对齐 rknn_common_test 基线：Top-1 为类别 156 (Blenheim spaniel)，置信度约 0.935
            CHECK(best_index == 156U);
            CHECK(*best_it > 0.90f);
        }
    }
}

/** 无需真实 NPU 或模型的 RknnBackend 参数校验。 */
void TestRknnBackendErrorPaths() {
    using namespace edgeflow;
    RknnBackend backend;
    CHECK(!backend.IsLoaded());
    CHECK(backend.InputDescs().empty());
    CHECK(backend.OutputDescs().empty());
    CHECK(backend.Capabilities().backend_name == "rknn");
    std::vector<Tensor> inputs, outputs;
    CHECK(backend.Run(inputs, outputs).code() == ErrorCode::RuntimeError);
    CHECK(backend.Run(inputs, inputs).code() == ErrorCode::InvalidArgument);
    ModelConfig config;
    CHECK(backend.Load(config).code() == ErrorCode::InvalidArgument);
    config.model_path = "/tmp/edgeflow_unloaded_backend_model.rknn";
    config.expected_sha256 = "invalid_hex";
    CHECK(backend.Load(config).code() == ErrorCode::InvalidArgument);
    config.expected_sha256 = std::string(64, 'a');
    CHECK(backend.Load(config).code() == ErrorCode::NotFound);

    ScopedTempFile fake_model("sha_mismatch", { 'R', 'K', 'N', 'N' });
    config.model_path = fake_model.path();
    CHECK(backend.Load(config).code() == ErrorCode::RuntimeError);
    config.expected_sha256.clear();
    config.model_path = "/tmp/edgeflow_unloaded_backend_model.rknn";
    config.backend_options["threads"] = "4";
    CHECK(backend.Load(config).code() == ErrorCode::InvalidArgument);
    config.backend_options.clear();
    config.backend_options["core_mask"] = "99";
    CHECK(backend.Load(config).code() == ErrorCode::InvalidArgument);
    CHECK(!backend.IsLoaded());
    CHECK(backend.InputDescs().empty());
    CHECK(backend.OutputDescs().empty());
}

/** 通过 IInferenceBackend 验证真实 MobileNetV1 推理及失败重载后的可用性。 */
void TestRknnBackendMobileNetInference() {
    using namespace edgeflow;
    RknnBackend backend;
    IInferenceBackend& iface = backend;
    ModelConfig config;
    config.model_path = SystemProbe::kDefaultModelPath;
    std::string expected_model_sha256;
    CHECK(ComputeFileSha256Hex(config.model_path, expected_model_sha256).ok());
    CHECK(!expected_model_sha256.empty());

    // 验证 RknnBackend 默认快速加载跳过 SHA-256, 显式开启 compute_model_sha256 则计算指纹
    CHECK(iface.Load(config).ok());
    CHECK(backend.model_sha256().empty());
    config.compute_model_sha256 = true;
    CHECK(iface.Load(config).ok());
    CHECK(backend.model_sha256() == expected_model_sha256);
    config.compute_model_sha256 = false;

    config.expected_sha256 = expected_model_sha256;
    config.backend_options["core_mask"] = "auto";
    const auto load = iface.Load(config);
    CHECK(load.ok());
    if (!load.ok())
        return;
    CHECK(iface.IsLoaded());
    CHECK(backend.model_sha256() == expected_model_sha256);
    CHECK(iface.InputDescs().size() == 1);
    CHECK(iface.OutputDescs().size() == 1);
    if (iface.InputDescs().size() != 1 || iface.OutputDescs().size() != 1)
        return;
    const std::vector<std::uint32_t> expected_input{ 1, 224, 224, 3 };
    const std::vector<std::uint32_t> expected_output{ 1, 1001 };
    const auto input_desc = iface.InputDescs().front();
    const auto output_desc = iface.OutputDescs().front();
    CHECK(input_desc.dims == expected_input);
    CHECK(input_desc.dtype == DataType::UInt8);
    CHECK(input_desc.fmt == TensorFormat::NHWC);
    CHECK(output_desc.dims == expected_output);
    CHECK(output_desc.dtype == DataType::Float32);

    ModelConfig missing = config;
    missing.model_path = "/tmp/edgeflow_rknn_backend_reload_missing_99999.rknn";
    CHECK(iface.Load(missing).code() == ErrorCode::NotFound);
    ModelConfig tampered = config;
    tampered.expected_sha256.back() = (expected_model_sha256.back() == '0' ? '1' : '0');
    CHECK(iface.Load(tampered).code() == ErrorCode::RuntimeError);
    CHECK(backend.IsLoaded());
    CHECK(backend.model_sha256() == expected_model_sha256);
    CHECK(iface.InputDescs().size() == 1);
    CHECK(iface.OutputDescs().size() == 1);
    if (!backend.IsLoaded() || iface.InputDescs().size() != 1 || iface.OutputDescs().size() != 1)
        return;
    CHECK(iface.InputDescs().front().dims == input_desc.dims);
    CHECK(iface.OutputDescs().front().dims == output_desc.dims);

    std::vector<Tensor> inputs, outputs;
    Tensor wrong;
    const auto bad_alloc = Tensor::Allocate(
        { "images", { 1, 100, 100, 3 }, DataType::UInt8, TensorFormat::NHWC }, wrong
    );
    CHECK(bad_alloc.ok());
    if (!bad_alloc.ok())
        return;
    inputs.push_back(std::move(wrong));
    CHECK(iface.Run(inputs, outputs).code() == ErrorCode::InvalidArgument);
    inputs.clear();

    std::error_code ec;
    if (!fs::is_regular_file(kDogImagePath, ec) || ec) {
        std::cout << "[SKIP] RknnBackend sample image not found: " << kDogImagePath << '\n';
        return;
    }
    RgbImage dog;
    const auto image_status = LoadJpegRgb24(kDogImagePath, dog);
    CHECK(image_status.ok());
    if (!image_status.ok())
        return;
    CHECK(dog.width == 224);
    CHECK(dog.height == 224);
    CHECK(dog.channels == 3);
    CHECK(dog.data.size() == 224U * 224U * 3U);
    if (dog.width != 224 || dog.height != 224 || dog.channels != 3 ||
        dog.data.size() != 224U * 224U * 3U)
        return;
    Tensor image;
    const auto copy = Tensor::FromBytes(
        { input_desc.name, { 1, 224, 224, 3 }, DataType::UInt8, TensorFormat::NHWC },
        dog.data.data(),
        dog.data.size(),
        image
    );
    CHECK(copy.ok());
    if (!copy.ok())
        return;
    inputs.push_back(std::move(image));
    const auto run = iface.Run(inputs, outputs);
    CHECK(run.ok());
    if (!run.ok())
        return;
    CHECK(outputs.size() == 1);
    if (outputs.size() != 1)
        return;
    const auto& output = outputs.front();
    CHECK(output.Validate().ok());
    CHECK(output.Desc().dims == expected_output);
    CHECK(output.Desc().dtype == DataType::Float32);
    CHECK(output.Desc().NumElements() == 1001);
    CHECK(output.SizeBytes() == 1001U * sizeof(float));
    const float* scores = output.Data<float>();
    CHECK(scores != nullptr);
    if (!scores || output.SizeBytes() != 1001U * sizeof(float))
        return;
    const bool finite = std::all_of(scores, scores + 1001, [](float v) {
        return std::isfinite(v);
    });
    CHECK(finite);
    if (!finite)
        return;
    const auto* best = std::max_element(scores, scores + 1001);
    CHECK(static_cast<std::size_t>(best - scores) == 156U);
    CHECK(*best > 0.90f);

    // 连续 20 次实机推理句柄零泄漏验证
    ProcessSample proc_before{}, proc_after{};
    CHECK(ProcessProbe::CollectSelf(proc_before).ok());
    const void* first_ptr = outputs[0].RawData();
    for (int iter = 0; iter < 20; ++iter) {
        CHECK(iface.Run(inputs, outputs).ok());
    }
    CHECK(outputs[0].RawData() == first_ptr);
    CHECK(ProcessProbe::CollectSelf(proc_after).ok());
    const ProcessDelta proc_delta = ProcessProbe::ComputeDelta(proc_before, proc_after);
    CHECK(proc_delta.open_fds_delta == 0);

    iface.Reset();
    CHECK(!iface.IsLoaded());
    CHECK(iface.InputDescs().empty());
    CHECK(iface.OutputDescs().empty());
    CHECK(backend.model_sha256().empty());
}

// 参数和共享熔断器测试不访问 NPU
using namespace edgeflow;

void TestRknnPoolOptionsValidation() {
    RknnPoolConfig cfg;
    cfg.model_config.model_path = "/missing.rknn";
    RknnBackendPool pool;
    RknnBackend backend;
    for (const auto* value : { "", "-1", " 1", "1x", "4294967296", "+1" }) {
        cfg.model_config.backend_options = { { "run_timeout_ms", value } };
        CHECK(RknnBackend::CreatePool(cfg, pool).code() == ErrorCode::InvalidArgument);
        CHECK(backend.Load(cfg.model_config).code() == ErrorCode::InvalidArgument);
    }
    cfg.model_config.backend_options = { { "context_mode", "bad" } };
    CHECK(RknnBackend::CreatePool(cfg, pool).code() == ErrorCode::InvalidArgument);
    cfg.model_config.backend_options = { { "core_mask", "core1" } };
    CHECK(RknnBackend::CreatePool(cfg, pool).code() == ErrorCode::InvalidArgument);
    cfg.model_config.backend_options = { { "run_timeout_ms", "0" }, { "context_mode", "dual_init" } };
    cfg.core_masks.clear();
    CHECK(RknnBackend::CreatePool(cfg, pool).code() == ErrorCode::InvalidArgument);
    cfg.core_masks = { "0", "no" };
    CHECK(RknnBackend::CreatePool(cfg, pool).code() == ErrorCode::InvalidArgument);
    cfg.core_masks = { "2", "0_1_2", "core0", "core1" };
    CHECK(RknnBackend::CreatePool(cfg, pool).code() == ErrorCode::NotFound);
    std::vector<RknnContext> group;
    CHECK(!RknnContext::LoadGroup(cfg.model_config.model_path, 0, RknnContextMode::DupContext, group).ok());
    RknnContext empty, child;
    CHECK(!RknnContext::DupFrom(empty, child).ok());
    RknnCircuitBreaker breaker;
    std::atomic<int> calls{ 0 };
    breaker.SetOnTrip([&](const std::string& reason) {
        if (breaker.Reason() == reason && !breaker.Trip("again")) {
            ++calls;
        }
    });
    std::thread a([&] {
        breaker.Trip("A");
    });
    std::thread b([&] {
        breaker.Trip("B");
    });
    a.join();
    b.join();
    CHECK(breaker.IsOpen() && calls == 1 && breaker.TripCount() == 1);
}

// 实际硬件异常立即停止，禁止继续灌入其他测试
void RequireOk(const Status& status) {
    if (!status.ok()) {
        throw std::runtime_error(status.message());
    }
}

std::vector<Tensor> MobileInput(unsigned char value) {
    std::vector<Tensor> inputs(1);
    RequireOk(Tensor::Allocate({ "input", { 1, 224, 224, 3 }, DataType::UInt8, TensorFormat::NHWC }, inputs.front()));
    std::memset(inputs.front().RawMutableData(), value, inputs.front().SizeBytes());
    return inputs;
}

ProcessSample Snapshot() {
    ProcessSample sample;
    RequireOk(ProcessProbe::CollectSelf(sample));
    return sample;
}

void TestRknnDupIronLaws() {
    const auto before = Snapshot();
    RknnContext primary, child, other;
    const auto path = SystemProbe::kDefaultModelPath;
    RequireOk(primary.LoadFromFile(path));
    CHECK(primary.CanDup());
    RequireOk(RknnContext::DupFrom(primary, child));
    CHECK(child.IsDup() && !child.CanDup() && child.circuit_breaker() == primary.circuit_breaker());
    CHECK(!RknnContext::DupFrom(child, other).ok());
    RequireOk(primary.SetCoreMask("core0"));
    CHECK(!primary.CanDup() && !RknnContext::DupFrom(primary, other).ok());
    primary.Reset();
    child.Reset();
    RequireOk(primary.LoadFromFile(path));
    std::vector<Tensor> results;
    RequireOk(primary.RunTensors(MobileInput(42), results));
    CHECK(!primary.CanDup() && !RknnContext::DupFrom(primary, other).ok());
    primary.Reset();
    CHECK(Snapshot().open_fds == before.open_fds);
}

using Bytes = std::vector<unsigned char>;

Bytes InferBytes(RknnContext& ctx, const std::vector<Tensor>& inputs) {
    std::vector<Tensor> outputs;
    RequireOk(ctx.RunTensors(inputs, outputs));
    if (outputs.size() != 1 || !outputs.front().RawData()) {
        throw std::runtime_error("invalid MobileNet output");
    }
    const auto* data = static_cast<const unsigned char*>(outputs.front().RawData());
    return { data, data + outputs.front().SizeBytes() };
}

// 独立参考先退出，组建完成后才绑核；交替输入验证两个核没有串扰
void TestRknnLoadGroupDupVsDualInit() {
    const auto path = SystemProbe::kDefaultModelPath;
    const std::vector<Tensor> inputs[] = { MobileInput(22), MobileInput(201) };
    Bytes ref[2];
    {
        RknnContext ctx;
        RequireOk(ctx.LoadFromFile(path, "", false, RknnOutputMode::Native));
        for (int i : { 0, 1 }) {
            ref[i] = InferBytes(ctx, inputs[i]);
        }
    }
    CHECK(ref[0] != ref[1]);
    auto measure = [&](RknnContextMode mode) {
        std::vector<RknnContext> group;
        malloc_trim(0);
        auto before = Snapshot();
        RequireOk(RknnContext::LoadGroup(path, 2, mode, group, "", true, RknnOutputMode::Native));
        CHECK(!group[0].CanDup() && !group[1].CanDup() && group[1].IsDup() == (mode == RknnContextMode::DupContext));
        CHECK(group[0].model_sha256().size() == 64 && group[0].model_sha256() == group[1].model_sha256());
        CHECK(group[0].circuit_breaker() == group[1].circuit_breaker());
        RequireOk(group[0].SetCoreMask("core0"));
        RequireOk(group[1].SetCoreMask("core1"));
        malloc_trim(0);
        auto rss = ProcessProbe::ComputeDelta(before, Snapshot()).vm_rss_delta_kib;
        auto run = [&](int i) {
            for (int j = 0; j < 12; ++j) {
                int k = (i + j) % 2;
                if (InferBytes(group[i], inputs[k]) != ref[k]) {
                    return false;
                }
            }
            return true;
        };
        auto a = std::async(std::launch::async, run, 0);
        auto b = std::async(std::launch::async, run, 1);
        CHECK(a.get());
        CHECK(b.get());
        while (!group.empty()) {
            group.pop_back();
        }
        return rss;
    };
    const auto dup = measure(RknnContextMode::DupContext);
    const auto dual = measure(RknnContextMode::DualInit);
    std::cout << "MobileNet VmRSS delta KiB dup=" << dup << " dual_init=" << dual << '\n';
    CHECK(dup < dual);
}

void TestRknnCircuitBreakerSafeTrip() {
    // 1ms 仅用于自然返回后的用户态判定，不设置内核超时参数
    RknnPoolConfig cfg;
    cfg.model_config.model_path = SystemProbe::kDefaultModelPath;
    cfg.model_config.backend_options = { { "run_timeout_ms", "1" } };
    RknnBackendPool pool;
    RequireOk(RknnBackend::CreatePool(cfg, pool));
    auto in = MobileInput(4);
    std::vector<Tensor> out;
    auto result = pool.backends[0]->Run(in, out);
    if (result.code() != ErrorCode::TimedOut || result.message() != "rknn_run exceeded user timeout") {
        throw std::runtime_error("expected userspace timeout: " + result.message());
    }
    CHECK(pool.circuit_breaker->IsOpen() && pool.circuit_breaker->TripCount() == 1);
    for (auto& backend : pool.backends) {
        auto start = std::chrono::steady_clock::now();
        auto rejected = backend->Run(in, out);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        CHECK(rejected.code() == ErrorCode::Unavailable && elapsed < std::chrono::microseconds(100));
    }
}

} // namespace

/**
 * RKNN 后端测试入口：始终运行空状态与错误注入测试；具备板端 NPU 时运行真实模型与推理测试
 */
int main() try {
    TestRknnPoolOptionsValidation();
    TestEmptyContextLifecycle();
    TestLoadFromFileErrorPaths();
    TestRknnBackendErrorPaths();

    if (HasBoardNpuAndModel()) {
        TestBoardModelLifecycleAndMoveSemantics();
        TestInferenceValidationAndAccuracy();
        TestRknnBackendMobileNetInference();
        if (g_failures) {
            return 1;
        }
        TestRknnDupIronLaws();
        TestRknnLoadGroupDupVsDualInit();
        TestRknnCircuitBreakerSafeTrip();
    } else {
        std::cout << "[SKIP] NPU device or default RKNN model unavailable; "
                     "skipped on-board hardware checks\n";
    }

    if (g_failures == 0) {
        std::cout << "[PASS] all edgeflow_rknn_tests passed\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " check(s) failed\n";
    return 1;
} catch (const std::exception& e) {
    std::cerr << "RKNN test stopped: " << e.what() << '\n';
    return 1;
}
