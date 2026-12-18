#include "edgeflow/backend/rknn_backend.h"
#include "edgeflow/backend/inference_backend.h"
#include "edgeflow/backend/rknn_context.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/status.h"
#include <charconv>
#include <limits>
#include <stdexcept>
#include <utility>

namespace edgeflow {
namespace {

/**
 * 字符串转为对应枚举, 因为 RknnTensorInfo 中的 format 是 string
 * 而 TensorDesc 中的 fmt 是枚举类型
 */
TensorFormat MapFormat(std::string_view format) noexcept {
    if (format == "NCHW") {
        return TensorFormat::NCHW;
    }
    if (format == "NHWC") {
        return TensorFormat::NHWC;
    }
    if (format == "NC1HWC2") {
        return TensorFormat::NC1HWC2;
    }
    return TensorFormat::Undefined;
}

// 配置选项
struct BackendOptions {
    std::string_view mask;
    RknnOutputMode output = RknnOutputMode::Float;
    RknnContextMode mode = RknnContextMode::DupContext;
    std::uint32_t timeout = 1500;
    bool bind_native_outputs = false;
};

std::string_view NormalizeMask(std::string_view value) {
    if (value == "auto")
        return "auto";
    if (value == "0" || value == "core0")
        return "core0";
    if (value == "1" || value == "core1")
        return "core1";
    if (value == "2" || value == "core2")
        return "core2";
    if (value == "0_1" || value == "core0_1")
        return "core0_1";
    if (value == "0_1_2" || value == "core0_1_2")
        return "core0_1_2";
    return {};
}

/**
 * 校验 RknnBackend 私有配置
 */
Status ParseBackendOptions(const ModelConfig& config, BackendOptions& opts) {
    // 遍历私有配置
    for (const auto& [key, value] : config.backend_options) {
        if (key == "output_mode") {
            if (value == "native") {
                opts.output = RknnOutputMode::Native;
            } else if (value != "float") {
                return Status::InvalidArgument("invalid output_mode");
            }
        } else if (key == "core_mask") {
            opts.mask = NormalizeMask(value);
            if (opts.mask.empty()) {
                return Status::InvalidArgument("invalid core_mask");
            }
        } else if (key == "context_mode") {
            if (value == "dual_init") {
                opts.mode = RknnContextMode::DualInit;
            } else if (value != "dup") {
                return Status::InvalidArgument("invalid context_mode");
            }
        } else if (key == "run_timeout_ms") {
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, opts.timeout);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                return Status::InvalidArgument("invalid run_timeout_ms");
            }
        } else if (key == "bind_native_outputs") {
            if (value == "true" || value == "1") {
                opts.bind_native_outputs = true;
            } else if (value == "false" || value == "0") {
                opts.bind_native_outputs = false;
            } else {
                return Status::InvalidArgument("invalid bind_native_outputs");
            }
        } else {
            return Status::InvalidArgument("Unknown RKNN backend option: " + key);
        }
    }
    return Status::Ok();
}

/**
 * 构建 RknnBackend 对外张量描述, 这里之构造输入描述
 */
Status BuildTensorDescs(const std::vector<RknnTensorInfo>& attrs, std::vector<TensorDesc>& out) {
    if (attrs.empty()) {
        return Status::RuntimeError("RKNN tensor attributes are empty");
    }
    std::vector<TensorDesc> temporary;
    temporary.reserve(attrs.size());
    for (const auto& attr : attrs) {
        TensorDesc desc;
        desc.name = attr.name;
        desc.dims = attr.dims;
        desc.fmt = MapFormat(attr.format);
        // 当前 P1 不支持分块布局
        if (desc.fmt == TensorFormat::NC1HWC2) {
            return Status::Unsupported("Unsupported RKNN tensor format: " + attr.format);
        }
        // 不允许未知格式被静默转换为 Undefined
        if (desc.fmt == TensorFormat::Undefined && attr.format != "UNDEFINED") {
            return Status::Unsupported("Unknown RKNN tensor format: " + attr.format);
        }
        // 与当前 RunTensors 支持的输入布局保持一致
        if (desc.fmt != TensorFormat::NHWC && desc.fmt != TensorFormat::NCHW) {
            return Status::Unsupported("Unsupported RKNN input format: " + attr.format);
        }
        // 输入描述采用推荐的应用层数据类型
        // 这里我没有直接把所有模型的输入类型都设置成 UInt8,
        // 因为后面可能部署深度估计, SSC, 视觉几何融合等模型,
        // 其中部分输入本身就是浮点数据
        if (attr.type == "INT8" || attr.type == "UINT8") {
            desc.dtype = DataType::UInt8;
        } else if (attr.type == "FLOAT16" || attr.type == "FLOAT32") {
            desc.dtype = DataType::Float32;
        } else {
            return Status::Unsupported("Unsupported RKNN native input dtype: " + attr.type);
        }
        // 检查形状与元素数量
        if (desc.NumElements() == 0 || desc.NumElements() != attr.n_elems) {
            return Status::RuntimeError("Invalid RKNN tensor shape: " + attr.name);
        }
        // 检查字节数及 RKNN SDK 的 uint32_t 大小限制
        const auto bytes = desc.ByteSize();
        if (bytes == 0 || bytes > std::numeric_limits<std::uint32_t>::max()) {
            return Status::RuntimeError("Invalid RKNN tensor byte size: " + attr.name);
        }
        temporary.push_back(std::move(desc));
    }
    out = std::move(temporary);
    return Status::Ok();
}

} // namespace

/**
 * 加载模型
 */
Status RknnBackend::Load(const ModelConfig& config) {
    try {
        // 1. 检查模型路径
        if (config.model_path.empty()) {
            return Status::InvalidArgument("RKNN model path must not be empty");
        }
        // 2. 校验后端私有配置
        BackendOptions opts;
        Status status = ParseBackendOptions(config, opts);
        if (!status.ok()) {
            return status;
        }
        // 3. 创建临时 Context
        RknnContext candidate;
        status = candidate.LoadFromFile(config.model_path, config.expected_sha256, config.compute_model_sha256, opts.output);
        if (!status.ok()) {
            return status;
        }
        // 4. 设置 NPU Core Mask
        candidate.SetRunTimeoutMs(opts.timeout);
        if (!opts.mask.empty()) {
            status = candidate.SetCoreMask(opts.mask);
            if (!status.ok()) {
                return status;
            }
        }
        if (opts.bind_native_outputs) {
            status = candidate.BindNativeOutputs();
            if (!status.ok()) {
                return status;
            }
        }
        // 5. 构造临时输入输出描述
        std::vector<TensorDesc> new_input_descs;
        status = BuildTensorDescs(candidate.inputs(), new_input_descs);
        if (!status.ok()) {
            return status;
        }
        // 6. 全部成功后, 提交新模型和张量描述
        ctx_ = std::move(candidate);
        input_descs_ = std::move(new_input_descs);
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    } catch (const std::length_error& e) {
        return Status::RuntimeError("RknnBackend::Load: allocation failed: " + std::string(e.what()));
    }
}

// 先完成整组上下文初始化, 随后逐核绑定, 构造全部成功才交给调用者
Status RknnBackend::CreatePool(const RknnPoolConfig& config, RknnBackendPool& out) try {
    const auto& model_config = config.model_config;
    BackendOptions opts;
    auto status = ParseBackendOptions(model_config, opts);
    if (!status.ok()) {
        return status;
    }
    if (config.core_masks.empty() || (config.core_masks.size() > 1 && !opts.mask.empty())) {
        return Status::InvalidArgument("missing core_masks or conflicting core_mask");
    }
    for (const auto& mask : config.core_masks) {
        if (NormalizeMask(mask).empty()) {
            return Status::InvalidArgument("invalid pool core mask");
        }
    }
    RknnBackendPool pool;
    pool.context_mode = config.context_mode.value_or(opts.mode);
    pool.run_timeout_ms = config.run_timeout_ms.value_or(opts.timeout);
    pool.circuit_breaker = std::make_shared<RknnCircuitBreaker>();
    std::vector<RknnContext> group;
    status = RknnContext::LoadGroup(
        model_config.model_path,
        config.core_masks.size(),
        pool.context_mode,
        group,
        model_config.expected_sha256,
        model_config.compute_model_sha256,
        opts.output,
        pool.run_timeout_ms,
        pool.circuit_breaker
    );
    if (!status.ok()) {
        return status;
    }
    pool.model_sha256 = group.front().model_sha256();
    pool.backends.reserve(group.size());
    for (std::size_t i = 0; i < group.size(); ++i) {
        auto& ctx = group[i];
        status = ctx.SetCoreMask(opts.mask.empty() ? NormalizeMask(config.core_masks[i]) : opts.mask);
        if (!status.ok()) {
            return status;
        }
        std::vector<TensorDesc> descs;
        status = BuildTensorDescs(ctx.inputs(), descs);
        if (!status.ok()) {
            return status;
        }
        // 完成整组复制与绑核后，再配置分段计时与输出零拷贝绑定
        ctx.profile_outputs_ = config.profile_outputs;
        if (config.bind_native_outputs || opts.bind_native_outputs) {
            status = ctx.BindNativeOutputs();
            if (!status.ok()) {
                return status;
            }
        }
        pool.backends.emplace_back(new RknnBackend(std::move(ctx), std::move(descs)));
    }
    out = std::move(pool);
    return Status::Ok();
} catch (const std::bad_alloc&) {
    return Status::RuntimeError("out of memory");
}

/**
 * 判断是否加载模型
 */
bool RknnBackend::IsLoaded() const noexcept {
    return ctx_.IsLoaded();
}

/**
 * 清除配置
 */
void RknnBackend::Reset() noexcept {
    ctx_.Reset();
    input_descs_.clear();
}

BackendCapabilities RknnBackend::Capabilities() const {
    BackendCapabilities caps;
    caps.backend_name = "rknn";
    caps.preferred_memory_type = MemoryType::Host;
    caps.max_batch_size = 1;
    caps.max_concurrency = 1;
    caps.supports_multi_output = true;
    return caps;
}

const std::vector<TensorDesc>& RknnBackend::InputDescs() const noexcept {
    return input_descs_;
}

const std::vector<TensorDesc>& RknnBackend::OutputDescs() const noexcept {
    // 返回逻辑布局的实际输出类型和量化参数
    return ctx_.OutputDescs();
}

Status RknnBackend::QuerySdkVersion(RknnSdkVersion& out) const {
    return ctx_.QuerySdkVersion(out);
}

Status RknnBackend::Run(const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) {
    if (&inputs == &outputs) {
        return Status::InvalidArgument("RknnBackend: inputs and outputs must not alias");
    }
    return ctx_.RunTensors(inputs, outputs);
}

} // namespace edgeflow