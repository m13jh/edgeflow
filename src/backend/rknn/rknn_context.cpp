#include "edgeflow/backend/rknn_context.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/sha256.h"
#include "edgeflow/core/status.h"
#include "rknn_api.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace edgeflow {
namespace {
namespace fs = std::filesystem;

static_assert(sizeof(rknn_context) <= sizeof(std::uint64_t), "rknn_context cannot fit into RknnContext::handle_");
static_assert(std::is_integral<rknn_context>::value, "rknn_context must be an integer handle");

/**
 * 将错误类型转为字符串
 */
const char* RknnErrorName(int ret) noexcept {
    switch (ret) {
    case RKNN_SUCC:
        return "RKNN_SUCC";
    case RKNN_ERR_FAIL:
        return "RKNN_ERR_FAIL";
    case RKNN_ERR_TIMEOUT:
        return "RKNN_ERR_TIMEOUT";
    case RKNN_ERR_DEVICE_UNAVAILABLE:
        return "RKNN_ERR_DEVICE_UNAVAILABLE";
    case RKNN_ERR_MALLOC_FAIL:
        return "RKNN_ERR_MALLOC_FAIL";
    case RKNN_ERR_PARAM_INVALID:
        return "RKNN_ERR_PARAM_INVALID";
    case RKNN_ERR_MODEL_INVALID:
        return "RKNN_ERR_MODEL_INVALID";
    case RKNN_ERR_CTX_INVALID:
        return "RKNN_ERR_CTX_INVALID";
    case RKNN_ERR_INPUT_INVALID:
        return "RKNN_ERR_INPUT_INVALID";
    case RKNN_ERR_OUTPUT_INVALID:
        return "RKNN_ERR_OUTPUT_INVALID";
    case RKNN_ERR_DEVICE_UNMATCH:
        return "RKNN_ERR_DEVICE_UNMATCH";
    case RKNN_ERR_INCOMPATILE_PRE_COMPILE_MODEL:
        return "RKNN_ERR_INCOMPATILE_PRE_COMPILE_MODEL";
    case RKNN_ERR_INCOMPATILE_OPTIMIZATION_LEVEL_VERSION:
        return "RKNN_ERR_INCOMPATILE_OPTIMIZATION_LEVEL_VERSION";
    case RKNN_ERR_TARGET_PLATFORM_UNMATCH:
        return "RKNN_ERR_TARGET_PLATFORM_UNMATCH";
#ifdef RKNN_ERR_KEY_INVALID
    case RKNN_ERR_KEY_INVALID:
        return "RKNN_ERR_KEY_INVALID";
#endif
#ifdef RKNN_ERR_DECRYPT_FAILED
    case RKNN_ERR_DECRYPT_FAILED:
        return "RKNN_ERR_DECRYPT_FAILED";
#endif
#ifdef RKNN_ERR_SOC_BIND_FAILED
    case RKNN_ERR_SOC_BIND_FAILED:
        return "RKNN_ERR_SOC_BIND_FAILED";
#endif
    default:
        return "RKNN_ERR_UNKNOWN";
    }
}

/**
 * 将 RKNN SDK 返回码映射为带接口名与错误详情的 Status
 */
Status MapRknnError(int ret, const std::string& api_name) {
    if (ret == RKNN_SUCC) {
        return Status::Ok();
    }
    const std::string detail = api_name + " failed " + RknnErrorName(ret) +
                               " (ret=" + std::to_string(ret) + ")";
    switch (ret) {
    case RKNN_ERR_TIMEOUT:
        return Status::TimedOut(detail);
    case RKNN_ERR_DEVICE_UNAVAILABLE:
        return Status::Unavailable(detail);
    case RKNN_ERR_PARAM_INVALID:
    case RKNN_ERR_INPUT_INVALID:
    case RKNN_ERR_OUTPUT_INVALID:
        return Status::InvalidArgument(detail);
    default:
        return Status::RuntimeError(detail);
    }
}

/**
 * 将 Tensor 类型转为字符串
 */
std::string TensorFormatName(rknn_tensor_format format) {
    switch (format) {
    case RKNN_TENSOR_NCHW:
        return "NCHW";
    case RKNN_TENSOR_NHWC:
        return "NHWC";
    case RKNN_TENSOR_NC1HWC2:
        return "NC1HWC2";
    case RKNN_TENSOR_UNDEFINED:
        return "UNDEFINED";
    default:
        return "UNKNOWN(" + std::to_string(static_cast<int>(format)) + ")";
    }
}

/**
 * 模板推导数组长度, 同时解决 C 风格数组没有 '\0' 的问题
 */
template <std::size_t N>
std::string BoundedCString(const char (&bytes)[N]) {
    const char* end = std::find(bytes, bytes + N, '\0');
    return std::string(bytes, end);
}

/**
 * 将 Tensor 类型转为字符串
 */
std::string TensorTypeName(rknn_tensor_type type) {
    switch (type) {
    case RKNN_TENSOR_FLOAT32:
        return "FLOAT32";
    case RKNN_TENSOR_FLOAT16:
        return "FLOAT16";
    case RKNN_TENSOR_INT8:
        return "INT8";
    case RKNN_TENSOR_INT4:
        return "INT4";
    case RKNN_TENSOR_UINT8:
        return "UINT8";
    case RKNN_TENSOR_INT16:
        return "INT16";
    case RKNN_TENSOR_UINT16:
        return "UINT16";
    case RKNN_TENSOR_INT32:
        return "INT32";
    case RKNN_TENSOR_UINT32:
        return "UINT32";
    case RKNN_TENSOR_INT64:
        return "INT64";
    case RKNN_TENSOR_BOOL:
        return "BOOL";
    default:
        return "UNKNOWN(" + std::to_string(static_cast<int>(type)) + ")";
    }
}

/**
 * 量化类型转为字符串
 */
std::string QuantizationName(rknn_tensor_qnt_type type) {
    switch (type) {
    case RKNN_TENSOR_QNT_NONE:
        return "NONE";
    case RKNN_TENSOR_QNT_DFP:
        return "DFP";
    case RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC:
        return "AFFINE_ASYMMETRIC";
    default:
        return "UNKNOWN(" + std::to_string(static_cast<int>(type)) + ")";
    }
}

/**
 * 将 rknn_tensor_attr 转为自定义数据类型 RknnTensorInfo
 */
RknnTensorInfo ConvertTensorAttr(const rknn_tensor_attr& attr) {
    RknnTensorInfo result;
    result.index = attr.index;
    result.name = BoundedCString(attr.name);
    result.dims.assign(attr.dims, attr.dims + attr.n_dims);
    result.n_elems = attr.n_elems;
    result.size = attr.size;
    result.format = TensorFormatName(attr.fmt);
    result.type = TensorTypeName(attr.type);
    // 量化相关属性
    result.qnt_type = QuantizationName(attr.qnt_type);
    result.zp = attr.zp;
    result.scale = attr.scale;
    result.fl = attr.fl;
    // 内存布局相关属性
    result.w_stride = attr.w_stride;
    result.size_with_stride = attr.size_with_stride;
    return result;
}

/**
 * 根据 Tensor 数量, 逐个调用 RKNN SDK, 获取每个 Tensor 的具体信息,
 * 并转换成 EdgeFlow 自己的 RknnTensorInfo
 */
Status QueryAttrs(
    rknn_context ctx,
    std::uint32_t count,
    rknn_query_cmd command,
    const char* command_name,
    std::vector<RknnTensorInfo>& result
) {
    result.clear();
    result.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        rknn_tensor_attr attr{};
        attr.index = i;
        const int ret = rknn_query(ctx, command, &attr, sizeof(attr));
        if (ret != RKNN_SUCC) {
            const std::string api_name = std::string("rknn_query(") + command_name +
                                         ", index=" + std::to_string(i) + ")";
            return MapRknnError(ret, api_name);
        }
        if (attr.n_dims > RKNN_MAX_DIMS) {
            return Status::RuntimeError(
                std::string("rknn_query(") + command_name +
                ", index=" + std::to_string(i) +
                "): invalid n_dims=" + std::to_string(attr.n_dims)
            );
        }
        result.push_back(ConvertTensorAttr(attr));
    }
    return Status::Ok();
}

/**
 * 先查询模型有多少个输入, 多少个输出, 然后分别调用 QueryAttrs()
 */
Status QueryAllTensorAttrs(
    rknn_context ctx,
    std::vector<RknnTensorInfo>& inputs,
    std::vector<RknnTensorInfo>& outputs
) {
    rknn_input_output_num counts{};
    const int ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &counts, sizeof(counts));
    if (ret != RKNN_SUCC) {
        return MapRknnError(ret, "rknn_query(RKNN_QUERY_IN_OUT_NUM)");
    }
    constexpr std::uint32_t kMaxTensorCount = 4096;
    if (
        counts.n_input == 0 ||
        counts.n_output == 0 ||
        counts.n_input > kMaxTensorCount ||
        counts.n_output > kMaxTensorCount
    ) {
        return Status::RuntimeError(
            "rknn_query(RKNN_QUERY_IN_OUT_NUM): invalid counts: n_input=" +
            std::to_string(counts.n_input) +
            ", n_output=" + std::to_string(counts.n_output)
        );
    }
    Status status = QueryAttrs(ctx, counts.n_input, RKNN_QUERY_INPUT_ATTR, "RKNN_QUERY_INPUT_ATTR", inputs);
    if (!status.ok()) {
        return status;
    }
    return QueryAttrs(ctx, counts.n_output, RKNN_QUERY_OUTPUT_ATTR, "RKNN_QUERY_OUTPUT_ATTR", outputs);
}

/**
 * RAII 守卫, 确保 rknn_outputs_get 分配的输出缓冲区一定通过 rknn_outputs_release 释放
 */
class OutputReleaseGuard {
public:
    /**
     * 构造输出释放守卫, armed 为 true 时析构或显式调用 Release 会释放输出缓冲区
     */
    OutputReleaseGuard(rknn_context ctx, std::uint32_t count, rknn_output* outputs, bool armed) noexcept
        : ctx_(ctx), count_(count), outputs_(outputs), armed_(armed) {}

    /**
     * 析构时若尚未释放则自动释放 RKNN 输出缓冲区
     */
    ~OutputReleaseGuard() noexcept {
        if (armed_) {
            (void)Release();
        }
    }
    OutputReleaseGuard(const OutputReleaseGuard&) = delete;
    OutputReleaseGuard& operator=(const OutputReleaseGuard&) = delete;

    /**
     * 显式释放 RKNN 输出缓冲区并解除守卫, 返回 rknn_outputs_release 的错误码
     */
    int Release() noexcept {
        if (!armed_) {
            return RKNN_SUCC;
        }
        armed_ = false;
        return rknn_outputs_release(ctx_, count_, outputs_);
    }

private:
    rknn_context ctx_;     // RKNN 模型上下文句柄
    std::uint32_t count_;  // 保存本次获取的输出 Tensor 数量
    rknn_output* outputs_; // 指向保存输出信息的数组
    bool armed_ = true;    // 标记是否还需要执行释放操作
};

/**
 * 将 EdgeFlow 的通用 DataType 转换成 RKNN SDK 的数据类型
 * todo 目前只写了两个类型, 后面可以继续增加
 */
Status MapInputType(DataType dtype, rknn_tensor_type& out) {
    switch (dtype) {
    case DataType::UInt8:
        out = RKNN_TENSOR_UINT8;
        break;
    case DataType::Float32:
        out = RKNN_TENSOR_FLOAT32;
        break;
    default:
        return Status::Unsupported("RKNN unsupported input dtype: " + std::string(DataTypeName(dtype)));
    }
    return Status::Ok();
}

/**
 * 将 EdgeFlow 的张量布局转换为 RKNN 布局
 */
Status MapInputFormat(TensorFormat fmt, rknn_tensor_format& out) {
    switch (fmt) {
    case TensorFormat::NHWC:
        out = RKNN_TENSOR_NHWC;
        break;
    case TensorFormat::NCHW:
        out = RKNN_TENSOR_NCHW;
        break;
    case TensorFormat::NC1HWC2:
        out = RKNN_TENSOR_NC1HWC2;
        break;
    default:
        return Status::Unsupported("RKNN unsupported input format: " + std::string(TensorFormatName(fmt)));
    }
    return Status::Ok();
}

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

/**
 * 校验 Tensor 输入形状
 */
bool InputShapeMatches(const TensorDesc& desc, const RknnTensorInfo& attr) {
    const auto model_fmt = MapFormat(attr.format);
    // 1. 相同布局, 直接比较维度
    if (desc.fmt == model_fmt) {
        return desc.dims == attr.dims;
    }
    // 2. 不同布局时, 当前只支持四维图像张量转换
    if (desc.dims.size() != 4 || attr.dims.size() != 4) {
        return false;
    }
    const auto& a = desc.dims;
    const auto& b = attr.dims;
    // 3. 应用层 NHWC, 模型 NCHW
    if (desc.fmt == TensorFormat::NHWC &&
        model_fmt == TensorFormat::NCHW) {
        return a[0] == b[0] &&
               a[1] == b[2] &&
               a[2] == b[3] &&
               a[3] == b[1];
    }
    // 4. 应用层 NCHW, 模型 NHWC
    if (desc.fmt == TensorFormat::NCHW &&
        model_fmt == TensorFormat::NHWC) {
        return a[0] == b[0] &&
               a[1] == b[3] &&
               a[2] == b[1] &&
               a[3] == b[2];
    }
    return false;
}

/**
 * 校验单个输出属性并构造对应的 TensorDesc
 */
Status BuildOutputDesc(const RknnTensorInfo& attr, RknnOutputMode mode, TensorDesc& out_desc) {
    // 默认输出 32 float
    TensorDesc tmp = { attr.name, attr.dims, DataType::Float32, MapFormat(attr.format) };
    if (
        tmp.fmt == TensorFormat::NC1HWC2 ||
        (tmp.fmt == TensorFormat::Undefined && attr.format != "UNDEFINED")
    ) {
        return Status::Unsupported("Unsupported RKNN output layout: " + attr.format);
    }
    // 原生输出模型
    if (mode == RknnOutputMode::Native) {
        if (attr.type == "INT8") {
            tmp.dtype = DataType::Int8;
        } else if (attr.type == "UINT8") {
            tmp.dtype = DataType::UInt8;
        } else if (attr.type == "FLOAT16") {
            tmp.dtype = DataType::Float16;
        } else if (attr.type == "FLOAT32") {
            tmp.dtype = DataType::Float32;
        } else {
            return Status::Unsupported("Unsupported native output type: " + attr.type);
        }
        // 量化参数
        if (attr.qnt_type == "AFFINE_ASYMMETRIC") {
            if (!std::isfinite(attr.scale) || attr.scale <= 0) {
                return Status::InvalidArgument("Invalid affine scale");
            }
            tmp.quant = { QuantType::Affine, attr.zp, attr.scale, 0 };
        } else if (attr.qnt_type == "DFP") {
            tmp.quant = { QuantType::Dfp, 0, 0, attr.fl };
        } else if (attr.qnt_type != "NONE") {
            return Status::Unsupported("Unknown output quantization: " + attr.qnt_type);
        }
        if (tmp.ByteSize() != attr.size) {
            return Status::Unsupported("Noncompact native output");
        }
    }
    if (tmp.NumElements() != attr.n_elems || !tmp.ByteSize() || tmp.ByteSize() > UINT32_MAX) {
        return Status::RuntimeError("Invalid RKNN output descriptor");
    }
    out_desc = std::move(tmp);
    return Status::Ok();
}

/**
 * 判断调用方传入的 outputs 是否可以直接复用为 is_prealloc = 1 的目标缓冲
 * 复用必须同时匹配类型和量化信息, 避免跨模型复用旧的 zp/scale
 * rknn_outputs_get() 模型输出必须使用 Host 内存, 不能使用 DmaBuf
 */
bool OutputsCanReuse(const std::vector<Tensor>& outputs, const std::vector<TensorDesc>& descs) {
    if (outputs.size() != descs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto& t = outputs[i];
        const auto& a = t.Desc();
        const auto& b = descs[i];
        if (
            t.GetMemoryType() != MemoryType::Host || !t.Validate().ok() ||
            a.name != b.name || a.dtype != b.dtype || a.dims != b.dims ||
            a.fmt != b.fmt || !(a.quant == b.quant)
        ) {
            return false;
        }
    }
    return true;
}

} // namespace

// 先发布熔断状态, 再在锁外通知, 允许回调查询原因和重复调用 Trip
bool RknnCircuitBreaker::Trip(std::string reason) {
    std::function<void(const std::string&)> callback;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // true 说明已经熔断过了, 幂等操作, 防止多线程并发重复熔断
        if (open_.exchange(true, std::memory_order_acq_rel)) {
            return false;
        }
        reason_ = std::move(reason);
        callback = std::move(callback_);
    }
    if (callback) {
        try {
            callback(reason_);
        } catch (...) {
            // 告警异常不能覆盖原始错误
        }
    }
    return true;
}

std::string RknnCircuitBreaker::Reason() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return reason_;
}

// 设置回调函数
void RknnCircuitBreaker::SetOnTrip(std::function<void(const std::string&)> callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    callback_.swap(callback);
}

// 最后一个持有者负责销毁 primary
struct RknnContext::PrimaryHandle {
    rknn_context handle = 0;

    ~PrimaryHandle() {
        if (handle) {
            (void)rknn_destroy(handle);
        }
    }
};

// 固定绑定原生 INT8 NC1HWC2 输出缓冲，设备内存仅在当前 RunTensors 内访问。
// 交付给下游前利用 ARM NEON 将 16x16 通道块转置还原为连续 NCHW。
struct RknnContext::BoundOutputs {
    rknn_context ctx{};
    std::vector<rknn_tensor_mem*> mem;

    ~BoundOutputs() {
        for (auto* m : mem) {
            if (m) {
                (void)rknn_destroy_mem(ctx, m);
            }
        }
    }

    static void UnpackBlock(const std::uint8_t* src, std::uint8_t* dst, std::size_t pixels, std::size_t channels) {
        std::size_t p = 0;
#if defined(__aarch64__)
        if (channels == 16) {
            for (; p + 16 <= pixels; p += 16) {
                const auto* block = src + 16 * p;
                const auto a = vld4q_u8(block);
                const auto b = vld4q_u8(block + 64);
                const auto c = vld4q_u8(block + 128);
                const auto d = vld4q_u8(block + 192);
                for (int j = 0; j < 4; ++j) {
                    auto lo = vuzp1q_u8(a.val[j], b.val[j]);
                    auto hi = vuzp1q_u8(c.val[j], d.val[j]);
                    vst1q_u8(dst + static_cast<std::size_t>(j) * pixels + p, vuzp1q_u8(lo, hi));
                    vst1q_u8(dst + static_cast<std::size_t>(j + 8) * pixels + p, vuzp2q_u8(lo, hi));
                    lo = vuzp2q_u8(a.val[j], b.val[j]);
                    hi = vuzp2q_u8(c.val[j], d.val[j]);
                    vst1q_u8(dst + static_cast<std::size_t>(j + 4) * pixels + p, vuzp1q_u8(lo, hi));
                    vst1q_u8(dst + static_cast<std::size_t>(j + 12) * pixels + p, vuzp2q_u8(lo, hi));
                }
            }
        }
#endif
        for (std::size_t channel = 0; channel < channels; ++channel) {
            for (std::size_t i = p; i < pixels; ++i) {
                dst[channel * pixels + i] = src[16 * i + channel];
            }
        }
    }

    void Unpack(std::vector<Tensor>& target) const {
        for (std::size_t i = 0; i < mem.size(); ++i) {
            const auto& dims = target[i].Desc().dims;
            const std::size_t channels = static_cast<std::size_t>(dims[1]);
            const std::size_t pixels = static_cast<std::size_t>(dims[2]) * static_cast<std::size_t>(dims[3]);
            auto* dst = static_cast<std::uint8_t*>(target[i].RawMutableData());
            const auto* src = static_cast<const std::uint8_t*>(mem[i]->virt_addr);
            for (std::size_t ch = 0; ch < channels; ch += 16) {
                UnpackBlock(src + ch * pixels, dst + ch * pixels, pixels, std::min<std::size_t>(16, channels - ch));
            }
        }
    }
};

bool RknnContext::HasBoundOutputs() const noexcept {
    return bound_outputs_ != nullptr;
}

Status RknnContext::BindNativeOutputs() {
    auto bound = std::make_unique<BoundOutputs>();
    bound->ctx = static_cast<rknn_context>(handle_);
    bound->mem.resize(output_descs_.size());
    for (std::size_t i = 0; i < output_descs_.size(); ++i) {
        const auto& desc = output_descs_[i];
        const auto& dims = desc.dims;
        if (output_mode_ != RknnOutputMode::Native || desc.dtype != DataType::Int8 ||
            desc.fmt != TensorFormat::NCHW || dims.size() != 4 || dims[0] != 1) {
            return Status::Unsupported("output binding requires native batch-1 NCHW INT8");
        }
        rknn_tensor_attr attr{};
        attr.index = static_cast<std::uint32_t>(i);
        int rc = rknn_query(bound->ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &attr, sizeof(attr));
        if (rc != RKNN_SUCC) {
            return MapRknnError(rc, "query native output");
        }
        const auto& q = desc.quant;
        const bool same_quant =
            (attr.qnt_type == RKNN_TENSOR_QNT_NONE && q.type == QuantType::None) ||
            (attr.qnt_type == RKNN_TENSOR_QNT_DFP && q.type == QuantType::Dfp && q.fl == attr.fl) ||
            (attr.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && q.type == QuantType::Affine &&
             q.zp == attr.zp && q.scale == attr.scale);
        const std::size_t c = static_cast<std::size_t>(dims[1]);
        const std::size_t h = static_cast<std::size_t>(dims[2]);
        const std::size_t w = static_cast<std::size_t>(dims[3]);
        // 仅接受无行间填充的 [1, C1, H, W, 16]；尾部通道填充在 Unpack 中裁剪掉
        if (!same_quant || attr.type != RKNN_TENSOR_INT8 || attr.fmt != RKNN_TENSOR_NC1HWC2 || attr.n_dims != 5 ||
            attr.dims[0] != 1 || attr.dims[2] != h || attr.dims[3] != w || attr.dims[4] != 16 ||
            attr.dims[1] < (c + 15) / 16 || (attr.w_stride && attr.w_stride != w) ||
            attr.size_with_stride != attr.size || attr.size < desc.ByteSize() ||
            attr.dims[1] > std::numeric_limits<std::uint32_t>::max() / 16 / h / w ||
            attr.size != static_cast<std::size_t>(attr.dims[1]) * h * w * 16) {
            return Status::Unsupported("unsupported native output layout or stride");
        }
        auto*& m = bound->mem[i];
        m = rknn_create_mem(bound->ctx, attr.size_with_stride);
        if (!m || !m->virt_addr || m->size < attr.size_with_stride) {
            return Status::RuntimeError("create native output memory failed");
        }
        rc = rknn_set_io_mem(bound->ctx, m, &attr);
        if (rc != RKNN_SUCC) {
            return MapRknnError(rc, "bind native output");
        }
    }
    bound_outputs_ = std::move(bound);
    return Status::Ok();
}

// 缓存和管理 DMA-BUF 零拷贝输入绑定
struct RknnContext::InputBinding {
    rknn_context ctx{};             // rknn 句柄
    rknn_tensor_mem* mem = nullptr; // NPU 获得的指向 DmaBuf 内存的句柄
    int fd = -1;                    // 记录当前绑定的是哪一块外部 DmaBuf
    void* mapping = nullptr;        // 映射的内存
    std::shared_ptr<void> owner;    //  就由 owner 强引用着外部缓冲区, 防止内存池提前把它释放或复用

    ~InputBinding() {
        if (mem) {
            (void)rknn_destroy_mem(ctx, mem);
        }
    }
};

/**
 * 绑定输入的 DmaBuf 内存
 */
Status RknnContext::BindInput(const Tensor& src) {
    const auto& d = src.Desc();
    if (
        d.dtype != DataType::UInt8 || d.fmt != TensorFormat::NHWC ||
        d.dims.size() != 4 || d.dims[0] != 1 || d.dims[3] != 3 || !src.DmaMapping()
    ) {
        return Status::Unsupported("DMA input requires mapped, compact NHWC UInt8 RGB");
    }
    const auto& owner = src.DmaOwner();
    if (
        binding_ && binding_->fd == src.DmaFd() &&
        binding_->mapping == src.DmaMapping() &&
        !binding_->owner.owner_before(owner) &&
        !owner.owner_before(binding_->owner)
    ) {
        return Status::Ok();
    }
    const auto ctx = static_cast<rknn_context>(handle_);
    rknn_tensor_attr attr{};
    int ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr));
    if (ret != RKNN_SUCC) {
        return MapRknnError(ret, "query DMA input");
    }
    // 2.0.0b0 在 set_io_mem 后把原生 NHWC 报成 [1,1,H,W,3]。
    // 本上下文只接受固定形状, 首次检查模型步长, 换槽仍由 RunTensors 逐次检查张量
    if (!binding_) {
        rknn_tensor_attr native{};
        ret = rknn_query(ctx, RKNN_QUERY_NATIVE_NHWC_INPUT_ATTR, &native, sizeof(native));
        if (ret != RKNN_SUCC) {
            return MapRknnError(ret, "query native NHWC");
        }
        if (
            native.fmt != RKNN_TENSOR_NHWC || native.n_dims != 4 ||
            !std::equal(d.dims.begin(), d.dims.end(), native.dims) ||
            (native.w_stride && native.w_stride != d.dims[2]) ||
            (native.h_stride && native.h_stride != d.dims[1]) ||
            native.size != src.SizeBytes() || native.size_with_stride != src.SizeBytes()
        ) {
            return Status::Unsupported("Incompatible native DMA stride or size");
        }
    }
    auto next = std::make_unique<InputBinding>();
    next->ctx = ctx;
    next->owner = owner;
    next->fd = src.DmaFd();
    next->mapping = src.DmaMapping();
    next->mem = rknn_create_mem_from_fd(ctx, next->fd, next->mapping, static_cast<uint32_t>(src.SizeBytes()), 0);
    if (!next->mem) {
        return Status::Unsupported("rknn_create_mem_from_fd rejected this buffer");
    }
    attr.type = RKNN_TENSOR_UINT8;
    attr.fmt = RKNN_TENSOR_NHWC;
    attr.pass_through = 0;
    ret = rknn_set_io_mem(ctx, next->mem, &attr);
    if (ret != RKNN_SUCC) {
        return MapRknnError(ret, "rknn_set_io_mem");
    }
    binding_ = std::move(next);
    ++binding_count_;
    return Status::Ok();
}

RknnContext::RknnContext() noexcept = default;

/**
 * 析构时释放持有的 RKNN 上下文资源
 */
RknnContext::~RknnContext() noexcept {
    Reset();
}

/**
 * 移动构造, 接管源对象的 RKNN 句柄与张量属性并置空源对象
 */
RknnContext::RknnContext(RknnContext&& other) noexcept {
    *this = std::move(other);
}

/**
 * 移动赋值, 释放当前资源后接管源对象的 RKNN 句柄与张量属性
 */
RknnContext& RknnContext::operator=(RknnContext&& other) noexcept {
    if (this != &other) {
        Reset();
        primary_owner_ = std::move(other.primary_owner_);
        is_dup_ = std::exchange(other.is_dup_, false);
        can_dup_ = std::exchange(other.can_dup_, false);
        run_timeout_ms_ = std::exchange(other.run_timeout_ms_, 1500);
        breaker_ = std::move(other.breaker_);
        output_mode_ = other.output_mode_;
        output_descs_ = std::move(other.output_descs_);
        profile_outputs_ = std::exchange(other.profile_outputs_, false);
        timing_ = std::exchange(other.timing_, OutputTiming{});
        bound_outputs_ = std::move(other.bound_outputs_);
        binding_ = std::move(other.binding_);
        binding_count_ = std::exchange(other.binding_count_, 0);
        handle_ = std::exchange(other.handle_, 0);
        input_attrs_ = std::move(other.input_attrs_);
        output_attrs_ = std::move(other.output_attrs_);
        model_sha256_ = std::move(other.model_sha256_);
        other.output_descs_.clear();
        other.model_sha256_.clear();
        other.input_attrs_.clear();
        other.output_attrs_.clear();
    }
    return *this;
}

/**
 * 销毁当前 RKNN 上下文句柄并清空输入输出属性缓存
 */
void RknnContext::Reset() noexcept {
    // 设备输出/输入绑定 -> dup -> 最后一份主句柄, 释放绑定时 DMA owner 仍有效
    bound_outputs_.reset();
    profile_outputs_ = false;
    timing_ = {};
    binding_.reset();
    if (is_dup_ && handle_) {
        (void)rknn_destroy(static_cast<rknn_context>(handle_));
    }
    handle_ = 0;
    is_dup_ = false;
    can_dup_ = false;
    primary_owner_.reset();
    breaker_.reset();
    run_timeout_ms_ = 1500;
    binding_count_ = 0;
    output_descs_.clear();
    output_mode_ = RknnOutputMode::Float;
    input_attrs_.clear();
    output_attrs_.clear();
    model_sha256_.clear();
}

/**
 * 校验并加载指定路径的 RKNN 模型, 初始化上下文并缓存输入输出张量属性
 */
static Status ReadAndVerifyModelBytes(
    const std::string& model_path,
    std::string_view expected_sha256,
    bool compute_sha256,
    std::vector<std::uint8_t>& model_bytes,
    std::string& actual_sha256
) {
    if (model_path.empty()) {
        return Status::InvalidArgument("model path must not be empty");
    }
    try {
        // 0. 若调用方指定了预期 SHA-256, 在触碰磁盘之前先快速校验十六进制格式
        std::string normalized_expected;
        if (!expected_sha256.empty()) {
            Status sha_status = NormalizeSha256Hex(expected_sha256, normalized_expected);
            if (!sha_status.ok()) {
                return sha_status;
            }
        }
        const fs::path path(model_path);
        std::error_code ec;
        // 1. 判断是否存在
        const bool exists = fs::exists(path, ec);
        if (ec) {
            return Status::IoError("cannot stat model '" + model_path + "': " + ec.message());
        }
        if (!exists) {
            return Status::NotFound("model file does not exist: " + model_path);
        }
        // 2. 判断是否为普通文件
        const bool regular = fs::is_regular_file(path, ec);
        if (ec) {
            return Status::IoError("cannot inspect model '" + model_path + "': " + ec.message());
        }
        if (!regular) {
            return Status::InvalidArgument("model is not a regular file: " + model_path);
        }
        // 3. 获取模型大小
        const std::uintmax_t file_size = fs::file_size(path, ec);
        if (ec) {
            return Status::IoError("cannot read model size '" + model_path + "': " + ec.message());
        }
        if (file_size == 0) {
            return Status::InvalidArgument("model file is empty: " + model_path);
        }
        if (file_size > std::numeric_limits<std::uint32_t>::max() ||
            file_size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
            return Status::InvalidArgument("model file exceeds rknn_init size limit: " + model_path);
        }
        // 4. 二进制方式读取模型
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            return Status::IoError("cannot open model file: " + model_path);
        }
        model_bytes.resize(static_cast<std::size_t>(file_size));
        const auto read_size = static_cast<std::streamsize>(file_size);
        in.read(reinterpret_cast<char*>(model_bytes.data()), read_size);
        if (in.gcount() != read_size) {
            return Status::IoError("short read while loading model: " + model_path);
        }
        // 5. 仅在需要校验或显式要求指纹时, 直接在已读入内存的 model_bytes 上算 SHA-256 (零额外 I/O, 零 TOCTOU)
        if (!normalized_expected.empty() || compute_sha256) {
            actual_sha256 = ComputeSha256Hex(model_bytes.data(), model_bytes.size());
            if (!normalized_expected.empty() && actual_sha256 != normalized_expected) {
                return Status::RuntimeError("model SHA-256 mismatch: expected " + normalized_expected + ", got " + actual_sha256);
            }
        }
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    } catch (const std::length_error& e) {
        return Status::RuntimeError("invalid allocation while loading RKNN model: " + std::string(e.what()));
    }
}

// rknn_dup_context 复制上下文
Status RknnContext::DuplicateHandle(const RknnContext& primary) {
    auto src = static_cast<rknn_context>(primary.handle_);
    rknn_context dup = 0;
    primary_owner_ = primary.primary_owner_;
    is_dup_ = true;
    const int rc = rknn_dup_context(&src, &dup);
    handle_ = dup;
    if (rc != RKNN_SUCC) {
        return MapRknnError(rc, "rknn_dup_context");
    }
    return dup ? Status::Ok() : Status::RuntimeError("empty duplicated context");
}

// 复制元数据
void RknnContext::CopyMetadata(const RknnContext& primary) {
    input_attrs_ = primary.input_attrs_;
    output_attrs_ = primary.output_attrs_;
    output_descs_ = primary.output_descs_;
    output_mode_ = primary.output_mode_;
    model_sha256_ = primary.model_sha256_;
    breaker_ = primary.breaker_;
    run_timeout_ms_ = primary.run_timeout_ms_;
}

Status RknnContext::DupFrom(const RknnContext& primary, RknnContext& out) try {
    if (&primary == &out || !primary.IsLoaded() || primary.is_dup_ || !primary.can_dup_) {
        return Status::InvalidArgument("dup requires a fresh single primary");
    }
    if (primary.breaker_->IsOpen()) {
        return Status::Unavailable("RKNN circuit open");
    }
    RknnContext child;
    auto status = child.DuplicateHandle(primary);
    if (!status.ok()) {
        return status;
    }
    child.CopyMetadata(primary);
    out = std::move(child);
    return Status::Ok();
} catch (const std::bad_alloc&) {
    return Status::RuntimeError("out of memory");
}

// 一次性加载所有模型上下文
Status RknnContext::LoadFromFile(const std::string& path, std::string_view expected, bool compute, RknnOutputMode mode) {
    std::vector<RknnContext> group;
    auto status = LoadGroup(path, 1, RknnContextMode::DupContext, group, expected, compute, mode, run_timeout_ms_);
    if (!status.ok()) {
        return status;
    }
    *this = std::move(group.front());
    can_dup_ = true;
    return Status::Ok();
}

Status RknnContext::LoadGroup(
    const std::string& path,
    std::size_t count,
    RknnContextMode mode,
    std::vector<RknnContext>& out,
    std::string_view expected,
    bool compute,
    RknnOutputMode output_mode,
    std::uint32_t timeout,
    std::shared_ptr<RknnCircuitBreaker> breaker
) try {
    if (!count || count > out.max_size() || (mode != RknnContextMode::DupContext && mode != RknnContextMode::DualInit)) {
        return Status::InvalidArgument("invalid RKNN group");
    }
    if (!breaker) {
        breaker = std::make_shared<RknnCircuitBreaker>();
    }
    if (breaker->IsOpen()) {
        return Status::Unavailable("RKNN circuit open");
    }
    // 读取模型文件
    std::vector<std::uint8_t> bytes;
    std::string sha;
    auto status = ReadAndVerifyModelBytes(path, expected, compute, bytes, sha);
    if (!status.ok()) {
        return status;
    }
    // 回滚
    std::vector<RknnContext> group(count);
    struct Rollback {
        std::vector<RknnContext>& entries; // 保存上下文

        ~Rollback() {
            while (!entries.empty()) {
                entries.pop_back();
            }
        }
    } rollback{ group };
    auto& primary = group.front();
    for (std::size_t i = 0; i < count; ++i) {
        auto& ctx = group[i];
        // DupContext
        if (i && mode == RknnContextMode::DupContext) {
            status = ctx.DuplicateHandle(primary);
            if (!status.ok()) {
                return status;
            }
        } else {
            // DualInit
            ctx.primary_owner_ = std::make_shared<PrimaryHandle>();
            auto& handle = ctx.primary_owner_->handle;
            const int rc = rknn_init(&handle, bytes.data(), static_cast<std::uint32_t>(bytes.size()), 0, nullptr);
            if (rc != RKNN_SUCC) {
                return MapRknnError(rc, "rknn_init");
            }
            if (!handle) {
                return Status::RuntimeError("empty RKNN context");
            }
            ctx.handle_ = handle;
            // 为 DupContext 模式, 那么第一个释放模型数据, 为 DualInit 模式, 最后一个释放模型数据
            if (mode == RknnContextMode::DupContext || i + 1 == count) {
                std::vector<std::uint8_t>().swap(bytes);
            }
        }
    }
    status = QueryAllTensorAttrs(primary.primary_owner_->handle, primary.input_attrs_, primary.output_attrs_);
    if (!status.ok()) {
        return status;
    }
    primary.output_mode_ = output_mode;
    for (const auto& attr : primary.output_attrs_) {
        status = BuildOutputDesc(attr, output_mode, primary.output_descs_.emplace_back());
        if (!status.ok()) {
            return status;
        }
    }
    primary.model_sha256_ = std::move(sha);
    primary.run_timeout_ms_ = timeout;
    primary.breaker_ = std::move(breaker);
    for (std::size_t i = 1; i < count; ++i) {
        group[i].CopyMetadata(primary);
    }
    out.swap(group);
    return Status::Ok();
} catch (const std::bad_alloc&) {
    return Status::RuntimeError("out of memory");
}

/**
 * 查询已加载 RKNN 上下文的 SDK API 版本与驱动版本
 */
Status RknnContext::QuerySdkVersion(RknnSdkVersion& out) const {
    if (breaker_ && breaker_->IsOpen()) {
        return Status::Unavailable("RKNN circuit open");
    }
    if (!IsLoaded()) {
        return Status::RuntimeError("QuerySdkVersion: context is not loaded");
    }

    rknn_sdk_version ver{};
    const int ret = rknn_query(static_cast<rknn_context>(handle_), RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver));
    if (ret != RKNN_SUCC) {
        return MapRknnError(ret, "rknn_query(RKNN_QUERY_SDK_VERSION)");
    }

    RknnSdkVersion temporary;
    temporary.api_version = BoundedCString(ver.api_version);
    temporary.drv_version = BoundedCString(ver.drv_version);
    out = std::move(temporary);
    return Status::Ok();
}

/**
 * 多个输入 inputs, 多个输出 outputs
 */
Status RknnContext::RunTensors(
    const std::vector<Tensor>& inputs,
    std::vector<Tensor>& outputs
) {
    // 熔断了不能访问
    can_dup_ = false;
    if (breaker_ && breaker_->IsOpen())
        return Status::Unavailable("RKNN circuit open");
    // 1. 检查模型是否加载
    if (!IsLoaded()) {
        return Status::RuntimeError("RunTensors: RKNN model is not loaded");
    }
    // 2. 检查输入数量
    if (inputs.empty() || inputs.size() != input_attrs_.size() || inputs.size() > std::numeric_limits<std::uint32_t>::max()) {
        return Status::InvalidArgument(
            "RunTensors: input tensor count mismatch"
        );
    }
    // 提前校验输出数量合法性
    if (output_attrs_.empty() || output_attrs_.size() > std::numeric_limits<std::uint32_t>::max()) {
        return Status::RuntimeError("RunTensors: invalid output tensor count");
    }
    try {
        const bool dma = inputs.front().GetMemoryType() == MemoryType::DmaBuf;
        if (!dma && bound_outputs_) {
            return Status::Unsupported("native output binding requires a DMA input");
        }
        if (!dma && binding_) {
            return Status::Unsupported("Reload model before switching DMA input to Host");
        }
        // 3. 创建 RKNN 输入数组
        // TODO(perf): 当前每帧会做一次小型堆分配; 实测单线程开销可忽略, 后续 P3 多线程压测若出现分配器竞争再改为复用缓冲
        std::vector<rknn_input> raw_inputs(dma ? 0 : inputs.size());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const Tensor& tensor = inputs[i];
            const RknnTensorInfo& attr = input_attrs_[i];
            const TensorDesc& desc = tensor.Desc();
            // 3.1 检查 Tensor 自身是否合法
            Status status = tensor.Validate();
            if (!status.ok()) {
                return status;
            }
            // 3.2 检查实际数据大小
            const std::size_t bytes = tensor.SizeBytes();
            if (bytes == 0 || bytes > std::numeric_limits<std::uint32_t>::max()) {
                return Status::InvalidArgument("RunTensors: invalid input byte size");
            }
            // 3.3 检查元素数量
            if (desc.NumElements() != attr.n_elems) {
                return Status::InvalidArgument("RunTensors: input element count mismatch");
            }
            // 3.4 转换输入类型
            rknn_tensor_type type{};
            status = MapInputType(desc.dtype, type);
            if (!status.ok()) {
                return status;
            }
            // 3.5 转换输入布局
            rknn_tensor_format fmt{};
            status = MapInputFormat(desc.fmt, fmt);
            if (!status.ok()) {
                return status;
            }
            // 3.6 检查逻辑形状
            if (!InputShapeMatches(desc, attr)) {
                return Status::InvalidArgument("RunTensors: input shape mismatch, index=" + std::to_string(i));
            }
            // todo: 目前禁止混合或多输入时部分绑定, 只支持单输入
            if (tensor.GetMemoryType() == MemoryType::DmaBuf) {
                if (inputs.size() != 1) {
                    return Status::Unsupported("DMA requires a single model input");
                }
                continue;
            }
            // 3.7 填充 RKNN 输入结构体
            rknn_input& input = raw_inputs[i];
            input.index = attr.index;
            input.buf = const_cast<void*>(tensor.RawData());
            input.size = static_cast<std::uint32_t>(bytes);
            input.pass_through = 0;
            input.type = type;
            input.fmt = fmt;
        }
        using Clock = std::chrono::steady_clock;
        using Millis = std::chrono::duration<double, std::milli>;
        const auto prepare_start = profile_outputs_ ? Clock::now() : Clock::time_point{};
        // 4. 判断走 复用路径 还是 首次分配路径
        const bool reuse_outputs = OutputsCanReuse(outputs, output_descs_);
        std::vector<Tensor> allocated;
        if (!reuse_outputs) {
            allocated.reserve(output_attrs_.size());
            for (const TensorDesc& desc : output_descs_) {
                Tensor tensor;
                // 使用不清零分配, 避免驱动写入前的无效双写
                Status status = Tensor::AllocateUninitialized(desc, tensor);
                if (!status.ok()) {
                    return status;
                }
                allocated.push_back(std::move(tensor));
            }
        }
        std::vector<Tensor>& target_outputs = reuse_outputs ? outputs : allocated;
        // 5. 配置 rknn_output, 启用 is_prealloc = 1 直接写入目标 Tensor（绑定路径跳过）
        std::vector<rknn_output> raw_outputs(bound_outputs_ ? 0 : output_attrs_.size());
        for (std::size_t i = 0; i < raw_outputs.size(); ++i) {
            raw_outputs[i].index = static_cast<std::uint32_t>(i);
            raw_outputs[i].want_float = (output_mode_ == RknnOutputMode::Float);
            raw_outputs[i].is_prealloc = 1;
            raw_outputs[i].buf = target_outputs[i].RawMutableData();
            raw_outputs[i].size = static_cast<std::uint32_t>(target_outputs[i].SizeBytes());
        }
        if (profile_outputs_) {
            timing_.prepare_ms += Millis(Clock::now() - prepare_start).count();
        }
        const auto ctx = static_cast<rknn_context>(handle_);
        const auto input_count = static_cast<std::uint32_t>(raw_inputs.size());
        const auto output_count = static_cast<std::uint32_t>(raw_outputs.size());
        // 6. 执行 rknn_inputs_set -> rknn_run -> rknn_outputs_get -> rknn_outputs_release
        // 设备掉线, 超时及严重运行错误立即通知同组的其他核
        auto fail = [&](int rc, const char* api, bool run = false) {
            auto error = MapRknnError(rc, api);
            if (
                rc == RKNN_ERR_TIMEOUT || rc == RKNN_ERR_DEVICE_UNAVAILABLE ||
                (run && (rc == RKNN_ERR_FAIL || rc == RKNN_ERR_CTX_INVALID))
            ) {
                breaker_->Trip(error.message());
            }
            return error;
        };
        if (dma) {
            auto status = BindInput(inputs.front());
            if (!status.ok()) {
                if (status.code() == ErrorCode::TimedOut || status.code() == ErrorCode::Unavailable) {
                    breaker_->Trip(status.message());
                }
                return status;
            }
        } else {
            const int rc = rknn_inputs_set(ctx, input_count, raw_inputs.data());
            if (rc != RKNN_SUCC) {
                return fail(rc, "rknn_inputs_set");
            }
        }
        if (breaker_->IsOpen()) {
            return Status::Unavailable("RKNN circuit open");
        }
        const auto start = Clock::now();
        int ret = rknn_run(ctx, nullptr);
        const auto run_end = Clock::now();
        const auto elapsed = run_end - start;
        auto record_output = [&] {
            if (profile_outputs_) {
                timing_.run_ms += Millis(elapsed).count();
                timing_.fetch_ms += Millis(Clock::now() - run_end).count();
            }
        };
        if (ret != RKNN_SUCC) {
            return fail(ret, "rknn_run", true);
        }
        if (run_timeout_ms_ && elapsed > std::chrono::milliseconds(run_timeout_ms_)) {
            breaker_->Trip("rknn_run exceeded user timeout");
            if (reuse_outputs) {
                outputs.clear();
            }
            return Status::TimedOut("rknn_run exceeded user timeout");
        }
        if (bound_outputs_) {
            bound_outputs_->Unpack(target_outputs);
            record_output();
            if (!reuse_outputs) {
                outputs = std::move(allocated);
            }
            return Status::Ok();
        }
        ret = rknn_outputs_get(ctx, output_count, raw_outputs.data(), nullptr);
        // 即使 is_prealloc = 1, 仍需通过 OutputReleaseGuard 调用 rknn_outputs_release 清理驱动内部状态
        OutputReleaseGuard guard(ctx, output_count, raw_outputs.data(), ret == RKNN_SUCC);
        if (ret != RKNN_SUCC) {
            // rknn_outputs_get 未成功, armed_ = false
            // 复用路径下已可能被部分写入, 清空避免调用方读到半残数据
            if (reuse_outputs) {
                outputs.clear();
            }
            return fail(ret, "rknn_outputs_get");
        }
        // 7. 校验驱动返回的实际输出字节数
        for (std::size_t i = 0; i < raw_outputs.size(); ++i) {
            const std::size_t expected_bytes = output_descs_[i].ByteSize();
            if (raw_outputs[i].buf != target_outputs[i].RawData() || raw_outputs[i].size != expected_bytes) {
                const int release_rc = guard.Release();
                if (reuse_outputs) {
                    outputs.clear();
                }
                if (release_rc != RKNN_SUCC) {
                    return fail(release_rc, "rknn_outputs_release");
                }
                return Status::RuntimeError(
                    "RunTensors: invalid output " + std::to_string(i) +
                    ": expected " + std::to_string(expected_bytes) +
                    " bytes, got " + std::to_string(raw_outputs[i].size) +
                    (raw_outputs[i].buf == nullptr ? " (null buffer)" : "")
                );
            }
        }
        const int release_ret = guard.Release();
        if (release_ret != RKNN_SUCC) {
            if (reuse_outputs) {
                outputs.clear();
            }
            return fail(release_ret, "rknn_outputs_release");
        }
        record_output();
        // 8. 首次分配路径全部成功后才提交, 保证强异常安全
        if (!reuse_outputs) {
            outputs = std::move(allocated);
        }
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    } catch (const std::length_error& e) {
        return Status::RuntimeError("RunTensors: allocation failed: " + std::string(e.what()));
    }
}

/**
 * 设置 NPU 核心运行模式
 */
Status RknnContext::SetCoreMask(std::string_view core_mask) {
    // 即使绑核失败也不再允许 dup
    can_dup_ = false;
    if (breaker_ && breaker_->IsOpen()) {
        return Status::Unavailable("RKNN circuit open");
    }
    if (!IsLoaded()) {
        return Status::RuntimeError("SetCoreMask: RKNN model is not loaded");
    }
    rknn_core_mask mask = RKNN_NPU_CORE_AUTO;
    if (core_mask == "auto") {
        mask = RKNN_NPU_CORE_AUTO;
    } else if (core_mask == "core0") {
        mask = RKNN_NPU_CORE_0;
    } else if (core_mask == "core1") {
        mask = RKNN_NPU_CORE_1;
    } else if (core_mask == "core2") {
        mask = RKNN_NPU_CORE_2;
    } else if (core_mask == "core0_1") {
        mask = RKNN_NPU_CORE_0_1;
    } else if (core_mask == "core0_1_2") {
        mask = RKNN_NPU_CORE_0_1_2;
    } else {
        return Status::InvalidArgument("Invalid RKNN core_mask: " + std::string(core_mask));
    }
    const int ret = rknn_set_core_mask(static_cast<rknn_context>(handle_), mask);
    if (ret != RKNN_SUCC) {
        return MapRknnError(ret, "rknn_set_core_mask");
    }
    return Status::Ok();
}

} // namespace edgeflow