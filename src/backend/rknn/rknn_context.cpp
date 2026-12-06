#include "edgeflow/backend/rknn_context.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/sha256.h"
#include "edgeflow/core/status.h"
#include "rknn_api.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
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
 * 校验单个输出属性并构造对应的 Float32 TensorDesc
 */
Status BuildOutputDesc(const RknnTensorInfo& attr, TensorDesc& out_desc) {
    if (
        attr.n_elems == 0 ||
        attr.n_elems > std::numeric_limits<std::uint32_t>::max() / sizeof(float)
    ) {
        return Status::RuntimeError("RunTensors: invalid element count for output " + std::to_string(attr.index));
    }
    TensorDesc desc{
        attr.name,
        attr.dims,
        DataType::Float32,
        MapFormat(attr.format)
    };
    // 当前阶段不支持分块输出布局
    if (desc.fmt == TensorFormat::NC1HWC2) {
        return Status::Unsupported("NC1HWC2 output is not supported");
    }
    // 未知布局不能冒充普通紧凑张量
    if (desc.fmt == TensorFormat::Undefined && attr.format != "UNDEFINED") {
        return Status::Unsupported("Unknown RKNN output format");
    }
    const std::size_t expected_bytes = static_cast<std::size_t>(attr.n_elems) * sizeof(float);
    if (desc.NumElements() != attr.n_elems || desc.ByteSize() != expected_bytes) {
        return Status::RuntimeError("RunTensors: invalid output descriptor");
    }
    out_desc = std::move(desc);
    return Status::Ok();
}

/**
 * 判断调用方传入的 outputs 是否可以直接复用为 is_prealloc = 1 的目标缓冲
 */
bool OutputsCanReuse(const std::vector<Tensor>& outputs, const std::vector<RknnTensorInfo>& output_attrs) {
    if (outputs.size() != output_attrs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const Tensor& tensor = outputs[i];
        const RknnTensorInfo& attr = output_attrs[i];
        if (
            attr.n_elems == 0 ||
            attr.n_elems > std::numeric_limits<std::uint32_t>::max() / sizeof(float)
        ) {
            return false;
        }
        const TensorFormat expected_fmt = MapFormat(attr.format);
        if (expected_fmt == TensorFormat::NC1HWC2) {
            return false;
        }
        if (expected_fmt == TensorFormat::Undefined && attr.format != "UNDEFINED") {
            return false;
        }
        const std::size_t expected_bytes = static_cast<std::size_t>(attr.n_elems) * sizeof(float);
        if (
            !tensor.Validate().ok() ||
            tensor.Desc().dtype != DataType::Float32 ||
            tensor.Desc().dims != attr.dims ||
            tensor.Desc().fmt != expected_fmt ||
            tensor.SizeBytes() != expected_bytes ||
            tensor.Desc().name != attr.name
        ) {
            return false;
        }
    }
    return true;
}

/**
 * 公共推理逻辑接口, 输入数据 inputs, 输出结果, 数据处理方式 consume
 */
template <typename OutputConsumer>
Status RunWithInputs(
    rknn_context ctx,
    rknn_input* inputs,
    std::uint32_t input_count,
    const std::vector<RknnTensorInfo>& output_attrs,
    OutputConsumer&& consume
) {
    if (output_attrs.empty() || output_attrs.size() > std::numeric_limits<std::uint32_t>::max()) {
        return Status::RuntimeError("Invalid RKNN output tensor count");
    }
    // 1. 提前准备输出描述数组
    std::vector<rknn_output> raw_outputs(output_attrs.size());
    for (std::size_t i = 0; i < raw_outputs.size(); ++i) {
        raw_outputs[i].index = static_cast<std::uint32_t>(i);
        raw_outputs[i].want_float = 1;  // 输出 float 类型
        raw_outputs[i].is_prealloc = 0; // 自动分配内存
    }
    const auto count = static_cast<std::uint32_t>(raw_outputs.size());
    // 2. 设置所有输入
    int ret = rknn_inputs_set(ctx, input_count, inputs);
    if (ret != RKNN_SUCC) {
        return MapRknnError(ret, "rknn_inputs_set");
    }
    // 3. 执行 rknn_run
    ret = rknn_run(ctx, nullptr);
    if (ret != RKNN_SUCC) {
        return MapRknnError(ret, "rknn_run");
    }
    // 4. 获取输出
    ret = rknn_outputs_get(ctx, count, raw_outputs.data(), nullptr);
    const bool any_buffer = std::any_of(raw_outputs.begin(), raw_outputs.end(), [](const rknn_output& item) {
        return item.buf != nullptr;
    });
    // RAII 管理资源, rknn_outputs_get 要配合 rknn_outputs_release 使用
    // ret == RKNN_SUCC || any_buffer, rknn_outputs_get 成功或者部分成功
    OutputReleaseGuard guard(ctx, count, raw_outputs.data(), ret == RKNN_SUCC || any_buffer);
    if (ret != RKNN_SUCC) {
        return MapRknnError(ret, "rknn_outputs_get");
    }
    // 5. 检查并处理每个输出
    for (std::size_t i = 0; i < raw_outputs.size(); ++i) {
        const RknnTensorInfo& attr = output_attrs[i];
        const rknn_output& raw = raw_outputs[i];
        // 不为 0, 不能超出 uint32_t 表示范围
        if (
            attr.n_elems == 0 ||
            attr.n_elems > std::numeric_limits<std::uint32_t>::max() / sizeof(float)
        ) {
            return Status::RuntimeError("RunWithInputs: invalid element count for output " + std::to_string(i));
        }
        const std::size_t expected_bytes = static_cast<std::size_t>(attr.n_elems) * sizeof(float);
        if (raw.buf == nullptr || raw.size != expected_bytes) {
            return Status::RuntimeError(
                "RunWithInputs: invalid float output " + std::to_string(i) +
                ": expected " + std::to_string(expected_bytes) +
                " bytes, got " + std::to_string(raw.size) +
                (raw.buf == nullptr ? " (null buffer)" : "")
            );
        }
        // 由调用者决定如何保存输出
        Status status = consume(attr, raw);
        if (!status.ok()) {
            return status;
        }
    }
    // 6. 这里不是重复释放, 而是检查是否释放成功
    const int release_ret = guard.Release();
    if (release_ret != RKNN_SUCC) {
        return MapRknnError(release_ret, "rknn_outputs_release");
    }
    return Status::Ok();
}

} // namespace

/**
 * 析构时释放持有的 RKNN 上下文资源
 */
RknnContext::~RknnContext() noexcept {
    Reset();
}

/**
 * 移动构造, 接管源对象的 RKNN 句柄与张量属性并置空源对象
 */
RknnContext::RknnContext(RknnContext&& other) noexcept
    : handle_(std::exchange(other.handle_, 0)),
      input_attrs_(std::move(other.input_attrs_)),
      output_attrs_(std::move(other.output_attrs_)),
      model_sha256_(std::move(other.model_sha256_)) {
    other.input_attrs_.clear();
    other.output_attrs_.clear();
    other.model_sha256_.clear();
}

/**
 * 移动赋值, 释放当前资源后接管源对象的 RKNN 句柄与张量属性
 */
RknnContext& RknnContext::operator=(RknnContext&& other) noexcept {
    if (this != &other) {
        Reset();
        handle_ = std::exchange(other.handle_, 0);
        input_attrs_ = std::move(other.input_attrs_);
        output_attrs_ = std::move(other.output_attrs_);
        model_sha256_ = std::move(other.model_sha256_);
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
    if (handle_ != 0) {
        (void)rknn_destroy(static_cast<rknn_context>(handle_));
        handle_ = 0;
    }
    input_attrs_.clear();
    output_attrs_.clear();
    model_sha256_.clear();
}

/**
 * 校验并加载指定路径的 RKNN 模型, 初始化上下文并缓存输入输出张量属性
 */
Status RknnContext::LoadFromFile(const std::string& model_path, std::string_view expected_sha256, bool compute_sha256) {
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
        std::vector<std::uint8_t> model_bytes(static_cast<std::size_t>(file_size));
        const auto read_size = static_cast<std::streamsize>(file_size);
        in.read(reinterpret_cast<char*>(model_bytes.data()), read_size);
        if (in.gcount() != read_size) {
            return Status::IoError("short read while loading model: " + model_path);
        }
        // 5. 仅在需要校验或显式要求指纹时, 直接在已读入内存的 model_bytes 上算 SHA-256 (零额外 I/O, 零 TOCTOU)
        std::string actual_sha256;
        if (!normalized_expected.empty() || compute_sha256) {
            actual_sha256 = ComputeSha256Hex(model_bytes.data(), model_bytes.size());
            if (!normalized_expected.empty() && actual_sha256 != normalized_expected) {
                return Status::RuntimeError("model SHA-256 mismatch: expected " + normalized_expected + ", got " + actual_sha256);
            }
        }
        // 6. 初始化模型
        rknn_context new_ctx = 0;
        const int ret = rknn_init(&new_ctx, model_bytes.data(), static_cast<std::uint32_t>(model_bytes.size()), 0, nullptr);
        if (ret != RKNN_SUCC) {
            if (new_ctx != 0) {
                (void)rknn_destroy(new_ctx);
            }
            return MapRknnError(ret, "rknn_init");
        }
        if (new_ctx == 0) {
            return Status::RuntimeError("rknn_init returned RKNN_SUCC but context is zero");
        }
        // 7. 转换为自己的 RknnContext 类型管理
        RknnContext candidate;
        candidate.handle_ = static_cast<std::uint64_t>(new_ctx);
        Status status = QueryAllTensorAttrs(new_ctx, candidate.input_attrs_, candidate.output_attrs_);
        if (!status.ok()) {
            return status;
        }
        candidate.model_sha256_ = std::move(actual_sha256);
        *this = std::move(candidate);
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    } catch (const std::length_error& e) {
        return Status::RuntimeError("invalid allocation while loading RKNN model: " + std::string(e.what()));
    }
}

/**
 * 查询已加载 RKNN 上下文的 SDK API 版本与驱动版本
 */
Status RknnContext::QuerySdkVersion(RknnSdkVersion& out) const {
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
 * 使用单路 NHWC 格式的 RGB uint8 输入执行一次 RKNN 推理, 并以 float 数组返回所有输出张量
 * todo 可以用 RunTensors, RunWithInputs 替换接口, 这里暂时先不实现
 */
Status RknnContext::RunRgbUint8(
    const std::uint8_t* input_data,
    std::size_t input_size,
    std::vector<std::vector<float>>& outputs
) {
    // 1. 判断模型是否加载
    if (!IsLoaded()) {
        return Status::RuntimeError("RunRgbUint8: RKNN model is not loaded");
    }
    // 2. 检查数据
    if (input_attrs_.size() != 1) {
        return Status::InvalidArgument(
            "RunRgbUint8 requires exactly one input tensor; got " +
            std::to_string(input_attrs_.size())
        );
    }
    if (input_data == nullptr) {
        return Status::InvalidArgument("RunRgbUint8: input_data is null");
    }
    // tocheck 上限与非空校验
    if (input_size == 0 || input_size > std::numeric_limits<std::uint32_t>::max()) {
        return Status::InvalidArgument("RunRgbUint8: invalid input size");
    }
    const std::size_t expected_bytes = static_cast<std::size_t>(input_attrs_[0].n_elems) * sizeof(std::uint8_t);
    if (input_size != expected_bytes) {
        return Status::InvalidArgument(
            "RunRgbUint8: input size mismatch: got " +
            std::to_string(input_size) +
            ", expected " +
            std::to_string(expected_bytes)
        );
    }
    if (output_attrs_.empty() || output_attrs_.size() > std::numeric_limits<std::uint32_t>::max()) {
        return Status::RuntimeError("RunRgbUint8: invalid output tensor count");
    }
    const auto ctx = static_cast<rknn_context>(handle_);
    try {
        // 3. 配置输入数据结构体
        rknn_input input{};
        input.index = 0;
        input.buf = const_cast<std::uint8_t*>(input_data);
        input.size = static_cast<std::uint32_t>(input_size);
        input.pass_through = 0; // 不使用 pass_through 方式
        input.type = RKNN_TENSOR_UINT8;
        input.fmt = RKNN_TENSOR_NHWC;
        int ret = rknn_inputs_set(ctx, 1, &input);
        if (ret != RKNN_SUCC) {
            return MapRknnError(ret, "rknn_inputs_set");
        }
        // 4. 执行 rknn_run
        ret = rknn_run(ctx, nullptr);
        if (ret != RKNN_SUCC) {
            return MapRknnError(ret, "rknn_run");
        }
        // 5. 配置输出结构体
        std::vector<rknn_output> raw_outputs(output_attrs_.size());
        for (std::size_t i = 0; i < raw_outputs.size(); ++i) {
            raw_outputs[i].index = static_cast<std::uint32_t>(i);
            raw_outputs[i].want_float = 1;  // 输出为 float 类型
            raw_outputs[i].is_prealloc = 0; // 自动申请内存
        }
        const auto count = static_cast<std::uint32_t>(raw_outputs.size());
        // 6. 获得输出数据结构体
        ret = rknn_outputs_get(ctx, count, raw_outputs.data(), nullptr);
        const bool any_buffer = std::any_of(raw_outputs.begin(), raw_outputs.end(), [](const rknn_output& item) {
            return item.buf != nullptr;
        });
        // RAII 管理资源, rknn_outputs_get 要配合 rknn_outputs_release 使用
        // ret == RKNN_SUCC || any_buffer, rknn_outputs_get 成功或者部分成功
        OutputReleaseGuard guard(ctx, count, raw_outputs.data(), ret == RKNN_SUCC || any_buffer);
        if (ret != RKNN_SUCC) {
            return MapRknnError(ret, "rknn_outputs_get");
        }
        // 7. 提取输出数据
        std::vector<std::vector<float>> new_outputs;
        new_outputs.reserve(raw_outputs.size());
        for (std::size_t i = 0; i < raw_outputs.size(); ++i) {
            const auto& attr = output_attrs_[i];
            const auto& raw = raw_outputs[i];
            // 不为 0, 不能超出 uint32_t 表示范围
            if (
                attr.n_elems == 0 ||
                attr.n_elems > std::numeric_limits<std::uint32_t>::max() / sizeof(float)
            ) {
                return Status::RuntimeError("RunRgbUint8: invalid element count for output " + std::to_string(i));
            }
            const std::size_t expected_bytes = static_cast<std::size_t>(attr.n_elems) * sizeof(float);
            if (raw.buf == nullptr || raw.size != expected_bytes) {
                return Status::RuntimeError(
                    "RunRgbUint8: invalid float output " + std::to_string(i) +
                    ": expected " + std::to_string(expected_bytes) +
                    " bytes, got " + std::to_string(raw.size) +
                    (raw.buf == nullptr ? " (null buffer)" : "")
                );
            }
            std::vector<float> values(attr.n_elems);
            std::memcpy(values.data(), raw.buf, expected_bytes);
            new_outputs.push_back(std::move(values));
        }
        // 这里不是重复释放, 而是检查是否释放成功
        const int release_ret = guard.Release();
        if (release_ret != RKNN_SUCC) {
            return MapRknnError(release_ret, "rknn_outputs_release");
        }
        outputs = std::move(new_outputs);
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    } catch (const std::length_error& e) {
        return Status::RuntimeError("RunRgbUint8: allocation failed: " + std::string(e.what()));
    }
}

/**
 * 多个输入 inputs, 多个输出 outputs
 */
Status RknnContext::RunTensors(
    const std::vector<Tensor>& inputs,
    std::vector<Tensor>& outputs
) {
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
        // 3. 创建 RKNN 输入数组
        std::vector<rknn_input> raw_inputs(inputs.size());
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
            // 3.7 填充 RKNN 输入结构体
            rknn_input& input = raw_inputs[i];
            input.index = attr.index;
            input.buf = const_cast<void*>(tensor.RawData());
            input.size = static_cast<std::uint32_t>(bytes);
            input.pass_through = 0;
            input.type = type;
            input.fmt = fmt;
        }
        // 4. 判断走 复用路径 还是 首次分配路径
        const bool reuse_outputs = OutputsCanReuse(outputs, output_attrs_);
        std::vector<Tensor> allocated;
        if (!reuse_outputs) {
            allocated.reserve(output_attrs_.size());
            for (const RknnTensorInfo& attr : output_attrs_) {
                TensorDesc desc;
                Status status = BuildOutputDesc(attr, desc);
                if (!status.ok()) {
                    return status;
                }
                Tensor tensor;
                // 使用不清零分配, 避免驱动写入前的无效双写
                status = Tensor::AllocateUninitialized(std::move(desc), tensor);
                if (!status.ok()) {
                    return status;
                }
                allocated.push_back(std::move(tensor));
            }
        }
        std::vector<Tensor>& target_outputs = reuse_outputs ? outputs : allocated;
        // 5. 配置 rknn_output, 启用 is_prealloc = 1 直接写入目标 Tensor
        std::vector<rknn_output> raw_outputs(output_attrs_.size());
        for (std::size_t i = 0; i < raw_outputs.size(); ++i) {
            raw_outputs[i].index = static_cast<std::uint32_t>(i);
            raw_outputs[i].want_float = 1;
            raw_outputs[i].is_prealloc = 1;
            raw_outputs[i].buf = target_outputs[i].MutableData<float>();
            raw_outputs[i].size = static_cast<std::uint32_t>(target_outputs[i].SizeBytes());
        }
        const auto ctx = static_cast<rknn_context>(handle_);
        const auto input_count = static_cast<std::uint32_t>(raw_inputs.size());
        const auto output_count = static_cast<std::uint32_t>(raw_outputs.size());
        // 6. 执行 rknn_inputs_set -> rknn_run -> rknn_outputs_get -> rknn_outputs_release
        int ret = rknn_inputs_set(ctx, input_count, raw_inputs.data());
        if (ret != RKNN_SUCC) {
            return MapRknnError(ret, "rknn_inputs_set");
        }
        ret = rknn_run(ctx, nullptr);
        if (ret != RKNN_SUCC) {
            return MapRknnError(ret, "rknn_run");
        }
        ret = rknn_outputs_get(ctx, output_count, raw_outputs.data(), nullptr);
        // 即使 is_prealloc = 1, 仍需通过 OutputReleaseGuard 调用 rknn_outputs_release 清理驱动内部状态
        OutputReleaseGuard guard(ctx, output_count, raw_outputs.data(), ret == RKNN_SUCC);
        if (ret != RKNN_SUCC) {
            // 复用路径下已可能被部分写入, 清空避免调用方读到半残数据
            if (reuse_outputs) {
                outputs.clear();
            }
            return MapRknnError(ret, "rknn_outputs_get");
        }
        // 7. 校验驱动返回的实际输出字节数
        for (std::size_t i = 0; i < raw_outputs.size(); ++i) {
            const std::size_t expected_bytes = static_cast<std::size_t>(output_attrs_[i].n_elems) * sizeof(float);
            if (raw_outputs[i].buf == nullptr || raw_outputs[i].size != expected_bytes) {
                (void)guard.Release();
                if (reuse_outputs) {
                    outputs.clear();
                }
                return Status::RuntimeError(
                    "RunTensors: invalid float output " + std::to_string(i) +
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
            return MapRknnError(release_ret, "rknn_outputs_release");
        }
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