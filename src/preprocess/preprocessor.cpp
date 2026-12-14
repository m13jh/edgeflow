#include "edgeflow/preprocess/preprocessor.h"
#include "edgeflow/core/status.h"
#include "edgeflow/postprocess/detection.h"
#include "edgeflow/preprocess/frame.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <utility>

namespace edgeflow {
namespace {

bool IsSupportedOutputFormat(PixelFormat fmt) noexcept {
    return fmt == PixelFormat::RGB888 || fmt == PixelFormat::BGR888;
}

bool IsSupportedOutputLayout(TensorFormat fmt) noexcept {
    return fmt == TensorFormat::NHWC || fmt == TensorFormat::NCHW;
}

bool IsValidResizeMode(ResizeMode mode) noexcept {
    return mode == ResizeMode::Stretch || mode == ResizeMode::Letterbox;
}

/**
 * 将缩放后的值严格控制在 [1, max_dim]
 * scaled: 缩放后的值, 可以是任意浮点数
 */
std::uint32_t ClampRoundedDimension(double scaled, std::uint32_t max_dim) noexcept {
    const double rounded = std::round(scaled); // 四舍五入
    if (!std::isfinite(rounded) || rounded < 1.0) {
        return 1;
    }
    const double max_d = static_cast<double>(max_dim);
    if (rounded > max_d) {
        return max_dim;
    }
    return static_cast<std::uint32_t>(rounded);
}

} // namespace

const char* ResizeModeName(ResizeMode mode) noexcept {
    switch (mode) {
    case ResizeMode::Stretch:
        return "stretch";
    case ResizeMode::Letterbox:
        return "letterbox";
    default:
        return "unknown";
    }
}

Status PreprocessConfig::Validate() const {
    if (dst_width == 0 || dst_height == 0) {
        return Status::InvalidArgument("PreprocessConfig dst_width and dst_height must be non-zero");
    }
    if (!IsSupportedOutputFormat(dst_format)) {
        return Status::InvalidArgument("PreprocessConfig dst_format must be RGB888 or BGR888");
    }
    if (!IsSupportedOutputLayout(dst_layout)) {
        return Status::InvalidArgument("PreprocessConfig dst_layout must be NHWC or NCHW");
    }
    if (!IsValidResizeMode(resize_mode)) {
        return Status::InvalidArgument("PreprocessConfig resize_mode is invalid");
    }
    constexpr std::size_t kMaxBytes = std::numeric_limits<std::uint32_t>::max();
    const std::size_t w = static_cast<std::size_t>(dst_width);
    const std::size_t h = static_cast<std::size_t>(dst_height);
    if (w > kMaxBytes / 3 || h > kMaxBytes / (w * 3)) {
        return Status::InvalidArgument("PreprocessConfig output tensor byte size overflow");
    }
    return Status::Ok();
}

Status PreprocessConfig::BuildOutputTensorDesc(TensorDesc& out) const {
    Status status = Validate();
    if (!status.ok()) {
        return status;
    }
    try {
        TensorDesc tmp;
        tmp.name = output_name;
        tmp.dtype = DataType::UInt8;
        tmp.fmt = dst_layout;
        tmp.dims = (dst_layout == TensorFormat::NHWC)
                       ? std::vector<std::uint32_t>{ 1, dst_height, dst_width, 3 }
                       : std::vector<std::uint32_t>{ 1, 3, dst_height, dst_width };
        out = std::move(tmp);
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
}

Status LetterboxInfo::Validate() const {
    if (src_width == 0 || src_height == 0 || dst_width == 0 || dst_height == 0) {
        return Status::InvalidArgument("LetterboxInfo source and destination dimensions must be non-zero");
    }
    if (resized_width == 0 || resized_height == 0) {
        return Status::InvalidArgument("LetterboxInfo resized dimensions must be non-zero");
    }
    if (!IsValidResizeMode(resize_mode)) {
        return Status::InvalidArgument("LetterboxInfo resize_mode is invalid");
    }
    if (resized_width > dst_width || pad_left > dst_width - resized_width) {
        return Status::InvalidArgument("LetterboxInfo horizontal region exceeds dst_width");
    }
    if (resized_height > dst_height || pad_top > dst_height - resized_height) {
        return Status::InvalidArgument("LetterboxInfo vertical region exceeds dst_height");
    }
    if (!std::isfinite(scale_x) || scale_x <= 0.0f || !std::isfinite(scale_y) || scale_y <= 0.0f) {
        return Status::InvalidArgument("LetterboxInfo scale_x and scale_y must be finite and positive");
    }
    return Status::Ok();
}

Status ComputeLetterboxInfo(
    std::uint32_t src_width,
    std::uint32_t src_height,
    const PreprocessConfig& config,
    LetterboxInfo& out
) {
    if (src_width == 0 || src_height == 0) {
        return Status::InvalidArgument("ComputeLetterboxInfo: src_width and src_height must be non-zero");
    }
    Status status = config.Validate();
    if (!status.ok()) {
        return status;
    }
    LetterboxInfo tmp;
    tmp.src_width = src_width;
    tmp.src_height = src_height;
    tmp.dst_width = config.dst_width;
    tmp.dst_height = config.dst_height;
    tmp.resize_mode = config.resize_mode;
    if (config.resize_mode == ResizeMode::Stretch) {
        tmp.resized_width = config.dst_width;
        tmp.resized_height = config.dst_height;
        tmp.pad_left = 0;
        tmp.pad_top = 0;
    } else {
        // 使用 double 计算等比缩放系数, 避免大分辨率下 float 舍入漂移
        const double rx = static_cast<double>(config.dst_width) / static_cast<double>(src_width);
        const double ry = static_cast<double>(config.dst_height) / static_cast<double>(src_height);
        const double r = std::min(rx, ry); // 等比例缩放
        tmp.resized_width = ClampRoundedDimension(static_cast<double>(src_width) * r, config.dst_width);
        tmp.resized_height = ClampRoundedDimension(static_cast<double>(src_height) * r, config.dst_height);
        tmp.pad_left = (config.dst_width - tmp.resized_width) / 2;
        tmp.pad_top = (config.dst_height - tmp.resized_height) / 2;
    }
    // 使用取整后的实际有效区缩放比, 确保有效区边界精确映射回原图 [0, src_w] x [0, src_h]
    tmp.scale_x = static_cast<float>(static_cast<double>(tmp.resized_width) / static_cast<double>(src_width));
    tmp.scale_y = static_cast<float>(static_cast<double>(tmp.resized_height) / static_cast<double>(src_height));
    status = tmp.Validate();
    if (!status.ok()) {
        return status;
    }
    out = std::move(tmp);
    return Status::Ok();
}

Status MapDetectionsToOriginal(
    const LetterboxInfo& info,
    std::vector<Detection>& detections
) {
    Status status = info.Validate();
    if (!status.ok()) {
        return status;
    }
    const float pad_x = static_cast<float>(info.pad_left);
    const float pad_y = static_cast<float>(info.pad_top);
    const float max_x = static_cast<float>(info.src_width);
    const float max_y = static_cast<float>(info.src_height);
    try {
        std::vector<Detection> mapped;
        mapped.reserve(detections.size());
        for (const Detection& det : detections) {
            if (
                !std::isfinite(det.x1) || !std::isfinite(det.y1) ||
                !std::isfinite(det.x2) || !std::isfinite(det.y2)
            ) {
                return Status::InvalidArgument("MapDetectionsToOriginal: detection box contains non-finite coordinates");
            }
            // 算回原坐标
            const float orig_x1 = std::clamp((det.x1 - pad_x) / info.scale_x, 0.0f, max_x);
            const float orig_y1 = std::clamp((det.y1 - pad_y) / info.scale_y, 0.0f, max_y);
            const float orig_x2 = std::clamp((det.x2 - pad_x) / info.scale_x, 0.0f, max_x);
            const float orig_y2 = std::clamp((det.y2 - pad_y) / info.scale_y, 0.0f, max_y);
            // 完全落在灰边内或反转退化为零面积的框直接剔除
            if (orig_x2 <= orig_x1 || orig_y2 <= orig_y1) {
                continue;
            }
            Detection out_det = det;
            out_det.x1 = orig_x1;
            out_det.y1 = orig_y1;
            out_det.x2 = orig_x2;
            out_det.y2 = orig_y2;
            mapped.push_back(out_det);
        }
        detections = std::move(mapped);
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
}

/**
 * 判断输出 Tensor 是否可以复用
 */
bool CanReuseOutput(const Tensor& dst, const TensorDesc& expected) noexcept {
    // Host 与 DMA 均可复用, CPU 路径单独限制写入
    if (!dst.Validate().ok()) {
        return false;
    }
    const TensorDesc& actual = dst.Desc();
    return actual.name == expected.name &&
           actual.dims == expected.dims &&
           actual.dtype == expected.dtype &&
           actual.quant == expected.quant &&
           actual.fmt == expected.fmt &&
           dst.SizeBytes() == expected.ByteSize();
}

} // namespace edgeflow