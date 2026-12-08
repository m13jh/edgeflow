#pragma once

#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/status.h"
#include "edgeflow/postprocess/detection.h"
#include "edgeflow/preprocess/frame.h"
#include <array>
#include <cstdint>

namespace edgeflow {

/**
 * 图像缩放模式
 */
enum class ResizeMode {
    Stretch = 0, // 直接拉伸至目标宽高 (分类模型常用)
    Letterbox,   // 等比缩放并居中填充边框 (目标检测模型常用)
};

const char* ResizeModeName(ResizeMode mode) noexcept;

/**
 * 预处理配置参数
 */
struct PreprocessConfig {
    std::uint32_t dst_width = 0;                               // 目标宽
    std::uint32_t dst_height = 0;                              // 目标高
    PixelFormat dst_format = PixelFormat::RGB888;              // 仅支持 RGB888 / BGR888
    TensorFormat dst_layout = TensorFormat::NHWC;              // 仅支持 NHWC / NCHW
    ResizeMode resize_mode = ResizeMode::Letterbox;            // 缩放策略
    std::array<std::uint8_t, 3> pad_value = { 114, 114, 114 }; // Letterbox 边框填充像素 (按 dst_format 通道顺序)
    std::string output_name;                                   // 输出张量名称 (可为空)

    Status Validate() const;
    // 校验配置并构造输出 UInt8 TensorDesc (NHWC: [1, H, W, 3], NCHW: [1, 3, H, W])
    Status BuildOutputTensorDesc(TensorDesc& out) const;
};

/**
 * 预处理对应的原图到模型输入的几何映射信息 (统一覆盖 Stretch 与 Letterbox)
 */
struct LetterboxInfo {
    std::uint32_t src_width = 0;      // 源宽度
    std::uint32_t src_height = 0;     // 源高度
    std::uint32_t dst_width = 0;      // 目标宽度
    std::uint32_t dst_height = 0;     // 目标高度
    std::uint32_t resized_width = 0;  // resize 后有效内容区缩放后宽度
    std::uint32_t resized_height = 0; // resize 后有效内容区缩放后高度
    std::uint32_t pad_left = 0;       // 左侧填充宽度 (Stretch 下为 0)
    std::uint32_t pad_top = 0;        // 顶部填充高度 (Stretch 下为 0)
    float scale_x = 1.0f;             // 实际 X 方向缩放比 (resized_width / src_width)
    float scale_y = 1.0f;             // 实际 Y 方向缩放比 (resized_height / src_height)
    ResizeMode resize_mode = ResizeMode::Letterbox;

    Status Validate() const;
};

/**
 * 计算原图到目标尺寸的缩放与填充几何参数 (供 CPU 与 RGA 预处理器共用, 确保几何完全一致)
 */
Status ComputeLetterboxInfo(
    std::uint32_t src_width,
    std::uint32_t src_height,
    const PreprocessConfig& config,
    LetterboxInfo& out
);

/**
 * 将模型输入坐标系下的检测框反算回原图坐标系并裁剪至 [0, src_width] x [0, src_height],
 * 裁剪后退化为零面积的无效框将被剔除
 */
Status MapDetectionsToOriginal(
    const LetterboxInfo& info,
    std::vector<Detection>& detections
);

bool CanReuseOutput(const Tensor& dst, const TensorDesc& expected) noexcept;

/**
 * 通用图像预处理器抽象接口 (CPU / RGA / CUDA 等实现共享同一契约)
 */
class IPreprocessor {
public:
    virtual ~IPreprocessor() = default;
    IPreprocessor(const IPreprocessor&) = delete;
    IPreprocessor& operator=(const IPreprocessor&) = delete;

    // 返回预处理器名称 (如 "cpu" / "rga"), 用于日志与压测报告
    virtual const char* Name() const noexcept = 0;

    // 执行色彩转换与缩放/Letterbox:
    // - 支持复用调用方传入的 dst Tensor (当描述与字节数完全匹配时原地覆写)
    // - out_info 非空时输出本次缩放的几何映射信息 (分类等无需坐标反算的场景可传 nullptr)
    virtual Status Run(
        const Frame& src,
        const PreprocessConfig& config,
        Tensor& dst,
        LetterboxInfo* out_info = nullptr
    ) = 0;

protected:
    IPreprocessor() = default;
};

} // namespace edgeflow