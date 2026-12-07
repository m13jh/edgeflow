#pragma once

#include "edgeflow/preprocess/preprocessor.h"

namespace edgeflow {

/**
 * CPU 图像预处理器参考实现 (零外部依赖, x86_64/ARM64 通用):
 * - 支持输入格式: RGB888 / BGR888 / RGBA8888 / NV12 (支持对齐 stride 与 NV12 uv_offset_bytes)
 * - 支持输出格式与布局: RGB888 / BGR888, NHWC / NCHW (UInt8)
 * - 支持 Stretch / Letterbox 双线性缩放 (像素中心对齐, 与 OpenCV INTER_LINEAR / RGA 对齐)
 * - 同尺寸同格式 NHWC 走无损 memcpy 快路径; 输出 Tensor 匹配时原地复用缓冲
 */
class CpuPreprocessor final : public IPreprocessor {
public:
    CpuPreprocessor() = default;
    ~CpuPreprocessor() override = default;

    const char* Name() const noexcept override {
        return "cpu";
    }

    Status Run(
        const Frame& src,
        const PreprocessConfig& config,
        Tensor& dst,
        LetterboxInfo* out_info = nullptr
    ) override;
};

} // namespace edgeflow
