#pragma once

#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/image_io.h"
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string_view>

namespace edgeflow::cli {

inline constexpr int kExitOk = 0;
inline constexpr int kExitHealthFailed = 1;
inline constexpr int kExitUsage = 2;

// 将字符串严格解析为无符号整数, 包含非数字字符、负号或溢出时返回 false
bool ParseSize(std::string_view text, std::size_t& out);

// 严格解析有限浮点数, 拒绝前后空白、尾随非法字符、溢出及 NaN/Inf
bool ParseFloat(const char* text, float& out) noexcept;

// 打印 edgeflow 命令行帮助信息与退出码说明
void PrintUsage(std::ostream& os);

// 打印版本号、Git 提交、构建类型、目标架构及后端开关
void PrintVersion();

// 校验解码后的 RGB 图像尺寸与模型单输入张量的批次、通道数及宽高是否匹配
bool CheckImageShape(
    const TensorDesc& input,
    const RgbImage& image,
    const char* cmd_prefix = "edgeflow infer"
);

// 仅校验模型单输入张量是否为 batch=1, 3 通道 (NHWC/NCHW) 并提取期望宽高, 不再要求原图尺寸匹配
bool ExtractImageInputShape(
    const TensorDesc& input,
    std::uint32_t& model_width,
    std::uint32_t& model_height,
    const char* cmd_prefix = "edgeflow infer"
);

} // namespace edgeflow::cli
