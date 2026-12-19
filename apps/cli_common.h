#pragma once

#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/config.h"
#include "edgeflow/core/image_io.h"
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>

namespace edgeflow::cli {

inline constexpr int kExitOk = 0;
inline constexpr int kExitHealthFailed = 1;
inline constexpr int kExitUsage = 2;

// 解析统一配置参数: -c <path> / --config <path> / --config=<path> 或 --help / -h
// 返回 kExitOk 表示继续执行 (需先检查 show_help), 返回 kExitUsage 表示参数错误
int ParseConfigFlag(
    int argc,
    char* argv[],
    const char* cmd_name,
    bool required,
    std::optional<std::string>& config_path,
    bool& show_help
);

// 加载并校验 YAML 配置文件 (语法/字段非法返回 2, 缺失/IO 错误返回 1)
int LoadConfigOrReport(const char* cmd_name, const std::string& path, ScenarioConfig& out);

// 打印 edgeflow 命令行帮助信息与退出码说明
void PrintUsage(std::ostream& os);

// 打印版本号, Git 提交, 构建类型, 目标架构及后端开关
void PrintVersion();

// 校验解码后的 RGB 图像尺寸与模型单输入张量的批次, 通道数及宽高是否匹配
bool CheckImageShape(
    const TensorDesc& input,
    const RgbImage& image,
    const char* cmd_prefix = "edgeflow infer"
);

// 仅校验模型单输入张量是否为 batch=1, 3 通道 (NHWC/NCHW) 并提取期望宽高
bool ExtractImageInputShape(
    const TensorDesc& input,
    std::uint32_t& model_width,
    std::uint32_t& model_height,
    const char* cmd_prefix = "edgeflow infer"
);

} // namespace edgeflow::cli
