#pragma once

namespace edgeflow::cli {

// 不依赖模型或 RKNN 的预处理压测入口
int RunBenchPreprocessCommand(int argc, char* argv[]);

} // namespace edgeflow::cli
