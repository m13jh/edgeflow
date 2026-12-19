#pragma once

#include "edgeflow/core/config.h"

namespace edgeflow::cli {

// 执行异步并发调度器压测 (由 YAML 配置驱动)
int RunBenchScheduler(const BenchSchedulerConfig& cfg);

} // namespace edgeflow::cli
