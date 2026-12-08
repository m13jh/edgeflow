#pragma once

#include "edgeflow/preprocess/preprocessor.h"
#include <atomic>
#include <cstddef>

namespace edgeflow {

// rga 失败, 是否允许退回 cpu 处理
struct RgaPreprocessorOptions {
    bool allow_cpu_fallback = true;
};

struct RgaPreprocessorStats {
    std::size_t rga_runs = 0;      // rga 使用次数
    std::size_t cpu_fallbacks = 0; // 退回 cpu 的次数
};

class RgaPreprocessor final : public IPreprocessor {
public:
    explicit RgaPreprocessor(const RgaPreprocessorOptions& options = {})
        : options_(options) {}

    const char* Name() const noexcept override {
        return "rga";
    }

    Status Run(
        const Frame& src,
        const PreprocessConfig& config,
        Tensor& dst,
        LetterboxInfo* out_info = nullptr
    ) override;

    // 分别统计 RGA 成功次数和转交 CPU 的次数
    RgaPreprocessorStats
    Stats() const noexcept {
        return { rga_runs_.load(std::memory_order_relaxed), cpu_fallbacks_.load(std::memory_order_relaxed) };
    }

private:
    // 当前平台和编译实现是否保证这种原子类型始终是无锁的
    static_assert(
        std::atomic<std::size_t>::is_always_lock_free,
        "RgaPreprocessor requires lock-free atomic counters"
    );
    const RgaPreprocessorOptions options_;
    // 不使用 RgaPreprocessorStats 是为了原子统计数据, 避免多线程问题
    // 内部原子计数器 + 外部普通快照
    std::atomic<std::size_t> rga_runs_{ 0 };
    std::atomic<std::size_t> cpu_fallbacks_{ 0 };
};

} // namespace edgeflow