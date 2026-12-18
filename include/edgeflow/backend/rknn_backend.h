#pragma once

#include "edgeflow/backend/inference_backend.h"
#include "edgeflow/backend/rknn_context.h"
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace edgeflow {

// 每个核独立后端
struct RknnPoolConfig {
    ModelConfig model_config;                           // 模型加载配置
    std::vector<std::string> core_masks = { "0", "1" }; // 绑定的核
    std::optional<RknnContextMode> context_mode;        // RKNN上下文模式
    std::optional<std::uint32_t> run_timeout_ms;        // 推理超时时间, 单位 ms
    bool bind_native_outputs = false;                   // 原生 INT8 NC1HWC2 输出零拷贝绑定 + NEON 布局还原
    bool profile_outputs = false;                       // 分段采样 prepare/run/fetch 耗时（基准测试用）
};

// 后端复用池
struct RknnBackendPool {
    std::vector<std::unique_ptr<IInferenceBackend>> backends;   // 推理后端实例列表
    std::shared_ptr<RknnCircuitBreaker> circuit_breaker;        // 熔断器
    RknnContextMode context_mode = RknnContextMode::DupContext; // RKNN上下文模式
    std::uint32_t run_timeout_ms = 1500;                        // 推理超时时间, 单位 ms
    std::string model_sha256;                                   // 已加载模型文件的 64 位小写 SHA-256
};

class RknnBackend final : public IInferenceBackend {
public:
    RknnBackend() = default;
    ~RknnBackend() override = default;
    RknnBackend(const RknnBackend&) = delete;
    RknnBackend& operator=(const RknnBackend&) = delete;
    static Status CreatePool(const RknnPoolConfig& config, RknnBackendPool& out);
    std::shared_ptr<RknnCircuitBreaker> circuit_breaker() const noexcept {
        return ctx_.circuit_breaker();
    }
    Status Load(const ModelConfig& config) override;
    bool IsLoaded() const noexcept override;
    void Reset() noexcept override;
    BackendCapabilities Capabilities() const override;
    const std::vector<TensorDesc>& InputDescs() const noexcept override;
    const std::vector<TensorDesc>& OutputDescs() const noexcept override;
    Status Run(const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) override;
    // 查询底层 RKNN SDK 版本
    Status QuerySdkVersion(RknnSdkVersion& out) const;
    // 保留原生模型属性，用于诊断与日志打印
    const RknnContext& raw_context() const noexcept {
        return ctx_;
    }
    // 获取已加载模型文件的 64 位小写 SHA-256
    const std::string& model_sha256() const noexcept {
        return ctx_.model_sha256();
    }

private:
    RknnBackend(RknnContext ctx, std::vector<TensorDesc> inputs)
        : ctx_(std::move(ctx)), input_descs_(std::move(inputs)) {}

    RknnContext ctx_;
    std::vector<TensorDesc> input_descs_;
    // 输出描述由 ctx_ 缓存，避免维护两套类型映射
};

} // namespace edgeflow