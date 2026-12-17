#pragma once

#include "edgeflow/backend/inference_backend.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace edgeflow {

struct MockBackendSpec {
    // 输入张量描述
    std::vector<TensorDesc> input_descs{
        { "input", { 1, 224, 224, 3 }, DataType::UInt8, TensorFormat::NHWC }
    };
    // 输出张量描述
    std::vector<TensorDesc> output_descs{
        { "output", { 1, 1001 }, DataType::Float32, TensorFormat::Undefined }
    };
    bool check_model_file_exists = false;              // 是否检查模型文件存在
    std::string simulated_model_sha256 = "";           // 纯内存虚拟模型的模拟 SHA-256, 为空时默认对 model_path 计算
    Status forced_load_status = Status::Ok();          // 强制的加载状态
    Status forced_run_status = Status::Ok();           // 强制的运行状态
    std::uint64_t run_delay_us = 0;                    // 模拟运行延迟 (微秒 us)
    std::function<Status(std::size_t)> fault_injector; // 按次故障注入回调 (attempt 从 1 开始)
    std::function<void(std::size_t)> on_run_enter;     // run 前回调 (attempt 从 1 开始)
    std::function<void(std::size_t)> on_run_exit;      // run 后回调 (attempt 从 1 开始)
};

class MockBackend final : public IInferenceBackend {
public:
    explicit MockBackend(MockBackendSpec spec = {})
        : spec_(std::move(spec)) {}
    ~MockBackend() override = default;

    Status Load(const ModelConfig& config) override;
    void Reset() noexcept override;
    BackendCapabilities Capabilities() const override;

    bool IsLoaded() const noexcept override {
        return loaded_;
    }

    const std::vector<TensorDesc>& InputDescs() const noexcept override {
        return input_descs_;
    }

    const std::vector<TensorDesc>& OutputDescs() const noexcept override {
        return output_descs_;
    }

    Status Run(const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) override;

    /**
     * 成功运行次数
     */
    std::size_t run_count() const noexcept {
        return run_count_.load();
    }

    // 可跨线程查询尝试次数
    std::size_t attempt_count() const noexcept {
        return attempt_count_.load();
    }

    /**
     * 获取已加载虚拟或真实模型的 64 位小写 SHA-256
     */
    const std::string& model_sha256() const noexcept {
        return model_sha256_;
    }

private:
    MockBackendSpec spec_;
    bool loaded_ = false;
    bool fail_run_ = false;
    std::uint64_t run_delay_us_ = 0;              // 模拟运行延时
    std::atomic<std::size_t> attempt_count_{ 0 }; // 尝试运行数
    std::atomic<std::size_t> run_count_{ 0 };     // 成功运行数
    std::vector<TensorDesc> input_descs_;
    std::vector<TensorDesc> output_descs_;
    std::string model_sha256_;
};

} // namespace edgeflow
