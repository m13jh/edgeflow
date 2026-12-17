#include "edgeflow/backend/mock_backend.h"
#include "edgeflow/core/sha256.h"
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

namespace edgeflow {
namespace {

constexpr std::uint32_t kMaxGeneratedOutputs = 64;

struct MockOptions {
    std::uint32_t num_outputs = 0;
    std::optional<std::uint64_t> delay_us;
    bool fail_run = false;
};

// 最大延时
constexpr auto kMaxDelayUs = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::duration::max()).count();

// 强制失败, 注入异常和正常返回都要触发退出钩子
struct RunExit {
    const MockBackendSpec& spec; // Mock 配置
    std::size_t attempt;         // run 尝试次数

    ~RunExit() {
        // 运行 run 后回调
        if (spec.on_run_exit) {
            try {
                spec.on_run_exit(attempt);
            } catch (...) {
                // 观察钩子不能覆盖本次推理结果。
            }
        }
    }
};

/**
 * 校验 MockBackend 私有配置
 */
Status ParseOptions(const ModelConfig& config, MockOptions& out) {
    MockOptions options;
    for (const auto& [key, value] : config.backend_options) {
        if (key == "num_outputs") {
            std::uint32_t count = 0;
            const char* end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, count);
            if (result.ec != std::errc{} || result.ptr != end ||
                count == 0 || count > kMaxGeneratedOutputs) {
                return Status::InvalidArgument("MockBackend: num_outputs must be an integer in [1, 64]");
            }
            options.num_outputs = count;
        } else if (key == "delay_us") {
            std::uint64_t delay = 0;
            const char* end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, delay);
            if (result.ec != std::errc{} || result.ptr != end || delay > static_cast<std::uint64_t>(kMaxDelayUs)) {
                return Status::InvalidArgument("MockBackend: delay_us must be an integer in [0, infinity)");
            }
            options.delay_us = delay;
        } else if (key == "fail_run") {
            if (value == "true") {
                options.fail_run = true;
            } else if (value == "false") {
                options.fail_run = false;
            } else {
                return Status::InvalidArgument("MockBackend: fail_run must be true or false");
            }
        } else {
            return Status::InvalidArgument("MockBackend: unknown option: " + key);
        }
    }
    out = options;
    return Status::Ok();
}

Status ValidateDescs(const std::vector<TensorDesc>& descs, bool is_output) {
    if (descs.empty()) {
        return Status::InvalidArgument("MockBackend: empty tensor descriptors");
    }
    for (const auto& desc : descs) {
        if (desc.ByteSize() == 0) {
            return Status::InvalidArgument("MockBackend: invalid tensor: " + desc.name);
        }
        if (desc.fmt != TensorFormat::Undefined &&
            desc.fmt != TensorFormat::NHWC && desc.fmt != TensorFormat::NCHW) {
            return Status::Unsupported("MockBackend: unsupported format: " + desc.name);
        }
        if (is_output && desc.dtype != DataType::Float32) {
            return Status::Unsupported("MockBackend: output must be Float32: " + desc.name);
        }
    }
    return Status::Ok();
}

} // namespace

Status MockBackend::Load(const ModelConfig& config) {
    try {
        if (config.model_path.empty()) {
            return Status::InvalidArgument("MockBackend: empty model path");
        }
        MockOptions options;
        auto st = ParseOptions(config, options);
        if (!st.ok()) {
            return st;
        }
        std::string normalized_expected;
        // 若传入了预期 SHA-256, 优先校验十六进制格式
        if (!config.expected_sha256.empty()) {
            st = NormalizeSha256Hex(config.expected_sha256, normalized_expected);
            if (!st.ok()) {
                return st;
            }
        }
        if (!spec_.forced_load_status.ok()) {
            return spec_.forced_load_status;
        }
        // 计算真实文件或纯内存虚拟模型的 SHA-256 并执行完整性比对
        const bool need_sha256 = !normalized_expected.empty() || config.compute_model_sha256;
        std::string actual_sha256;
        if (spec_.check_model_file_exists) {
            if (need_sha256) {
                st = ComputeFileSha256Hex(config.model_path, actual_sha256);
                if (!st.ok()) {
                    return st;
                }
            } else {
                // 不计算哈希时, 仍必须保留存在性与普通文件校验
                std::error_code ec;
                const std::filesystem::path p(config.model_path);
                const bool exists = std::filesystem::exists(p, ec);
                if (ec) {
                    return Status::IoError("cannot stat file '" + config.model_path + "': " + ec.message());
                }
                if (!exists) {
                    return Status::NotFound("file does not exist: " + config.model_path);
                }
                const bool regular = std::filesystem::is_regular_file(p, ec);
                if (ec) {
                    return Status::IoError("cannot inspect file '" + config.model_path + "': " + ec.message());
                }
                if (!regular) {
                    return Status::InvalidArgument("path is not a regular file: " + config.model_path);
                }
            }
        } else if (need_sha256) {
            if (!spec_.simulated_model_sha256.empty()) {
                st = NormalizeSha256Hex(spec_.simulated_model_sha256, actual_sha256);
                if (!st.ok()) {
                    return st;
                }
            } else {
                actual_sha256 = ComputeSha256Hex(config.model_path.data(), config.model_path.size());
            }
        }
        if (!normalized_expected.empty() && actual_sha256 != normalized_expected) {
            return Status::RuntimeError(
                "MockBackend: model SHA-256 mismatch: expected " + normalized_expected +
                ", got " + actual_sha256
            );
        }
        auto new_inputs = spec_.input_descs;
        auto new_outputs = spec_.output_descs;
        if (options.num_outputs != 0) {
            new_outputs.clear();
            new_outputs.reserve(options.num_outputs);
            for (std::uint32_t i = 0; i < options.num_outputs; ++i) {
                new_outputs.push_back({ "output_" + std::to_string(i), { 1, 1001 }, DataType::Float32, TensorFormat::Undefined });
            }
        }
        st = ValidateDescs(new_inputs, false);
        if (!st.ok()) {
            return st;
        }
        st = ValidateDescs(new_outputs, true);
        if (!st.ok()) {
            return st;
        }
        // 所有配置校验成功后才替换旧模型和计数
        const auto delay = options.delay_us.value_or(spec_.run_delay_us);
        if (delay > static_cast<std::uint64_t>(kMaxDelayUs)) {
            return Status::InvalidArgument("MockBackend: invalid run_delay_us");
        }
        run_delay_us_ = delay;
        attempt_count_ = 0;
        input_descs_ = std::move(new_inputs);
        output_descs_ = std::move(new_outputs);
        model_sha256_ = std::move(actual_sha256);
        fail_run_ = options.fail_run;
        run_count_ = 0;
        loaded_ = true;
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    } catch (const std::length_error&) {
        return Status::RuntimeError("MockBackend::Load: invalid allocation size");
    }
}

void MockBackend::Reset() noexcept {
    input_descs_.clear();
    output_descs_.clear();
    model_sha256_.clear();
    fail_run_ = false;
    run_delay_us_ = 0;
    attempt_count_ = 0;
    run_count_ = 0;
    loaded_ = false;
}

BackendCapabilities MockBackend::Capabilities() const {
    BackendCapabilities caps;
    caps.backend_name = "mock";
    caps.preferred_memory_type = MemoryType::Host;
    caps.max_concurrency = 1;
    caps.max_batch_size = 1;
    caps.supports_multi_output = true;
    return caps;
}

Status MockBackend::Run(const std::vector<Tensor>& inputs, std::vector<Tensor>& outputs) {
    try {
        if (!loaded_) {
            return Status::RuntimeError("MockBackend: model is not loaded");
        }
        if (&inputs == &outputs) {
            return Status::InvalidArgument("MockBackend: inputs and outputs must not alias");
        }
        if (inputs.size() != input_descs_.size()) {
            return Status::InvalidArgument("MockBackend: input count mismatch");
        }
        std::uint32_t seed = 0;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& tensor = inputs[i];
            const auto st = tensor.Validate();
            if (!st.ok()) {
                return Status::InvalidArgument("MockBackend: invalid input at index " + std::to_string(i));
            }
            const auto& actual = tensor.Desc();
            const auto& expected = input_descs_[i];
            if (actual.dims != expected.dims || actual.dtype != expected.dtype ||
                actual.fmt != expected.fmt) {
                return Status::InvalidArgument("MockBackend: input descriptor mismatch at index " + std::to_string(i));
            }
            // Mock 只支持 Host 内存
            if (tensor.GetMemoryType() != MemoryType::Host) {
                return Status::Unsupported("MockBackend requires Host input");
            }
            const auto* bytes = static_cast<const unsigned char*>(tensor.RawData());
            seed = (seed * 31u + bytes[0]) % 1000u;
        }
        // run_count_ <= attempt_count_
        if (attempt_count_ == std::numeric_limits<std::size_t>::max()) {
            return Status::RuntimeError("MockBackend: attempt count overflow");
        }
        const auto attempt = ++attempt_count_;
        const RunExit exit{ spec_, attempt };
        // run 前回调
        if (spec_.on_run_enter) {
            spec_.on_run_enter(attempt);
        }
        // 模拟耗时
        if (run_delay_us_ != 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(run_delay_us_));
        }
        if (!spec_.forced_run_status.ok()) {
            auto st = spec_.forced_run_status;
            outputs.clear();
            return st;
        }
        if (fail_run_) {
            auto st = Status::RuntimeError("MockBackend: injected run failure");
            outputs.clear();
            return st;
        }
        // 模拟部分 run 失败
        if (spec_.fault_injector) {
            auto status = spec_.fault_injector(attempt);
            if (!status.ok()) {
                outputs.clear();
                return status;
            }
        }
        std::vector<Tensor> temporary;
        temporary.reserve(output_descs_.size());
        for (std::size_t i = 0; i < output_descs_.size(); ++i) {
            const auto& desc = output_descs_[i];
            Tensor output;
            auto st = Tensor::Allocate(desc, output);
            if (!st.ok())
                return st;
            auto* values = output.MutableData<float>();
            if (!values)
                return Status::RuntimeError("MockBackend: invalid output storage");
            const auto count = desc.NumElements();
            for (std::size_t j = 0; j < count; ++j) {
                const auto v = (seed + (i % 1000u) * 31u + (j % 1000u) * 17u) % 1000u;
                values[j] = static_cast<float>(v) / 1000.0f;
            }
            temporary.push_back(std::move(output));
        }
        outputs.swap(temporary);
        ++run_count_;
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    } catch (const std::length_error&) {
        return Status::RuntimeError("MockBackend::Run: invalid allocation size");
    }
}

} // namespace edgeflow
