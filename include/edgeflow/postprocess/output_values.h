#pragma once

// 小型分类张量或摘要按需转 float, YOLO 走独立的整数解码路径
#include "edgeflow/backend/tensor.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace edgeflow {

// 16 位浮点数转变为 32 位浮点数
inline float HalfToFloat(Float16Bits value) noexcept {
    const auto bits = value.bits;
    const int exp = (bits >> 10) & 31; // 取中间 5 位指数
    const int fraction = bits & 1023;  // 取 10 位尾数
    if (exp == 31) {
        if (fraction) {
            // fraction != 0 IEEE 754 规定为 NaN
            return std::numeric_limits<float>::quiet_NaN();
        }
        return (bits & 0x8000 ? -1.f : 1.f) * std::numeric_limits<float>::infinity();
    }
    // std::ldexp(x, p) 等价于 x * 2^p
    const float magnitude = std::ldexp(float(exp ? 1024 + fraction : fraction), exp ? exp - 25 : -24);
    return bits & 0x8000 ? -magnitude : magnitude;
}

// 读取 limit 个元素, 转为 32 float, 默认读取全部
inline Status ReadScores(const Tensor& tensor, std::vector<float>& out, std::size_t limit = SIZE_MAX) {
    if (!tensor.Validate().ok() || tensor.GetMemoryType() != MemoryType::Host) {
        return Status::InvalidArgument("Expected a Host output");
    }
    const auto n = std::min(limit, tensor.Desc().NumElements());
    out.resize(n);
    if (auto* f = tensor.Data<float>()) {
        // 为 32 float 直接复制
        std::copy_n(f, n, out.begin());
    } else if (auto* h = tensor.Data<Float16Bits>()) {
        // 为 16 float 转为 32 float
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = HalfToFloat(h[i]);
        }
    } else {
        // INT8, UINT8 按需反量化
        const QuantParams& q = tensor.Desc().quant; // 量化参数
        auto* s = tensor.Data<std::int8_t>();
        auto* u = tensor.Data<std::uint8_t>();
        if (!s && !u) {
            return Status::Unsupported("Unsupported classification output");
        }
        for (std::size_t i = 0; i < n; ++i) {
            float v = (s ? s[i] : u[i]);
            if (q.type == QuantType::Affine) {
                v = (v - q.zp) * q.scale;
            }
            if (q.type == QuantType::Dfp) {
                v = std::ldexp(v, -q.fl);
            }
            out[i] = v;
        }
    }
    return Status::Ok();
}

} // namespace edgeflow
