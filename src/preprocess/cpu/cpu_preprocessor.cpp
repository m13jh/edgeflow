#include "edgeflow/preprocess/cpu_preprocessor.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/preprocess/preprocessor.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace edgeflow {
namespace {

// 11 位定点权重 (2048): 2D 双线性最大值 2048 * 2048 * 255 = 1,069,547,520 < INT32_MAX, 全程无溢出
constexpr std::int32_t kWeightShift = 11;
constexpr std::int32_t kWeightScale = 1 << kWeightShift;
constexpr std::int32_t kRoundBias = 1 << (2 * kWeightShift - 1);
constexpr std::int32_t kFinalShift = 2 * kWeightShift;

/**
 * w -> 权重占比, idx -> 哪一个字节
 */
struct BilinearTap {
    std::size_t idx0 = 0; // 已预乘每像素字节数的行内字节偏移
    std::size_t idx1 = 0;
    std::int32_t w0 = 0;
    std::int32_t w1 = 0;
};

/**
 * 判断输出 Tensor 是否可以复用
 */
bool CanReuseOutput(const Tensor& dst, const TensorDesc& expected) noexcept {
    if (!dst.Validate().ok() || dst.GetMemoryType() != MemoryType::Host) {
        return false;
    }
    const TensorDesc& actual = dst.Desc();
    return actual.name == expected.name &&
           actual.dims == expected.dims &&
           actual.dtype == expected.dtype &&
           actual.fmt == expected.fmt &&
           dst.SizeBytes() == expected.ByteSize();
}

/**
 * 像素中心对齐坐标映射: src = (dst + 0.5) * (src_len / dst_len) - 0.5
 * src_coord = (3 + 0.5) * 0.5 - 0.5 = 1.25,
 * w1 = 0.25 * 2048 = 512, 占 25%, i1 = 2
 * w0 = 2048 - 512 = 1536, 占 75%, i0 = 1
 */
void ComputeAxisTap(
    std::uint32_t dst_idx,
    std::uint32_t dst_len,
    std::uint32_t src_len,
    std::uint32_t& i0,
    std::uint32_t& i1,
    std::int32_t& w0,
    std::int32_t& w1
) noexcept {
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const double src_coord = (static_cast<double>(dst_idx) + 0.5) * scale - 0.5;
    const double clamped = std::clamp(src_coord, 0.0, static_cast<double>(src_len - 1));
    const double floored = std::floor(clamped);
    i0 = static_cast<std::uint32_t>(floored);
    i1 = (i0 + 1 < src_len) ? (i0 + 1) : i0;
    const double frac = clamped - floored;
    w1 = std::clamp(
        static_cast<std::int32_t>(std::lround(frac * static_cast<double>(kWeightScale))),
        std::int32_t{ 0 },
        kWeightScale
    );
    w0 = kWeightScale - w1;
}

/**
 * 预先算好整张图 X 轴水平方向的双线性插值查找表
 */
std::vector<BilinearTap> BuildXTaps(
    std::uint32_t resized_width,
    std::uint32_t src_width,
    std::size_t src_bpp
) {
    std::vector<BilinearTap> taps(resized_width);
    for (std::uint32_t dx = 0; dx < resized_width; ++dx) {
        std::uint32_t x0 = 0;
        std::uint32_t x1 = 0;
        std::int32_t w0 = 0;
        std::int32_t w1 = 0;
        ComputeAxisTap(dx, resized_width, src_width, x0, x1, w0, w1);
        // src_bpp 每个像素占几个字节
        // ComputeAxisTap 算出来的 x0, x1 是第几个像素, 但内存访问需要的是第几个字节
        taps[dx].idx0 = static_cast<std::size_t>(x0) * src_bpp;
        taps[dx].idx1 = static_cast<std::size_t>(x1) * src_bpp;
        taps[dx].w0 = w0;
        taps[dx].w1 = w1;
    }
    return taps;
}

/**
 * 往一段连续的 NHWC 图像内存里, 批量填充 pixel_count 个相同颜色的像素
 */
void FillNhwcSpan(
    std::uint8_t* dst,
    std::size_t pixel_count,
    const std::array<std::uint8_t, 3>& pad_value
) noexcept {
    if (pixel_count == 0) {
        return;
    }
    // 可以用下面循环替代, 这里是性能优化
    if (pad_value[0] == pad_value[1] && pad_value[1] == pad_value[2]) {
        std::memset(dst, pad_value[0], pixel_count * 3);
        return;
    }
    for (std::size_t i = 0; i < pixel_count; ++i) {
        dst[i * 3 + 0] = pad_value[0];
        dst[i * 3 + 1] = pad_value[1];
        dst[i * 3 + 2] = pad_value[2];
    }
}

/**
 * 对图像进行填充, 来匹配模型输入
 */
void FillLetterboxBorders(
    std::uint8_t* dst_data,
    const LetterboxInfo& info,
    TensorFormat layout,
    const std::array<std::uint8_t, 3>& pad_value
) noexcept {
    if (info.pad_left == 0 && info.pad_top == 0 &&
        info.resized_width == info.dst_width && info.resized_height == info.dst_height) {
        return;
    }
    const std::uint32_t dst_w = info.dst_width;
    const std::uint32_t dst_h = info.dst_height;
    const std::uint32_t pad_left = info.pad_left;
    const std::uint32_t pad_top = info.pad_top;
    const std::uint32_t active_bottom = pad_top + info.resized_height;
    const std::uint32_t active_right = pad_left + info.resized_width;
    const std::uint32_t pad_right = dst_w - active_right;
    const std::uint32_t pad_bottom = dst_h - active_bottom;
    // NHWC
    if (layout == TensorFormat::NHWC) {
        // 一行的字节数
        const std::size_t dst_row_bytes = static_cast<std::size_t>(dst_w) * 3;
        if (pad_top > 0) {
            FillNhwcSpan(dst_data, static_cast<std::size_t>(pad_top) * dst_w, pad_value);
        }
        if (pad_bottom > 0) {
            FillNhwcSpan(
                dst_data + static_cast<std::size_t>(active_bottom) * dst_row_bytes,
                static_cast<std::size_t>(pad_bottom) * dst_w,
                pad_value
            );
        }
        if (pad_left > 0 || pad_right > 0) {
            for (std::uint32_t y = pad_top; y < active_bottom; ++y) {
                std::uint8_t* row = dst_data + static_cast<std::size_t>(y) * dst_row_bytes;
                FillNhwcSpan(row, pad_left, pad_value);
                FillNhwcSpan(row + static_cast<std::size_t>(active_right) * 3, pad_right, pad_value);
            }
        }
        return;
    }
    // NCHW: 3 个通道平面各自连续存放
    const std::size_t plane_size = static_cast<std::size_t>(dst_w) * dst_h;
    for (std::size_t c = 0; c < 3; ++c) {
        std::uint8_t* plane = dst_data + c * plane_size;
        const std::uint8_t val = pad_value[c];
        if (pad_top > 0) {
            std::memset(plane, val, static_cast<std::size_t>(pad_top) * dst_w);
        }
        if (pad_bottom > 0) {
            std::memset(plane + static_cast<std::size_t>(active_bottom) * dst_w, val, static_cast<std::size_t>(pad_bottom) * dst_w);
        }
        if (pad_left > 0 || pad_right > 0) {
            for (std::uint32_t y = pad_top; y < active_bottom; ++y) {
                std::uint8_t* row = plane + static_cast<std::size_t>(y) * dst_w;
                if (pad_left > 0) {
                    std::memset(row, val, pad_left);
                }
                if (pad_right > 0) {
                    std::memset(row + active_right, val, pad_right);
                }
            }
        }
    }
}

/**
 * 将一对源行 (row0, row1) 按给定 Y 权重与 X 查表做双线性混合, 写入目标行 dst_y 的有效区间
 * 双线性插值法公式 -> src_coord = (dst_idx + 0.5) * r - 0.5, r 缩放倍数, dst_idx 第几行
 */
void BlendRowPairToDst(
    const std::uint8_t* row0,
    const std::uint8_t* row1,
    std::int32_t wy0,
    std::int32_t wy1,
    const std::vector<BilinearTap>& x_taps,
    const std::array<std::size_t, 3>& ch_map,
    std::uint32_t dst_y,
    const LetterboxInfo& info,
    TensorFormat layout,
    std::uint8_t* dst_data
) noexcept {
    const std::uint32_t resized_w = info.resized_width;
    const std::size_t c0 = ch_map[0];
    const std::size_t c1 = ch_map[1];
    const std::size_t c2 = ch_map[2];
    // R, G, B, R, G, B, ...
    if (layout == TensorFormat::NHWC) {
        std::uint8_t* out = dst_data + (static_cast<std::size_t>(dst_y) * info.dst_width + info.pad_left) * 3;
        for (std::uint32_t dx = 0; dx < resized_w; ++dx) {
            const BilinearTap& t = x_taps[dx];
            // 取出左右两个像素的第 c0 通道, 按水平权重
            const std::int32_t top0 = t.w0 * row0[t.idx0 + c0] + t.w1 * row0[t.idx1 + c0];
            const std::int32_t bot0 = t.w0 * row1[t.idx0 + c0] + t.w1 * row1[t.idx1 + c0];
            out[dx * 3 + 0] = static_cast<std::uint8_t>((wy0 * top0 + wy1 * bot0 + kRoundBias) >> kFinalShift);
            const std::int32_t top1 = t.w0 * row0[t.idx0 + c1] + t.w1 * row0[t.idx1 + c1];
            const std::int32_t bot1 = t.w0 * row1[t.idx0 + c1] + t.w1 * row1[t.idx1 + c1];
            out[dx * 3 + 1] = static_cast<std::uint8_t>((wy0 * top1 + wy1 * bot1 + kRoundBias) >> kFinalShift);
            const std::int32_t top2 = t.w0 * row0[t.idx0 + c2] + t.w1 * row0[t.idx1 + c2];
            const std::int32_t bot2 = t.w0 * row1[t.idx0 + c2] + t.w1 * row1[t.idx1 + c2];
            out[dx * 3 + 2] = static_cast<std::uint8_t>((wy0 * top2 + wy1 * bot2 + kRoundBias) >> kFinalShift);
        }
        return;
    }
    // RRRR..., GGGG..., BBBB...
    const std::size_t plane_size = static_cast<std::size_t>(info.dst_width) * info.dst_height;
    const std::size_t row_off = static_cast<std::size_t>(dst_y) * info.dst_width + info.pad_left;
    std::uint8_t* out0 = dst_data + row_off;
    std::uint8_t* out1 = dst_data + plane_size + row_off;
    std::uint8_t* out2 = dst_data + 2 * plane_size + row_off;
    for (std::uint32_t dx = 0; dx < resized_w; ++dx) {
        const BilinearTap& t = x_taps[dx];
        const std::int32_t top0 = t.w0 * row0[t.idx0 + c0] + t.w1 * row0[t.idx1 + c0];
        const std::int32_t bot0 = t.w0 * row1[t.idx0 + c0] + t.w1 * row1[t.idx1 + c0];
        out0[dx] = static_cast<std::uint8_t>((wy0 * top0 + wy1 * bot0 + kRoundBias) >> kFinalShift);
        const std::int32_t top1 = t.w0 * row0[t.idx0 + c1] + t.w1 * row0[t.idx1 + c1];
        const std::int32_t bot1 = t.w0 * row1[t.idx0 + c1] + t.w1 * row1[t.idx1 + c1];
        out1[dx] = static_cast<std::uint8_t>((wy0 * top1 + wy1 * bot1 + kRoundBias) >> kFinalShift);
        const std::int32_t top2 = t.w0 * row0[t.idx0 + c2] + t.w1 * row0[t.idx1 + c2];
        const std::int32_t bot2 = t.w0 * row1[t.idx0 + c2] + t.w1 * row1[t.idx1 + c2];
        out2[dx] = static_cast<std::uint8_t>((wy0 * top2 + wy1 * bot2 + kRoundBias) >> kFinalShift);
    }
}

/**
 * 将单行 NV12 (Y + 交错 UV) 按 BT.601 Limited Range (对齐 Rockchip RGA IM2D 默认色域) 转为紧凑 RGB888 或 BGR888
 */
void ConvertNv12RowToPacked3(
    const std::uint8_t* y_row,
    const std::uint8_t* uv_row,
    std::uint32_t width,
    PixelFormat dst_format,
    std::uint8_t* out_row
) noexcept {
    const bool to_bgr = (dst_format == PixelFormat::BGR888);
    for (std::uint32_t x = 0; x < width; ++x) {
        const std::uint32_t uv_idx = x & ~std::uint32_t{ 1 };
        const std::int32_t c = static_cast<std::int32_t>(y_row[x]) - 16;
        const std::int32_t d = static_cast<std::int32_t>(uv_row[uv_idx]) - 128;
        const std::int32_t e = static_cast<std::int32_t>(uv_row[uv_idx + 1]) - 128;
        const std::uint8_t r = static_cast<std::uint8_t>(std::clamp((298 * c + 409 * e + 128) >> 8, 0, 255));
        const std::uint8_t g = static_cast<std::uint8_t>(std::clamp((298 * c - 100 * d - 208 * e + 128) >> 8, 0, 255));
        const std::uint8_t b = static_cast<std::uint8_t>(std::clamp((298 * c + 516 * d + 128) >> 8, 0, 255));
        if (to_bgr) {
            out_row[x * 3 + 0] = b;
            out_row[x * 3 + 1] = g;
            out_row[x * 3 + 2] = r;
        } else {
            out_row[x * 3 + 0] = r;
            out_row[x * 3 + 1] = g;
            out_row[x * 3 + 2] = b;
        }
    }
}

void ResizePackedFrame(
    const Frame& src,
    const PreprocessConfig& config,
    const LetterboxInfo& info,
    const std::vector<BilinearTap>& x_taps,
    std::uint8_t* dst_data
) noexcept {
    const bool src_is_bgr = (src.Format() == PixelFormat::BGR888);
    const bool dst_is_bgr = (config.dst_format == PixelFormat::BGR888);
    const std::array<std::size_t, 3> ch_map = (src_is_bgr == dst_is_bgr)
                                                  ? std::array<std::size_t, 3>{ 0, 1, 2 }
                                                  : std::array<std::size_t, 3>{ 2, 1, 0 };
    const std::uint8_t* src_data = src.Data();
    const std::size_t src_stride = src.StrideBytes();
    const std::uint32_t src_h = src.Height();
    const std::uint32_t resized_h = info.resized_height;
    for (std::uint32_t dy = 0; dy < resized_h; ++dy) {
        std::uint32_t y0 = 0;
        std::uint32_t y1 = 0;
        std::int32_t wy0 = 0;
        std::int32_t wy1 = 0;
        ComputeAxisTap(dy, resized_h, src_h, y0, y1, wy0, wy1);
        const std::uint8_t* row0 = src_data + static_cast<std::size_t>(y0) * src_stride;
        const std::uint8_t* row1 = src_data + static_cast<std::size_t>(y1) * src_stride;
        BlendRowPairToDst(
            row0,
            row1,
            wy0,
            wy1,
            x_taps,
            ch_map,
            info.pad_top + dy,
            info,
            config.dst_layout,
            dst_data
        );
    }
}

void ResizeNv12Frame(
    const Frame& src,
    const PreprocessConfig& config,
    const LetterboxInfo& info,
    const std::vector<BilinearTap>& x_taps,
    std::vector<std::uint8_t>& row0_buf,
    std::vector<std::uint8_t>& row1_buf,
    std::uint8_t* dst_data
) noexcept {
    constexpr std::uint32_t kInvalidRow = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t cached_y0 = kInvalidRow;
    std::uint32_t cached_y1 = kInvalidRow;
    const std::uint8_t* y_plane = src.Data();
    const std::uint8_t* uv_plane = src.UvData();
    const std::size_t src_stride = src.StrideBytes();
    const std::uint32_t src_w = src.Width();
    const std::uint32_t src_h = src.Height();
    const std::uint32_t resized_h = info.resized_height;
    const std::array<std::size_t, 3> identity_map{ 0, 1, 2 };
    auto decode_row = [&](std::uint32_t sy, std::vector<std::uint8_t>& buf) noexcept {
        const std::uint8_t* y_row = y_plane + static_cast<std::size_t>(sy) * src_stride;
        const std::uint8_t* uv_row = uv_plane + static_cast<std::size_t>(sy / 2) * src_stride;
        ConvertNv12RowToPacked3(y_row, uv_row, src_w, config.dst_format, buf.data());
    };
    for (std::uint32_t dy = 0; dy < resized_h; ++dy) {
        std::uint32_t y0 = 0;
        std::uint32_t y1 = 0;
        std::int32_t wy0 = 0;
        std::int32_t wy1 = 0;
        ComputeAxisTap(dy, resized_h, src_h, y0, y1, wy0, wy1);
        // 若上一轮的 y1 正好等于本轮的 y0, 直接交换行缓存避免重复 YUV->RGB 转换
        if (y0 == cached_y1 && y0 != cached_y0) {
            row0_buf.swap(row1_buf);
            std::swap(cached_y0, cached_y1);
        }
        if (y0 != cached_y0) {
            decode_row(y0, row0_buf);
            cached_y0 = y0;
        }
        const std::uint8_t* row1_ptr = row0_buf.data();
        if (y1 != y0) {
            if (y1 != cached_y1) {
                decode_row(y1, row1_buf);
                cached_y1 = y1;
            }
            row1_ptr = row1_buf.data();
        }
        BlendRowPairToDst(
            row0_buf.data(),
            row1_ptr,
            wy0,
            wy1,
            x_taps,
            identity_map,
            info.pad_top + dy,
            info,
            config.dst_layout,
            dst_data
        );
    }
}

} // namespace

Status CpuPreprocessor::Run(
    const Frame& src,
    const PreprocessConfig& config,
    Tensor& dst,
    LetterboxInfo* out_info
) {
    // 1. 校验输入帧, 配置与几何映射
    Status status = src.Validate();
    if (!status.ok()) {
        return status;
    }
    if (src.GetMemoryType() != MemoryType::Host || src.Data() == nullptr) {
        return Status::Unsupported("CpuPreprocessor requires valid Host frame memory");
    }
    if (src.Format() == PixelFormat::NV12 && src.UvData() == nullptr) {
        return Status::InvalidArgument("CpuPreprocessor: NV12 frame has null UV plane");
    }
    TensorDesc expected_desc;
    status = config.BuildOutputTensorDesc(expected_desc);
    if (!status.ok()) {
        return status;
    }
    LetterboxInfo info;
    status = ComputeLetterboxInfo(src.Width(), src.Height(), config, info);
    if (!status.ok()) {
        return status;
    }
    const bool fast_copy =
        info.pad_left == 0 &&
        info.pad_top == 0 &&
        info.resized_width == src.Width() &&
        info.resized_height == src.Height() &&
        src.Format() == config.dst_format &&
        config.dst_layout == TensorFormat::NHWC;
    try {
        // 2. 先完成所有可能抛 bad_alloc 的临时缓冲与目标缓冲分配, 保证复用路径强异常安全
        std::vector<BilinearTap> x_taps;
        std::vector<std::uint8_t> nv12_row0;
        std::vector<std::uint8_t> nv12_row1;
        if (!fast_copy) {
            const std::size_t tap_bpp = (src.Format() == PixelFormat::RGBA8888) ? 4 : 3;
            x_taps = BuildXTaps(info.resized_width, src.Width(), tap_bpp);
            if (src.Format() == PixelFormat::NV12) {
                const std::size_t row_bytes = static_cast<std::size_t>(src.Width()) * 3;
                nv12_row0.resize(row_bytes);
                nv12_row1.resize(row_bytes);
            }
        }
        // 3. 结构不一致才分配内存, 否则复用
        const bool reuse_dst = CanReuseOutput(dst, expected_desc);
        Tensor allocated;
        if (!reuse_dst) {
            status = Tensor::AllocateUninitialized(std::move(expected_desc), allocated);
            if (!status.ok()) {
                return status;
            }
        }
        Tensor& target = reuse_dst ? dst : allocated;
        std::uint8_t* dst_data = target.MutableData<std::uint8_t>();
        if (dst_data == nullptr) {
            return Status::RuntimeError("CpuPreprocessor: output tensor storage is unavailable");
        }
        // 4. 执行无损快路径或通用色彩转换 + 双线性缩放
        if (fast_copy) {
            const std::size_t dst_row_bytes = static_cast<std::size_t>(config.dst_width) * 3;
            const std::size_t src_stride = src.StrideBytes();
            const std::uint8_t* src_data = src.Data();
            // 如果图像有空白填充, src_stride > dst_row_bytes
            if (src_stride == dst_row_bytes) {
                std::memcpy(dst_data, src_data, dst_row_bytes * config.dst_height);
            } else {
                for (std::uint32_t y = 0; y < config.dst_height; ++y) {
                    std::memcpy(
                        dst_data + static_cast<std::size_t>(y) * dst_row_bytes,
                        src_data + static_cast<std::size_t>(y) * src_stride,
                        dst_row_bytes
                    );
                }
            }
        } else {
            FillLetterboxBorders(dst_data, info, config.dst_layout, config.pad_value);
            if (src.Format() == PixelFormat::NV12) {
                ResizeNv12Frame(src, config, info, x_taps, nv12_row0, nv12_row1, dst_data);
            } else {
                ResizePackedFrame(src, config, info, x_taps, dst_data);
            }
        }
        // 4. 全部成功后提交输出张量与几何信息
        if (!reuse_dst) {
            dst = std::move(allocated);
        }
        if (out_info != nullptr) {
            *out_info = info;
        }
        return Status::Ok();
    } catch (const std::bad_alloc&) {
        return Status::RuntimeError("out of memory");
    }
}

} // namespace edgeflow