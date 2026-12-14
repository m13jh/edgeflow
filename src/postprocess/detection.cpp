#include "edgeflow/postprocess/detection.h"
#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/status.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>
namespace edgeflow {
namespace {

constexpr std::size_t kDflBins = 16;

// 标准 COCO 数据集 80 类名称表, 下标即 class_id (0..79)
constexpr std::array<const char*, 80> kCocoClassNames = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
};

/**
 * 将坐标裁剪到合法图像范围内 [0, max_val]
 */
inline float ClampCoord(float v, float max_val) noexcept {
    // v < 0.0f -> 0.0f, v > max_val -> max_val, 否则返回 v 本身
    // return (v < 0.0f) ? 0.0f : (v > max_val ? max_val : v);
    return std::clamp(v, 0.0f, max_val);
}

// 按需反量化单个值
template <class T>
float Value(T v, const QuantParams& q) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    }
    return (static_cast<int>(v) - q.zp) * q.scale;
}

// 将浮点置信度阈值转换为对应的量化整数阈值, 从而直接在 INT8 整数域中进行候选框筛选, 避免对大量数据进行反量化
template <class T>
auto Threshold(float score, const QuantParams& q) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        return score;
    } else {
        int low = -128, high = 128;
        while (low < high) {
            const int mid = low + (high - low) / 2;
            if (Value(static_cast<T>(mid), q) < score) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        return low;
    }
}

/**
 * @brief DFL 解码: 将单个网格点上的 64 通道原始 logits 解码为 4 条边的距离 [left, top, right, bottom]
 * @param
 */
template <class T>
void DecodeDflBox(
    const T* box_data,
    const QuantParams& q,
    std::size_t hw,
    std::size_t grid_idx,
    float out_dist[4]
) noexcept {
    // 依次解码 4 条边, 0=left, 1=top, 2=right, 3=bottom
    for (std::size_t side = 0; side < 4; ++side) {
        const std::size_t base_c = side * kDflBins;
        // 1. 找 16 个 bin 中的最大值
        float max_logit = -std::numeric_limits<float>::infinity();
        for (std::size_t b = 0; b < kDflBins; ++b) {
            const float val = Value(box_data[(base_c + b) * hw + grid_idx], q);
            if (val > max_logit) {
                max_logit = val;
            }
        }
        // 2. 计算 Softmax 概率分布并求数学期望, 减去 max_logit 是为了防止数值溢出
        float exp_sum = 0.0f;
        float weighted_sum = 0.0f;
        for (std::size_t b = 0; b < kDflBins; ++b) {
            const float e = std::exp(Value(box_data[(base_c + b) * hw + grid_idx], q) - max_logit);
            exp_sum += e;
            weighted_sum += e * static_cast<float>(b);
        }
        out_dist[side] = (exp_sum > 0.0f ? (weighted_sum / exp_sum) : 0.0f);
    }
}

/**
 * @brief 解码 Rockchip rknn_model_zoo 导出的 6 分支或 9 分支 YOLOv8 输出
 * Float32 和 Int8 共用几何与 NMS
 */
template <class T>
Status DecodeRockchipDfl(
    const std::vector<Tensor>& outputs,
    const DetectionConfig& config,
    std::vector<Detection>& candidates
) {
    const std::size_t branches_per_scale = outputs.size() / 3; // 2 (6分支) 或 3 (9分支)
    const float max_w = static_cast<float>(config.input_width);
    const float max_h = static_cast<float>(config.input_height);
    // 遍历 3 个检测尺度
    for (std::size_t s = 0; s < 3; ++s) {
        const Tensor& box_t = outputs[s * branches_per_scale + 0]; // [1, 64, H, W]
        const Tensor& cls_t = outputs[s * branches_per_scale + 1]; // [1, 80, H, W]
        // 80 个类别概率的总和 [1, 1, H, W]
        const Tensor* sum_t = (branches_per_scale == 3)
                                  ? &outputs[s * branches_per_scale + 2] // [1, 1, H, W]
                                  : nullptr;
        // 校验输出数据
        const auto& box_dims = box_t.Desc().dims;
        const auto& cls_dims = cls_t.Desc().dims;
        if (box_dims.size() != 4 || cls_dims.size() != 4 || box_dims[0] != 1 || cls_dims[0] != 1) {
            return Status::InvalidArgument("Rockchip YOLOv8 box/cls outputs must be 4D NCHW tensors with batch=1");
        }
        const std::size_t box_c = static_cast<std::size_t>(box_dims[1]);  // C = 64 (4 sides * 16 DFL bins)
        const std::size_t cls_c = static_cast<std::size_t>(cls_dims[1]);  // C = 80
        const std::size_t grid_h = static_cast<std::size_t>(box_dims[2]); // H
        const std::size_t grid_w = static_cast<std::size_t>(box_dims[3]); // W
        if (box_c != 4 * kDflBins || cls_c == 0 || grid_h == 0 || grid_w == 0) {
            return Status::InvalidArgument("Invalid box/cls tensor shape for DFL decoding");
        }
        if (static_cast<std::size_t>(cls_dims[2]) != grid_h || static_cast<std::size_t>(cls_dims[3]) != grid_w) {
            return Status::InvalidArgument("Box and Cls spatial dimensions mismatch");
        }
        // 9 分支下, 校验 score_sum 分支形状必须为 [1, 1, grid_h, grid_w]
        if (sum_t != nullptr) {
            const auto& sum_dims = sum_t->Desc().dims;
            if (
                sum_dims.size() != 4 ||
                sum_dims[0] != 1 || sum_dims[1] != 1 ||
                static_cast<std::size_t>(sum_dims[2]) != grid_h ||
                static_cast<std::size_t>(sum_dims[3]) != grid_w
            ) {
                return Status::InvalidArgument("Score-sum tensor must have shape [1, 1, H, W] matching box/cls");
            }
        }
        // 按尺度校验全部分支, 不允许把不同量化参数混用
        for (const Tensor* tensor : { &box_t, &cls_t, sum_t }) {
            if (!tensor) {
                continue;
            }
            if (!tensor->Data<T>() || tensor->Desc().fmt != TensorFormat::NCHW) {
                return Status::InvalidArgument("DFL requires matching compact NCHW tensors");
            }
            if constexpr (std::is_same_v<T, std::int8_t>) {
                const auto& q = tensor->Desc().quant;
                if (
                    q.type != QuantType::Affine || q.zp < -128 || q.zp > 127 ||
                    !std::isfinite(q.scale) || q.scale <= 0
                ) {
                    return Status::InvalidArgument("Int8 DFL requires valid affine parameters");
                }
            }
        }
        const auto* box_data = box_t.Data<T>();
        const auto* cls_data = cls_t.Data<T>();
        const auto* sum_data = (sum_t != nullptr) ? sum_t->Data<T>() : nullptr;
        const auto& cls_q = cls_t.Desc().quant;
        // 把浮点置信度转换为整数比较, 减少反量化
        const auto cls_threshold = Threshold<T>(config.conf_threshold, cls_q);
        const auto sum_threshold = sum_t ? Threshold<T>(config.conf_threshold, sum_t->Desc().quant) : cls_threshold;
        const std::size_t hw = grid_h * grid_w;
        const float stride_x = max_w / static_cast<float>(grid_w);
        const float stride_y = max_h / static_cast<float>(grid_h);
        // 遍历特征图上的每一个网格点 (x, y)
        for (std::size_t y = 0; y < grid_h; ++y) {
            for (std::size_t x = 0; x < grid_w; ++x) {
                const std::size_t grid_idx = y * grid_w + x;
                // score_sum 是该点 80 类置信度之和
                if (sum_data != nullptr && sum_data[grid_idx] < sum_threshold) {
                    continue;
                }
                // 80 个类别中找出置信度最高的类别
                // 注意: rknn_model_zoo 导出的模型内部已做完 Sigmoid, 这里直接读概率值
                T best_score = std::numeric_limits<T>::lowest();
                std::size_t best_class = 0;
                for (std::size_t c = 0; c < cls_c; ++c) {
                    const T score = cls_data[c * hw + grid_idx];
                    if (score > best_score) {
                        best_score = score;
                        best_class = c;
                    }
                }
                // 过滤低置信度背景点
                if (best_score < cls_threshold) {
                    continue;
                }
                // 只有通过置信度阈值的点, 才做开销较大的 DFL Softmax 解码
                float dist[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                DecodeDflBox(box_data, box_t.Desc().quant, hw, grid_idx, dist);
                // 网格中心点
                const float cx = static_cast<float>(x) + 0.5f;
                const float cy = static_cast<float>(y) + 0.5f;
                // 将网格坐标系下的四边距离还原为原图像素坐标 [x1, y1, x2, y2], 并裁剪到画面内
                Detection det;
                det.class_id = best_class;
                det.score = Value(best_score, cls_q); // 只反量化胜出的类别
                det.x1 = ClampCoord((cx - dist[0]) * stride_x, max_w);
                det.y1 = ClampCoord((cy - dist[1]) * stride_y, max_h);
                det.x2 = ClampCoord((cx + dist[2]) * stride_x, max_w);
                det.y2 = ClampCoord((cy + dist[3]) * stride_y, max_h);
                // 丢弃面积为 0 的无效框
                if (det.x2 > det.x1 && det.y2 > det.y1) {
                    candidates.push_back(det);
                }
            }
        }
    }
    return Status::Ok();
}

/**
 * 解码 Ultralytics 原生单输出布局: [1, 4 + num_classes, num_anchors]
 * COCO 80 类在 640x640 下为 [1, 84, 8400]
 * 前 4 行分别是 cx, cy, w, h, 已经是像素坐标, 后 80 行是各类别置信度
 */
Status DecodeSingleOutput(
    const Tensor& output,
    const DetectionConfig& config,
    std::vector<Detection>& candidates
) {
    if (output.Data<float>() == nullptr) {
        return Status::InvalidArgument("Single-output YOLOv8 tensor must be valid Float32");
    }
    const auto& dims = output.Desc().dims;
    if (dims.size() != 3 || dims[0] != 1) {
        return Status::InvalidArgument("Single-output YOLOv8 tensor must have shape [1, C, N]");
    }
    const std::size_t channels = static_cast<std::size_t>(dims[1]);
    const std::size_t num_anchors = static_cast<std::size_t>(dims[2]);
    if (channels <= 4 || num_anchors == 0) {
        return Status::InvalidArgument("Invalid channels or anchors in single-output tensor");
    }
    const std::size_t num_classes = channels - 4;
    const float max_w = static_cast<float>(config.input_width);
    const float max_h = static_cast<float>(config.input_height);
    const float* data = output.Data<float>();
    // 遍历所有预测锚点
    for (std::size_t i = 0; i < num_anchors; ++i) {
        // 找出最高置信度
        float best_score = 0.0f;
        std::size_t best_class = 0;
        for (std::size_t c = 0; c < num_classes; ++c) {
            const float score = data[(4 + c) * num_anchors + i];
            if (score > best_score) {
                best_score = score;
                best_class = c;
            }
        }
        if (best_score < config.conf_threshold) {
            continue;
        }
        // 读取中心点坐标和宽高 (cx, cy, w, h)
        const float cx = data[0 * num_anchors + i];
        const float cy = data[1 * num_anchors + i];
        const float w = data[2 * num_anchors + i];
        const float h = data[3 * num_anchors + i];
        // 转换为左上角, 右下角坐标 (x1, y1, x2, y2) 并裁剪到画面内
        Detection det;
        det.class_id = best_class;
        det.score = best_score;
        det.x1 = ClampCoord(cx - w * 0.5f, max_w);
        det.y1 = ClampCoord(cy - h * 0.5f, max_h);
        det.x2 = ClampCoord(cx + w * 0.5f, max_w);
        det.y2 = ClampCoord(cy + h * 0.5f, max_h);
        if (det.x2 > det.x1 && det.y2 > det.y1) {
            candidates.push_back(det);
        }
    }
    return Status::Ok();
}

} // namespace

/**
 * 计算两个检测框的交并比 IoU = 交集面积 / 并集面积, 范围 [0.0, 1.0]
 */
float ComputeIoU(const Detection& a, const Detection& b) noexcept {
    // 交集矩形的左上角取较大值, 右下角取较小值
    const float inter_x1 = std::max(a.x1, b.x1);
    const float inter_y1 = std::max(a.y1, b.y1);
    const float inter_x2 = std::min(a.x2, b.x2);
    const float inter_y2 = std::min(a.y2, b.y2);
    // 关键: 不相交时 inter_x2 < inter_x1, 必须截断为 0, 否则负负得正会算出假交集
    const float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    const float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    const float inter_area = inter_w * inter_h;
    if (inter_area <= 0.0f) {
        return 0.0f;
    }
    // 分别计算两个框的面积, 并集面积 = A + B - 交集
    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float union_area = area_a + area_b - inter_area;
    return (union_area > 0.0f) ? (inter_area / union_area) : 0.0f;
}

/**
 * 贪心非极大值抑制 NMS, 去除同一物体上的重叠冗余框
 */
Status NonMaxSuppression(
    const std::vector<Detection>& candidates,
    float iou_threshold,
    std::size_t max_detections,
    bool class_agnostic,
    std::vector<Detection>& out
) {
    out.clear();
    // 校验阈值是否为有限数, 防 NaN/Inf, 且在 [0, 1] 范围内
    if (!std::isfinite(iou_threshold) || iou_threshold < 0.0f || iou_threshold > 1.0f) {
        return Status::InvalidArgument("nms iou_threshold must be finite and in [0.0, 1.0]");
    }
    if (max_detections == 0) {
        return Status::InvalidArgument("max_detections must be >= 1");
    }
    // 画面里没有检测到任何目标是正常情况, 直接返回 Ok
    if (candidates.empty()) {
        return Status::Ok();
    }
    // 确保所有候选框坐标与分数均有效, 非 NaN/Inf 且右下角 >= 左上角
    for (const auto& c : candidates) {
        if (
            !std::isfinite(c.score) ||
            !std::isfinite(c.x1) || !std::isfinite(c.y1) ||
            !std::isfinite(c.x2) || !std::isfinite(c.y2) ||
            c.x2 < c.x1 || c.y2 < c.y1
        ) {
            return Status::InvalidArgument("invalid detection candidate (non-finite or inverted box)");
        }
    }
    std::vector<std::size_t> order(candidates.size());
    // order = [0, 1, 2, 3, ...]
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
        const Detection& a = candidates[lhs];
        const Detection& b = candidates[rhs];
        // 按置信度从高到低排, 分数完全相同时按 class_id 升序排, 保证结果确定性
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.class_id < b.class_id;
    });
    // 标记哪些候选框已经被高分框抑制掉
    std::vector<bool> suppressed(candidates.size(), false);
    out.reserve(std::min(candidates.size(), max_detections));
    // 贪心擂台赛主循环
    for (std::size_t i = 0; i < order.size(); ++i) {
        const std::size_t idx = order[i];
        if (suppressed[idx]) {
            continue;
        }
        const Detection& kept = candidates[idx];
        out.push_back(kept);
        if (out.size() == max_detections) {
            break;
        }
        // 用擂主去和后面所有分数更低的框比较重叠度
        for (std::size_t j = i + 1; j < order.size(); ++j) {
            const std::size_t other_idx = order[j];
            if (suppressed[other_idx]) {
                continue;
            }
            const Detection& other = candidates[other_idx];
            // 标准模式, class_agnostic == false 下, 不同类别的框互不抑制
            // 例如人和自行车高度重叠, 两者都应保留
            if (!class_agnostic && other.class_id != kept.class_id) {
                continue;
            }
            // 重叠度超过阈值, 判定为同一物体的冗余框
            if (ComputeIoU(kept, other) > iou_threshold) {
                suppressed[other_idx] = true;
            }
        }
    }
    return Status::Ok();
}

/**
 * YOLOv8 统一后处理入口, 参数校验 -> 按输出数量自动路由解码 -> 执行 NMS
 */
Status DecodeYoloV8(
    const std::vector<Tensor>& outputs,
    const DetectionConfig& config,
    std::vector<Detection>& out
) {
    out.clear();
    if (config.input_width == 0 || config.input_height == 0) {
        return Status::InvalidArgument("input_width and input_height must be > 0");
    }
    if (!std::isfinite(config.conf_threshold) ||
        config.conf_threshold <= 0.0f || config.conf_threshold > 1.0f) {
        return Status::InvalidArgument("conf_threshold must be finite and in (0.0, 1.0]");
    }
    if (outputs.empty()) {
        return Status::InvalidArgument("outputs cannot be empty");
    }
    std::vector<Detection> candidates;
    Status decode_status = Status::Ok();
    // 根据输出张量个数自动识别模型布局
    if (outputs.size() == 6 || outputs.size() == 9) {
        decode_status = outputs.front().Desc().dtype == DataType::Int8
                            ? DecodeRockchipDfl<std::int8_t>(outputs, config, candidates)
                            : DecodeRockchipDfl<float>(outputs, config, candidates);
    } else if (outputs.size() == 1) {
        decode_status = DecodeSingleOutput(outputs[0], config, candidates);
    } else {
        return Status::InvalidArgument("Unsupported YOLOv8 output count (expected 1, 6, or 9 tensors)");
    }
    if (!decode_status.ok()) {
        return decode_status;
    }
    // 对解码出的所有候选框执行 NMS 去重
    return NonMaxSuppression(
        candidates,
        config.nms_iou_threshold,
        config.max_detections,
        config.class_agnostic_nms,
        out
    );
}

/**
 * 根据 COCO 类别 ID 查询英文名称
 */
const char* CocoClassName(std::size_t class_id) noexcept {
    if (class_id >= kCocoClassNames.size()) {
        return "unknown";
    }
    return kCocoClassNames[class_id];
}

} // namespace edgeflow