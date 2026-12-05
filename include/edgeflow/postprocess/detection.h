#pragma once

#include "edgeflow/backend/tensor.h"
#include "edgeflow/core/status.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace edgeflow {

// 单个目标检测框, 像素坐标系, 原点在图像左上角
struct Detection {
    std::size_t class_id = 0; // 类别编号, COCO 数据集为 0..79
    float score = 0.0f;       // 类别置信度 [0.0, 1.0]
    float x1 = 0.0f;          // 左边界 X
    float y1 = 0.0f;          // 上边界 Y
    float x2 = 0.0f;          // 右边界 X (x2 >= x1)
    float y2 = 0.0f;          // 下边界 Y (y2 >= y1)
};

// YOLOv8 解码与 NMS 配置参数
struct DetectionConfig {
    std::uint32_t input_width = 640;  // 模型输入画面宽度
    std::uint32_t input_height = 640; // 模型输入画面高度
    float conf_threshold = 0.25f;     // 置信度阈值, 范围 (0.0, 1.0]
    float nms_iou_threshold = 0.45f;  // NMS IoU 抑制阈值, 范围 [0.0, 1.0]
    std::size_t max_detections = 100; // 最多保留框数量 (>= 1)
    bool class_agnostic_nms = false;  // false: 同类别才互相抑制, 标准默认
};

// 计算两个检测框的交并比 IoU, 范围 [0.0, 1.0]
float ComputeIoU(const Detection& a, const Detection& b) noexcept;

// 执行非极大值抑制 NMS
Status NonMaxSuppression(
    const std::vector<Detection>& candidates,
    float iou_threshold,
    std::size_t max_detections,
    bool class_agnostic,
    std::vector<Detection>& out
);

// 解码 YOLOv8 输出张量, 自动识别 Rockchip 6/9 分支 DFL 布局与原生单输出布局并执行 NMS
Status DecodeYoloV8(
    const std::vector<Tensor>& outputs,
    const DetectionConfig& config,
    std::vector<Detection>& out
);

// 查询标准 COCO 80 类英文名称, 如 0->"person", 5->"bus", 16->"dog", 越界返回 "unknown"
const char* CocoClassName(std::size_t class_id) noexcept;

} // namespace edgeflow