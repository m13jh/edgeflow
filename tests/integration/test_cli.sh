#!/bin/bash

set -eu
# 1. 检查是否传入 edgeflow 可执行文件路径
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <edgeflow_binary>" >&2
    exit 1
fi

EDGEFLOW="$1"

if [ ! -x "$EDGEFLOW" ]; then
    echo "[FAIL] edgeflow binary is not executable: $EDGEFLOW" >&2
    exit 1
fi

failures=0

# 创建临时目录, 确保用于测试的模型文件不存在
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

# 2. 通用退出码检查函数
check_exit() {
    expected="$1"
    shift

    # 执行 edgeflow 并获取实际退出码
    if output=$("$EDGEFLOW" "$@" 2>&1); then
        actual=0
    else
        actual=$?
    fi

    # 比较实际退出码和预期退出码
    if [ "$actual" -eq "$expected" ]; then
        echo "[PASS] edgeflow $* -> exit $actual"
    else
        echo "[FAIL] edgeflow $*" >&2
        echo "       expected: $expected" >&2
        echo "       actual:   $actual" >&2
        echo "$output" >&2

        failures=$((failures + 1))
    fi
}

# 3. 执行 CLI 集成测试

# 帮助命令
check_exit 0 --help

# 未知子命令
check_exit 2 unknown

# 缺少必选参数
check_exit 2 infer

# 非法推理次数
check_exit 2 infer --input a.jpg --runs 0

# --sha256 缺少参数值或重复指定
check_exit 2 infer --input a.jpg --sha256
check_exit 2 infer --input a.jpg --sha256 aa --sha256 bb

# infer 检测模式参数校验（--task / --resize / --conf-thres / --iou-thres）
check_exit 2 infer --input a.jpg --task
check_exit 2 infer --input a.jpg --task segment
check_exit 2 infer --input a.jpg --task auto --task detect
check_exit 2 infer --input a.jpg --resize
check_exit 2 infer --input a.jpg --resize crop
check_exit 2 infer --input a.jpg --resize stretch --resize letterbox
check_exit 2 infer --input a.jpg --conf-thres
check_exit 2 infer --input a.jpg --conf-thres 0
check_exit 2 infer --input a.jpg --conf-thres -0.1
check_exit 2 infer --input a.jpg --conf-thres 1.1
check_exit 2 infer --input a.jpg --conf-thres abc
check_exit 2 infer --input a.jpg --conf-thres nan
check_exit 2 infer --input a.jpg --conf-thres 0.3 --conf-thres 0.5
check_exit 2 infer --input a.jpg --iou-thres
check_exit 2 infer --input a.jpg --iou-thres -0.1
check_exit 2 infer --input a.jpg --iou-thres 1.1
check_exit 2 infer --input a.jpg --iou-thres inf
check_exit 2 infer --input a.jpg --iou-thres 0.4 --iou-thres 0.5

# bench 子命令帮助与非法参数检查
check_exit 0 bench --help
check_exit 0 bench rknn --help
check_exit 2 bench
check_exit 2 bench unknown
check_exit 2 bench rknn --runs 0
check_exit 2 bench rknn --warmup -1
check_exit 2 bench rknn --core-mask invalid
check_exit 2 bench rknn --core-mask auto --core-mask 0
check_exit 2 bench rknn --output

# 模型文件不存在
check_exit 1 doctor --model "$tmp_dir/not_exist.rknn"

# 若当前二进制启用了 RKNN 且板端存在模型与 NPU 设备，补充端到端分类/检测模式回归验证
rknn_enabled=0
if "$EDGEFLOW" version | grep -q "^RKNN backend: ON$"; then
    rknn_enabled=1
fi
repo_root=$(cd "$(dirname "$0")/../.." && pwd)
default_model="/usr/share/model/RK3576/mobilenet_v1.rknn"
dog_jpg="/usr/share/model/dog_224x224.jpg"
if [ "$rknn_enabled" -eq 1 ] && [ -r "$default_model" ] && [ -r "$dog_jpg" ] && [ -r /dev/dri/renderD129 ] && [ -w /dev/dri/renderD129 ]; then
    cls_out=$("$EDGEFLOW" infer --model "$default_model" --input "$dog_jpg")
    if echo "$cls_out" | grep -q "^---- Top5 ----$" && echo "$cls_out" | grep -q "^Model SHA-256: (skipped)$"; then
        echo "[PASS] edgeflow infer auto-detected classify mode for mobilenet_v1 (SHA-256 skipped by default)"
    else
        echo "[FAIL] edgeflow infer missing '---- Top5 ----' or '(skipped)' SHA-256 for mobilenet_v1" >&2
        failures=$((failures + 1))
    fi
    if command -v python3 >/dev/null 2>&1; then
        bench_json=$("$EDGEFLOW" bench rknn --model "$default_model" --input "$dog_jpg" --warmup 1 --runs 2)
        if printf '%s' "$bench_json" | python3 -c "import json, sys; d = json.load(sys.stdin); h = d['options']['model_sha256']; assert len(h) == 64 and all(c in '0123456789abcdef' for c in h) and 'cpu_usage_pct' in d['process']['delta'] and 'npu_load_pct' in d['telemetry']['active']"; then
            echo "[PASS] edgeflow bench rknn emitted valid JSON with SHA-256, CPU and NPU load fields"
        else
            echo "[FAIL] edgeflow bench rknn JSON validation failed" >&2
            echo "$bench_json" >&2
            failures=$((failures + 1))
        fi
    fi
fi

yolo_model="$repo_root/models/yolov8n.rknn"
bus_jpg="$repo_root/models/bus.jpg"
if [ "$rknn_enabled" -eq 1 ] && [ -r "$yolo_model" ] && [ -r "$bus_jpg" ] && [ -r /dev/dri/renderD129 ] && [ -w /dev/dri/renderD129 ]; then
    check_exit 0 infer --model "$yolo_model" --input "$bus_jpg"
    check_exit 0 infer --model "$yolo_model" --input "$bus_jpg" --task detect --conf-thres 0.25 --iou-thres 0.45
    check_exit 1 infer --model "$yolo_model" --input "$bus_jpg" --task classify
    yolo_out=$("$EDGEFLOW" infer --model "$yolo_model" --input "$bus_jpg")
    if echo "$yolo_out" | grep -q "^---- Detections ([1-9][0-9]*) ----$" && echo "$yolo_out" | grep -q " - bus (id=5) \["; then
        echo "[PASS] edgeflow infer auto-detected yolov8n and found bus (id=5)"
    else
        echo "[FAIL] edgeflow infer detection output unexpected for yolov8n + bus.jpg" >&2
        echo "$yolo_out" >&2
        failures=$((failures + 1))
    fi

    # 跨分辨率推理回归 1: 640x640 bus.jpg -> 224x224 mobilenet_v1 (Stretch)
    if [ -r "$default_model" ]; then
        cross_cls=$("$EDGEFLOW" infer --model "$default_model" --input "$bus_jpg" --resize stretch)
        if echo "$cross_cls" | grep -q "(cpu, stretch 640x640 -> 224x224)" && echo "$cross_cls" | grep -q "^---- Top5 ----$"; then
            echo "[PASS] edgeflow infer cross-resolution classify (640x640 -> 224x224 stretch)"
        else
            echo "[FAIL] edgeflow infer cross-resolution classify failed for mobilenet_v1 + bus.jpg" >&2
            echo "$cross_cls" >&2
            failures=$((failures + 1))
        fi
    fi

    # 跨分辨率推理回归 2: 224x224 dog_224x224.jpg -> 640x640 yolov8n (Letterbox + 原图坐标反算校验)
    if [ -r "$dog_jpg" ] && command -v python3 >/dev/null 2>&1; then
        cross_det=$("$EDGEFLOW" infer --model "$yolo_model" --input "$dog_jpg" --resize letterbox --conf-thres 0.15)
        if printf '%s' "$cross_det" | python3 -c "import re, sys
text = sys.stdin.read()
assert '(cpu, letterbox 224x224 -> 640x640)' in text
boxes = re.findall(r' - (.+?) \(id=(\d+)\) \[([0-9.]+), ([0-9.]+), ([0-9.]+), ([0-9.]+)\]', text)
assert len(boxes) >= 1
found_dog = False
for _, cid, x1, y1, x2, y2 in boxes:
    fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
    assert 0.0 <= fx1 < fx2 <= 224.0 and 0.0 <= fy1 < fy2 <= 224.0
    if int(cid) == 16 and (fx2 - fx1) > 120.0:
        found_dog = True
assert found_dog"; then
            echo "[PASS] edgeflow infer cross-resolution detect (224x224 -> 640x640 letterbox + inverse box map)"
        else
            echo "[FAIL] edgeflow infer cross-resolution detect failed for yolov8n + dog_224x224.jpg" >&2
            echo "$cross_det" >&2
            failures=$((failures + 1))
        fi
    fi

    # 跨分辨率推理回归 3: 非正方形 1280x720 宽图 -> 640x640 yolov8n Letterbox 偏移反算校验
    if command -v python3 >/dev/null 2>&1 && python3 -c "import gi; gi.require_version('GdkPixbuf', '2.0'); from gi.repository import GdkPixbuf" >/dev/null 2>&1; then
        wide_jpg="$tmp_dir/bus_1280x720.jpg"
        python3 - "$bus_jpg" "$wide_jpg" <<'PY'
import sys, gi
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GdkPixbuf
bus = GdkPixbuf.Pixbuf.new_from_file(sys.argv[1])
canvas = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 1280, 720)
canvas.fill(0x202020ff)
bus.copy_area(0, 0, 640, 640, canvas, 320, 40)
canvas.savev(sys.argv[2], "jpeg", ["quality"], ["95"])
PY
        wide_det=$("$EDGEFLOW" infer --model "$yolo_model" --input "$wide_jpg" --resize letterbox)
        if printf '%s' "$wide_det" | python3 -c "import re, sys
text = sys.stdin.read()
assert '(cpu, letterbox 1280x720 -> 640x640)' in text
boxes = re.findall(r' - (.+?) \(id=(\d+)\) \[([0-9.]+), ([0-9.]+), ([0-9.]+), ([0-9.]+)\]', text)
found_bus = False
for _, cid, x1, y1, x2, y2 in boxes:
    fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
    assert 0.0 <= fx1 < fx2 <= 1280.0 and 0.0 <= fy1 < fy2 <= 720.0
    if int(cid) == 5 and 320.0 <= fx1 and fx2 <= 960.0 and 40.0 <= fy1 and fy2 <= 680.0:
        found_bus = True
assert found_bus"; then
            echo "[PASS] edgeflow infer non-square 1280x720 letterbox mapped bus box back into [320..960]x[40..680]"
        else
            echo "[FAIL] edgeflow infer 1280x720 letterbox inverse mapping check failed" >&2
            echo "$wide_det" >&2
            failures=$((failures + 1))
        fi
    fi
fi

# 4. 汇总测试结果
if [ "$failures" -eq 0 ]; then
    echo "[PASS] all CLI integration tests passed"
    exit 0
fi

echo "[FAIL] $failures CLI integration test(s) failed" >&2
exit 1