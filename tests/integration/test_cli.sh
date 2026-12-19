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

# infer 检测与预处理参数校验（--task / --preprocess / --resize / --conf-thres / --iou-thres）
check_exit 2 infer --input a.jpg --task
check_exit 2 infer --input a.jpg --task segment
check_exit 2 infer --input a.jpg --task auto --task detect
check_exit 2 infer --input a.jpg --preprocess
check_exit 2 infer --input a.jpg --preprocess gpu
check_exit 2 infer --input a.jpg --preprocess rga --preprocess cpu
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
check_exit 2 infer --input a.jpg --output-mode
check_exit 2 infer --input a.jpg --output-mode int8
check_exit 2 infer --input a.jpg --output-mode native --output-mode float
check_exit 2 infer --input a.jpg --zero-copy --zero-copy
check_exit 2 infer --input a.jpg --preprocess cpu --zero-copy

# bench 子命令帮助与非法参数检查
check_exit 0 bench --help
check_exit 0 bench rknn --help
check_exit 0 bench preprocess --help
check_exit 0 bench scheduler --help
check_exit 2 bench
check_exit 2 bench unknown
check_exit 2 bench scheduler --backend gpu
check_exit 2 bench scheduler --npu-mode invalid
check_exit 2 bench scheduler --workers 0
check_exit 2 bench scheduler --core-masks 0,2
check_exit 2 bench scheduler --core-masks 0,1 --workers 2
check_exit 2 bench scheduler --context-mode invalid
check_exit 2 bench scheduler --backpressure magic
check_exit 2 bench scheduler --workload random
check_exit 2 bench scheduler --high-priority-pct 51
check_exit 2 bench scheduler --requests 0
check_exit 2 bench scheduler --queue-size 0
check_exit 2 bench scheduler --preprocess cpu --zero-copy
check_exit 2 bench scheduler --backend rknn --output-mode native --bind-native-outputs
check_exit 2 bench scheduler --output
check_exit 2 bench rknn --runs 0
check_exit 2 bench rknn --warmup -1
check_exit 2 bench rknn --core-mask invalid
check_exit 2 bench rknn --core-mask auto --core-mask 0
check_exit 2 bench rknn --output
check_exit 2 bench preprocess --src invalid
check_exit 2 bench preprocess --src 0x100
check_exit 2 bench preprocess --dst 640
check_exit 2 bench preprocess --src-format yuyv
check_exit 2 bench preprocess --dst-format nv12
check_exit 2 bench preprocess --resize crop
check_exit 2 bench preprocess --memory vram
check_exit 2 bench preprocess --memory dmabuf --backend cpu
check_exit 2 bench preprocess --backend gpu
check_exit 2 bench preprocess --runs 0
check_exit 2 bench preprocess --warmup -1
check_exit 2 bench preprocess --runs 1 --runs 2
check_exit 2 bench preprocess --input a.jpg --src 1920x1080
check_exit 2 bench preprocess --input a.jpg --src-format rgb888
check_exit 2 bench preprocess --output

# 模型文件不存在
check_exit 1 doctor --model "$tmp_dir/not_exist.rknn"

# 检测当前构建的后端开关
rknn_enabled=0
if "$EDGEFLOW" version | grep -q "^RKNN backend: ON$"; then
    rknn_enabled=1
fi
rga_enabled=0
if "$EDGEFLOW" version | grep -q "^RGA backend: ON$"; then
    rga_enabled=1
fi

# 离线与板端均可用的 bench preprocess CPU 路径校验（不依赖 RKNN/RGA）
if command -v python3 >/dev/null 2>&1; then
    prep_cpu_json=$("$EDGEFLOW" bench preprocess --backend cpu --src 128x96 --dst 64x64 --resize letterbox --warmup 2 --runs 3)
    if printf '%s' "$prep_cpu_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert d['options']['src_width'] == 128 and d['options']['src_height'] == 96
assert d['options']['dst_width'] == 64 and d['options']['dst_height'] == 64
assert d['options']['resize_mode'] == 'letterbox'
assert d['options']['backends'] == 'cpu'
assert 'cpu' in d['results'] and 'rga' not in d['results']
assert 'comparison' not in d
c = d['results']['cpu']
for k in ('min_ms', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'max_ms', 'throughput_fps'):
    assert k in c['latency']
assert c['throughput']['wall_throughput_fps'] > 0
assert 'cpu_usage_pct' in c['process']['delta']
assert c['process']['delta']['open_fds_delta'] == 0
rss_delta = c['process']['delta']['vm_rss_delta_kib']
assert type(rss_delta) is int and abs(rss_delta) <= 1024"; then
        echo "[PASS] edgeflow bench preprocess --backend cpu emitted valid JSON"
    else
        echo "[FAIL] edgeflow bench preprocess --backend cpu JSON validation failed" >&2
        echo "$prep_cpu_json" >&2
        failures=$((failures + 1))
    fi

    prep_out_file="$tmp_dir/prep_cpu.json"
    if "$EDGEFLOW" bench preprocess --backend cpu --src 64x64 --dst 32x32 --resize stretch --warmup 1 --runs 2 --output "$prep_out_file" >/dev/null 2>&1 &&
       python3 -c "import json, sys; d = json.load(open(sys.argv[1])); assert d['options']['resize_mode'] == 'stretch' and 'cpu' in d['results']" "$prep_out_file"; then
        echo "[PASS] edgeflow bench preprocess --output wrote valid JSON file"
    else
        echo "[FAIL] edgeflow bench preprocess --output file check failed" >&2
        failures=$((failures + 1))
    fi

    # --input 与 --output 指向同一文件时必须拒绝并保持原文件不被覆盖
    same_io_file="$tmp_dir/same_io.jpg"
    printf 'sentinel-image-bytes' > "$same_io_file"
    check_exit 2 bench preprocess --backend cpu --input "$same_io_file" --output "$same_io_file" --warmup 1 --runs 1
    if [ "$(cat "$same_io_file")" = "sentinel-image-bytes" ]; then
        echo "[PASS] edgeflow bench preprocess preserved --input when --output points to same file"
    else
        echo "[FAIL] edgeflow bench preprocess overwrote --input file" >&2
        failures=$((failures + 1))
    fi

    # 离线与板端均可用的 bench scheduler mock 回归校验（含 burst / priority / deadline / SIGTERM / 只读目录）
    sched_sustained_json=$("$EDGEFLOW" bench scheduler --backend mock --workers 2 --streams 2 --inflight 4 --queue-size 8 --backpressure block --workload sustained --warmup 2 --requests 20 --mock-delay-us 200 --src 64x64 --src-format rgb888 --mock-dst-size 32)
    if printf '%s' "$sched_sustained_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert 'environment' in d and d['environment']['rknn_runtime_source'] == 'mock'
assert d['options']['backend'] == 'mock' and d['options']['workload'] == 'sustained'
c = d['results']['counts']
assert c['submitted'] == 20 and c['completed'] == 20
assert c['conservation_ok'] is True and c['scheduler_metrics_match'] is True
assert c['in_flight_after'] == 0 and c['queue_current_size_after'] == 0 and c['live_frames_after'] == 0
assert d['process']['delta']['open_fds_delta'] == 0
assert d['results']['throughput']['completed_fps'] > 0"; then
        echo "[PASS] edgeflow bench scheduler --backend mock sustained JSON validated"
    else
        echo "[FAIL] edgeflow bench scheduler mock sustained JSON validation failed" >&2
        echo "$sched_sustained_json" >&2
        failures=$((failures + 1))
    fi

    sched_burst_json=$("$EDGEFLOW" bench scheduler --backend mock --workers 2 --streams 4 --queue-size 8 --backpressure drop_oldest --workload burst --steady-fps 120 --burst-fps 1600 --steady-ms 100 --burst-ms 200 --recovery-ms 120 --deadline-ms 40 --high-priority-pct 15 --warmup 2 --mock-delay-us 3000 --src 64x64 --src-format rgb888 --mock-dst-size 32)
    if printf '%s' "$sched_burst_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert d['options']['workload'] == 'burst' and d['options']['backpressure'] == 'drop_oldest'
c = d['results']['counts']
assert c['conservation_ok'] is True and c['scheduler_metrics_match'] is True
assert c['queue_peak_size'] <= 8 and c['live_frames_after'] == 0
assert 'goodput' in d['results'] and d['results']['goodput']['deadline_ms'] == 40
assert 'priority_breakdown' in d['results'] and d['results']['priority_breakdown']['high']['submitted'] > 0
assert 'burst_phases' in d['results'] and 'steady' in d['results']['burst_phases'] and 'burst' in d['results']['burst_phases'] and 'recovery' in d['results']['burst_phases']
assert d['process']['delta']['open_fds_delta'] == 0"; then
        echo "[PASS] edgeflow bench scheduler --backend mock burst + priority + deadline JSON validated"
    else
        echo "[FAIL] edgeflow bench scheduler mock burst JSON validation failed" >&2
        echo "$sched_burst_json" >&2
        failures=$((failures + 1))
    fi

    # 磁盘只读/不可写路径故障注入：--output 写入只读目录必须返回退出码 1
    ro_dir="$tmp_dir/readonly_out"
    mkdir -p "$ro_dir"
    chmod 555 "$ro_dir"
    if [ "$(id -u)" -ne 0 ]; then
        check_exit 1 bench scheduler --backend mock --workers 1 --streams 1 --warmup 0 --requests 4 --mock-delay-us 100 --src 32x32 --src-format rgb888 --mock-dst-size 32 --output "$ro_dir/report.json"
    else
        check_exit 1 bench scheduler --backend mock --workers 1 --streams 1 --warmup 0 --requests 4 --mock-delay-us 100 --src 32x32 --src-format rgb888 --mock-dst-size 32 --output "$tmp_dir/missing_dir/report.json"
    fi
    chmod 755 "$ro_dir"

    # CLI 级 SIGTERM 优雅退出验证
    sigterm_json="$tmp_dir/sigterm_sched.json"
    "$EDGEFLOW" bench scheduler --backend mock --workers 2 --streams 4 --inflight 4 --queue-size 4 --backpressure block --workload sustained --warmup 0 --requests 5000 --mock-delay-us 20000 --src 32x32 --src-format rgb888 --mock-dst-size 32 --output "$sigterm_json" >/dev/null 2>&1 &
    sched_pid=$!
    sleep 0.15
    kill -TERM "$sched_pid" 2>/dev/null || true
    if wait "$sched_pid" && python3 -c "import json, sys
d = json.load(open(sys.argv[1]))
c = d['results']['counts']
assert c['interrupted_by_signal'] is True
assert c['conservation_ok'] is True
assert c['in_flight_after'] == 0 and c['queue_current_size_after'] == 0 and c['live_frames_after'] == 0
assert d['process']['delta']['open_fds_delta'] == 0" "$sigterm_json"; then
        echo "[PASS] edgeflow bench scheduler handled SIGTERM gracefully with valid JSON"
    else
        echo "[FAIL] edgeflow bench scheduler SIGTERM graceful shutdown check failed" >&2
        failures=$((failures + 1))
    fi
fi

if [ "$rknn_enabled" -eq 0 ]; then
    check_exit 1 bench scheduler --backend rknn --requests 4
fi

if [ "$rga_enabled" -eq 0 ]; then
    check_exit 1 bench preprocess --backend rga --src 64x64 --dst 32x32 --warmup 1 --runs 1
    check_exit 1 bench preprocess --backend both --src 64x64 --dst 32x32 --warmup 1 --runs 1

    # 关闭 RGA 时 --preprocess rga 与 --zero-copy 应在参数解析后立即拦截并输出明确错误信息
    no_rga_infer_rc=0
    no_rga_infer_out=$("$EDGEFLOW" infer --input "$tmp_dir/nonexistent.jpg" --preprocess rga 2>&1) || no_rga_infer_rc=$?
    if [ "$no_rga_infer_rc" -eq 1 ] && echo "$no_rga_infer_out" | grep -q "EDGEFLOW_WITH_RGA=OFF"; then
        echo "[PASS] edgeflow infer --preprocess rga failed fast with EDGEFLOW_WITH_RGA=OFF message"
    else
        echo "[FAIL] edgeflow infer --preprocess rga error check failed (rc=$no_rga_infer_rc)" >&2
        echo "$no_rga_infer_out" >&2
        failures=$((failures + 1))
    fi

    no_rga_zc_rc=0
    no_rga_zc_out=$("$EDGEFLOW" infer --input "$tmp_dir/nonexistent.jpg" --zero-copy 2>&1) || no_rga_zc_rc=$?
    if [ "$no_rga_zc_rc" -eq 1 ] && echo "$no_rga_zc_out" | grep -q "EDGEFLOW_WITH_RGA=OFF"; then
        echo "[PASS] edgeflow infer --zero-copy failed fast with EDGEFLOW_WITH_RGA=OFF message"
    else
        echo "[FAIL] edgeflow infer --zero-copy error check failed (rc=$no_rga_zc_rc)" >&2
        echo "$no_rga_zc_out" >&2
        failures=$((failures + 1))
    fi

    no_rga_bench_rc=0
    no_rga_bench_out=$("$EDGEFLOW" bench preprocess --backend rga --src 64x64 --dst 32x32 --warmup 1 --runs 1 2>&1) || no_rga_bench_rc=$?
    if [ "$no_rga_bench_rc" -eq 1 ] && echo "$no_rga_bench_out" | grep -q "RGA backend is disabled"; then
        echo "[PASS] edgeflow bench preprocess --backend rga emitted clear disabled message"
    else
        echo "[FAIL] edgeflow bench preprocess --backend rga error check failed (rc=$no_rga_bench_rc)" >&2
        echo "$no_rga_bench_out" >&2
        failures=$((failures + 1))
    fi
fi

# 板端 RGA bench preprocess 回归校验（不依赖 RKNN）
if [ "$rga_enabled" -eq 1 ] && [ -r /dev/rga ] && [ -w /dev/rga ] && command -v python3 >/dev/null 2>&1; then
    prep_1080p_json=$("$EDGEFLOW" bench preprocess --src 1920x1080 --dst 640x640 --resize letterbox --warmup 2 --runs 5)
    if printf '%s' "$prep_1080p_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert d['options']['src_width'] == 1920 and d['options']['src_height'] == 1080
assert d['options']['dst_width'] == 640 and d['options']['dst_height'] == 640
assert 'cpu' in d['results'] and 'rga' in d['results']
c = d['results']['cpu']
r = d['results']['rga']
assert r['rga_runs'] == 5 and r['cpu_fallbacks'] == 0
assert c['process']['delta']['open_fds_delta'] == 0 and c['process']['delta']['vm_rss_delta_kib'] == 0
assert r['process']['delta']['open_fds_delta'] == 0 and r['process']['delta']['vm_rss_delta_kib'] == 0
cmp = d['comparison']
assert cmp['speedup_mean'] > 0 and cmp['speedup_p50'] > 0 and cmp['speedup_fps'] > 0
pe = cmp['pixel_error']
assert pe['letterbox_match'] is True
assert pe['compared_bytes'] == 640 * 640 * 3
assert pe['border_max_diff'] == 0
assert pe['mae'] < 2.0 and pe['max_diff'] <= 4"; then
        echo "[PASS] edgeflow bench preprocess 1920x1080->640x640 letterbox CPU vs RGA JSON validated"
    else
        echo "[FAIL] edgeflow bench preprocess 1920x1080->640x640 validation failed" >&2
        echo "$prep_1080p_json" >&2
        failures=$((failures + 1))
    fi

    prep_720p_json=$("$EDGEFLOW" bench preprocess --src 1280x720 --dst 224x224 --resize stretch --warmup 2 --runs 5)
    if printf '%s' "$prep_720p_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert d['options']['src_width'] == 1280 and d['options']['dst_width'] == 224
assert d['options']['resize_mode'] == 'stretch'
r = d['results']['rga']
assert r['rga_runs'] == 5 and r['cpu_fallbacks'] == 0
assert d['results']['cpu']['process']['delta']['vm_rss_delta_kib'] == 0
assert r['process']['delta']['vm_rss_delta_kib'] == 0
pe = d['comparison']['pixel_error']
assert pe['letterbox_match'] is True and pe['border_max_diff'] == 0
assert pe['mae'] < 2.0 and pe['max_diff'] <= 4"; then
        echo "[PASS] edgeflow bench preprocess 1280x720->224x224 stretch CPU vs RGA JSON validated"
    else
        echo "[FAIL] edgeflow bench preprocess 1280x720->224x224 validation failed" >&2
        echo "$prep_720p_json" >&2
        failures=$((failures + 1))
    fi

    if [ -r /dev/dma_heap/system ] && [ -w /dev/dma_heap/system ]; then
        prep_dma_json=$("$EDGEFLOW" bench preprocess --src 1280x720 --dst 640x640 --src-format nv12 --memory dmabuf --resize letterbox --warmup 2 --runs 5)
        if printf '%s' "$prep_dma_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert d['options']['src_format'] == 'NV12' and d['options']['src_memory'] == 'dmabuf'
r = d['results']['rga']
assert r['rga_runs'] == 5 and r['cpu_fallbacks'] == 0
assert r['process']['delta']['open_fds_delta'] == 0 and r['process']['delta']['vm_rss_delta_kib'] == 0
pe = d['comparison']['pixel_error']
assert pe['letterbox_match'] is True and pe['border_max_diff'] == 0
assert pe['mae'] < 3.0 and pe['max_diff'] <= 8"; then
            echo "[PASS] edgeflow bench preprocess DMA-BUF NV12 1280x720->640x640 validated"
        else
            echo "[FAIL] edgeflow bench preprocess DMA-BUF NV12 validation failed" >&2
            echo "$prep_dma_json" >&2
            failures=$((failures + 1))
        fi
    fi
fi

# 若当前二进制启用了 RKNN 且板端存在模型与 NPU 设备，补充端到端分类/检测模式回归验证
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

    cls_native_out=$("$EDGEFLOW" infer --model "$default_model" --input "$dog_jpg" --output-mode native --runs 2)
    if echo "$cls_native_out" | grep -q "^RKNN input: Host, bindings=0, output\[0\]=Float16$" && echo "$cls_native_out" | grep -q "0\.935059 - 156"; then
        echo "[PASS] edgeflow infer mobilenet_v1 --output-mode native (Host Float16)"
    else
        echo "[FAIL] edgeflow infer mobilenet_v1 --output-mode native check failed" >&2
        echo "$cls_native_out" >&2
        failures=$((failures + 1))
    fi

    if [ "$rga_enabled" -eq 1 ] && [ -r /dev/rga ] && [ -w /dev/rga ] && [ -r /dev/dma_heap/system ] && [ -w /dev/dma_heap/system ]; then
        cls_dma_out=$("$EDGEFLOW" infer --model "$default_model" --input "$dog_jpg" --zero-copy --output-mode native --runs 2)
        if echo "$cls_dma_out" | grep -q "^RKNN input: DMA-BUF, bindings=1, output\[0\]=Float16$" && echo "$cls_dma_out" | grep -q "0\.935059 - 156"; then
            echo "[PASS] edgeflow infer mobilenet_v1 --zero-copy --output-mode native (DMA-BUF bindings=1)"
        else
            echo "[FAIL] edgeflow infer mobilenet_v1 --zero-copy --output-mode native check failed" >&2
            echo "$cls_dma_out" >&2
            failures=$((failures + 1))
        fi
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

    yolo_native_out=$("$EDGEFLOW" infer --model "$yolo_model" --input "$bus_jpg" --output-mode native --runs 2)
    if echo "$yolo_native_out" | grep -q "^RKNN input: Host, bindings=0, output\[0\]=Int8$" && echo "$yolo_native_out" | grep -q "^---- Detections (5) ----$"; then
        echo "[PASS] edgeflow infer yolov8n --output-mode native (Host Int8, 5 detections)"
    else
        echo "[FAIL] edgeflow infer yolov8n --output-mode native check failed" >&2
        echo "$yolo_native_out" >&2
        failures=$((failures + 1))
    fi

    if [ "$rga_enabled" -eq 1 ] && [ -r /dev/rga ] && [ -w /dev/rga ] && [ -r /dev/dma_heap/system ] && [ -w /dev/dma_heap/system ]; then
        yolo_dma_out=$("$EDGEFLOW" infer --model "$yolo_model" --input "$bus_jpg" --zero-copy --output-mode native --runs 2)
        if echo "$yolo_dma_out" | grep -q "^RKNN input: DMA-BUF, bindings=1, output\[0\]=Int8$" && echo "$yolo_dma_out" | grep -q "^---- Detections (5) ----$"; then
            echo "[PASS] edgeflow infer yolov8n --zero-copy --output-mode native (DMA-BUF bindings=1, 5 detections)"
        else
            echo "[FAIL] edgeflow infer yolov8n --zero-copy --output-mode native check failed" >&2
            echo "$yolo_dma_out" >&2
            failures=$((failures + 1))
        fi

        if command -v python3 >/dev/null 2>&1; then
            sched_rknn_json=$("$EDGEFLOW" bench scheduler --backend rknn --model "$yolo_model" --npu-mode dual_core --zero-copy --output-mode native --bind-native-outputs --streams 2 --inflight 4 --queue-size 16 --warmup 4 --requests 12)
            if printf '%s' "$sched_rknn_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
env = d['environment']
assert env['rknn_sdk_version'] and env['rknn_driver_version']
assert env['npu_freq_mhz'] is not None and env['npu_governor']
c = d['results']['counts']
assert c['submitted'] == 12 and c['completed'] == 12 and c['conservation_ok'] is True and c['scheduler_metrics_match'] is True
bp = d['results']['backend_profile']
assert bp['bound_outputs_enabled'] is True and bp['dma_bindings_total'] == 2 and bp['rga_fallbacks_total'] == 0
assert d['process']['delta']['open_fds_delta'] == 0"; then
                echo "[PASS] edgeflow bench scheduler RKNN dual_core + DMA + bound NEON JSON validated"
            else
                echo "[FAIL] edgeflow bench scheduler RKNN dual_core JSON validation failed" >&2
                echo "$sched_rknn_json" >&2
                failures=$((failures + 1))
            fi
        fi
    fi

    # 跨分辨率推理回归 1: 640x640 bus.jpg -> 224x224 mobilenet_v1 (分类默认 Stretch, 分别验证 cpu 与 auto/rga)
    if [ -r "$default_model" ]; then
        cross_cls_cpu=$("$EDGEFLOW" infer --model "$default_model" --input "$bus_jpg" --preprocess cpu)
        if echo "$cross_cls_cpu" | grep -q "(cpu, stretch 640x640 -> 224x224)" && echo "$cross_cls_cpu" | grep -q "^---- Top5 ----$"; then
            echo "[PASS] edgeflow infer cross-resolution classify CPU (640x640 -> 224x224 default stretch)"
        else
            echo "[FAIL] edgeflow infer cross-resolution classify CPU failed for mobilenet_v1 + bus.jpg" >&2
            echo "$cross_cls_cpu" >&2
            failures=$((failures + 1))
        fi

        if [ "$rga_enabled" -eq 1 ] && [ -r /dev/rga ] && [ -w /dev/rga ]; then
            cross_cls_rga=$("$EDGEFLOW" infer --model "$default_model" --input "$bus_jpg" --preprocess rga)
            if echo "$cross_cls_rga" | grep -q "(rga, stretch 640x640 -> 224x224)" && echo "$cross_cls_rga" | grep -q "^---- Top5 ----$"; then
                echo "[PASS] edgeflow infer cross-resolution classify RGA (640x640 -> 224x224 default stretch)"
            else
                echo "[FAIL] edgeflow infer cross-resolution classify RGA failed for mobilenet_v1 + bus.jpg" >&2
                echo "$cross_cls_rga" >&2
                failures=$((failures + 1))
            fi
        fi
    fi

    # 跨分辨率推理回归 2: 224x224 dog_224x224.jpg -> 640x640 yolov8n (检测默认 Letterbox + 原图坐标反算校验)
    if [ -r "$dog_jpg" ] && command -v python3 >/dev/null 2>&1; then
        cross_det=$("$EDGEFLOW" infer --model "$yolo_model" --input "$dog_jpg" --preprocess cpu --resize letterbox --conf-thres 0.15)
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
            echo "[PASS] edgeflow infer cross-resolution detect CPU (224x224 -> 640x640 letterbox + inverse box map)"
        else
            echo "[FAIL] edgeflow infer cross-resolution detect CPU failed for yolov8n + dog_224x224.jpg" >&2
            echo "$cross_det" >&2
            failures=$((failures + 1))
        fi
    fi

    # 跨分辨率推理回归 3: 非正方形 1280x720 / 1920x1080 宽图 -> 640x640 yolov8n
    # 覆盖 CPU 与 RGA/auto Letterbox 偏移反算、CPU/RGA 真实图片检测一致性及奇数宽度回退校验
    if command -v python3 >/dev/null 2>&1 && python3 -c "import gi; gi.require_version('GdkPixbuf', '2.0'); from gi.repository import GdkPixbuf" >/dev/null 2>&1; then
        wide_jpg="$tmp_dir/bus_1280x720.jpg"
        fhd_jpg="$tmp_dir/bus_1920x1080.jpg"
        odd_jpg="$tmp_dir/bus_641x640.jpg"
        python3 - "$bus_jpg" "$wide_jpg" "$fhd_jpg" "$odd_jpg" <<'PY'
import sys, gi
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GdkPixbuf
bus = GdkPixbuf.Pixbuf.new_from_file(sys.argv[1])
canvas = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 1280, 720)
canvas.fill(0x202020ff)
bus.copy_area(0, 0, 640, 640, canvas, 320, 40)
canvas.savev(sys.argv[2], "jpeg", ["quality"], ["95"])

fhd = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 1920, 1080)
fhd.fill(0x202020ff)
bus.copy_area(0, 0, 640, 640, fhd, 640, 220)
fhd.savev(sys.argv[3], "jpeg", ["quality"], ["95"])

odd = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 641, 640)
odd.fill(0x202020ff)
bus.copy_area(0, 0, 640, 640, odd, 0, 0)
odd.savev(sys.argv[4], "jpeg", ["quality"], ["95"])
PY
        wide_det_cpu=$("$EDGEFLOW" infer --model "$yolo_model" --input "$wide_jpg" --preprocess cpu)
        if printf '%s' "$wide_det_cpu" | python3 -c "import re, sys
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
            echo "[PASS] edgeflow infer non-square 1280x720 CPU letterbox mapped bus box back into [320..960]x[40..680]"
        else
            echo "[FAIL] edgeflow infer 1280x720 CPU letterbox inverse mapping check failed" >&2
            echo "$wide_det_cpu" >&2
            failures=$((failures + 1))
        fi

        fhd_det_cpu=$("$EDGEFLOW" infer --model "$yolo_model" --input "$fhd_jpg" --preprocess cpu)
        if printf '%s' "$fhd_det_cpu" | python3 -c "import re, sys
text = sys.stdin.read()
assert '(cpu, letterbox 1920x1080 -> 640x640)' in text
boxes = re.findall(r' - (.+?) \(id=(\d+)\) \[([0-9.]+), ([0-9.]+), ([0-9.]+), ([0-9.]+)\]', text)
found_bus = False
for _, cid, x1, y1, x2, y2 in boxes:
    fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
    assert 0.0 <= fx1 < fx2 <= 1920.0 and 0.0 <= fy1 < fy2 <= 1080.0
    if int(cid) == 5 and 640.0 <= fx1 and fx2 <= 1280.0 and 220.0 <= fy1 and fy2 <= 860.0:
        found_bus = True
assert found_bus"; then
            echo "[PASS] edgeflow infer 1920x1080 CPU letterbox mapped bus box back into [640..1280]x[220..860]"
        else
            echo "[FAIL] edgeflow infer 1920x1080 CPU letterbox inverse mapping check failed" >&2
            echo "$fhd_det_cpu" >&2
            failures=$((failures + 1))
        fi

        if [ "$rga_enabled" -eq 1 ] && [ -r /dev/rga ] && [ -w /dev/rga ]; then
            wide_det_auto=$("$EDGEFLOW" infer --model "$yolo_model" --input "$wide_jpg")
            if printf '%s' "$wide_det_auto" | python3 -c "import re, sys
text = sys.stdin.read()
assert '(rga, letterbox 1280x720 -> 640x640)' in text
boxes = re.findall(r' - (.+?) \(id=(\d+)\) \[([0-9.]+), ([0-9.]+), ([0-9.]+), ([0-9.]+)\]', text)
found_bus = False
for _, cid, x1, y1, x2, y2 in boxes:
    fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
    assert 0.0 <= fx1 < fx2 <= 1280.0 and 0.0 <= fy1 < fy2 <= 720.0
    if int(cid) == 5 and 320.0 <= fx1 and fx2 <= 960.0 and 40.0 <= fy1 and fy2 <= 680.0:
        found_bus = True
assert found_bus"; then
                echo "[PASS] edgeflow infer non-square 1280x720 auto/RGA letterbox mapped bus box back into [320..960]x[40..680]"
            else
                echo "[FAIL] edgeflow infer 1280x720 auto/RGA letterbox inverse mapping check failed" >&2
                echo "$wide_det_auto" >&2
                failures=$((failures + 1))
            fi

            # 1920x1080 RGA 推理坐标反算及与 CPU 真实图片检测结果 IoU 一致性对比
            fhd_det_rga=$("$EDGEFLOW" infer --model "$yolo_model" --input "$fhd_jpg" --preprocess rga)
            if python3 - "$fhd_det_cpu" "$fhd_det_rga" <<'PY'
import re, sys
cpu_text, rga_text = sys.argv[1], sys.argv[2]
assert "(rga, letterbox 1920x1080 -> 640x640)" in rga_text
pat = re.compile(r' - (.+?) \(id=(\d+)\) \[([0-9.]+), ([0-9.]+), ([0-9.]+), ([0-9.]+)\]')
def parse_bus(text):
    buses = []
    for _, cid, x1, y1, x2, y2 in pat.findall(text):
        fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
        assert 0.0 <= fx1 < fx2 <= 1920.0 and 0.0 <= fy1 < fy2 <= 1080.0
        if int(cid) == 5:
            assert 640.0 <= fx1 and fx2 <= 1280.0 and 220.0 <= fy1 and fy2 <= 860.0
            buses.append((fx1, fy1, fx2, fy2))
    assert buses
    return buses[0]
b1, b2 = parse_bus(cpu_text), parse_bus(rga_text)
ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
iou = inter / (area1 + area2 - inter)
assert iou >= 0.85, f"CPU vs RGA bus box IoU too low: {iou:.4f}"
PY
            then
                echo "[PASS] edgeflow infer 1920x1080 RGA letterbox & CPU/RGA bus detection consistency (IoU >= 0.85)"
            else
                echo "[FAIL] edgeflow infer 1920x1080 RGA vs CPU detection consistency check failed" >&2
                echo "$fhd_det_rga" >&2
                failures=$((failures + 1))
            fi

            # 奇数宽 641x640 (stride=1923 不满足 RGA 4 字节对齐): auto 回退 CPU, rga / --zero-copy 严格拒绝
            check_exit 1 infer --model "$yolo_model" --input "$odd_jpg" --preprocess rga
            if [ -r /dev/dma_heap/system ] && [ -w /dev/dma_heap/system ]; then
                check_exit 1 infer --model "$yolo_model" --input "$odd_jpg" --zero-copy
            fi
            odd_det_auto=$("$EDGEFLOW" infer --model "$yolo_model" --input "$odd_jpg" --preprocess auto)
            if echo "$odd_det_auto" | grep -q "(cpu \[rga fallback\], letterbox 641x640 -> 640x640)" && echo "$odd_det_auto" | grep -q " - bus (id=5) \["; then
                echo "[PASS] edgeflow infer unaligned 641x640 auto fell back to CPU and detected bus"
            else
                echo "[FAIL] edgeflow infer unaligned 641x640 auto fallback check failed" >&2
                echo "$odd_det_auto" >&2
                failures=$((failures + 1))
            fi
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