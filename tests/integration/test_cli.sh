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

tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

repo_root=$(cd "$(dirname "$0")/../.." && pwd)

# 2. 通用退出码检查函数
check_exit() {
    expected="$1"
    shift

    if output=$("$EDGEFLOW" "$@" 2>&1); then
        actual=0
    else
        actual=$?
    fi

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

# 生成临时 YAML 配置文件
write_cfg() {
    cfg_path="$1"
    cat > "$cfg_path"
}

# ==================== 3. 基础 CLI 与 validate 校验 ====================

check_exit 0 --help
check_exit 0 version
check_exit 0 doctor --help
check_exit 0 validate --help
check_exit 0 infer --help
check_exit 0 bench --help
check_exit 2 unknown
check_exit 2 validate
check_exit 2 validate -c
check_exit 2 infer
check_exit 2 bench
# 旧细碎 CLI flags 必须被拒绝
check_exit 2 infer --input a.jpg
check_exit 2 bench rknn --runs 10

# 配置文件不存在返回 1, 语法/字段错误返回 2
check_exit 1 validate -c "$tmp_dir/not_exist.yaml"
check_exit 2 validate -c "$tmp_dir"

write_cfg "$tmp_dir/valid_infer.yaml" <<'EOF'
version: 1
model:
  path: ./models/yolov8n.rknn
infer:
  input: ./models/bus.jpg
EOF
check_exit 0 validate -c "$tmp_dir/valid_infer.yaml"
check_exit 0 validate --config="$tmp_dir/valid_infer.yaml"
check_exit 2 validate -c "$tmp_dir/valid_infer.yaml" -c "$tmp_dir/valid_infer.yaml"
check_exit 2 validate --help -c "$tmp_dir/valid_infer.yaml"
# infer 配置交给 bench 必须拒绝
check_exit 2 bench -c "$tmp_dir/valid_infer.yaml"

# 拼写错误(未知键)与跨字段冲突必须返回 2
write_cfg "$tmp_dir/typo.yaml" <<'EOF'
version: 1
postprocess:
  conf_thres: 0.25
EOF
check_exit 2 validate -c "$tmp_dir/typo.yaml"

write_cfg "$tmp_dir/bad_zc.yaml" <<'EOF'
version: 1
model:
  zero_copy: true
preprocess:
  backend: cpu
infer:
  input: a.jpg
EOF
check_exit 2 validate -c "$tmp_dir/bad_zc.yaml"
check_exit 2 infer -c "$tmp_dir/bad_zc.yaml"

write_cfg "$tmp_dir/bad_sched.yaml" <<'EOF'
version: 1
model:
  backend: rknn
  output_mode: native
  bind_native_outputs: true
bench:
  target: scheduler
EOF
check_exit 2 validate -c "$tmp_dir/bad_sched.yaml"

# 仓库内所有预置 configs/*.yaml 必须全部通过离线 validate 校验
for cfg_file in "$repo_root"/configs/*.yaml; do
    check_exit 0 validate -c "$cfg_file"
done

# doctor 指定不存在的模型返回 1
write_cfg "$tmp_dir/doctor_missing.yaml" <<EOF
version: 1
model:
  path: "$tmp_dir/not_exist.rknn"
EOF
check_exit 1 doctor -c "$tmp_dir/doctor_missing.yaml"

# 检测当前构建的后端开关
rknn_enabled=0
if "$EDGEFLOW" version | grep -q "^RKNN backend: ON$"; then
    rknn_enabled=1
fi
rga_enabled=0
if "$EDGEFLOW" version | grep -q "^RGA backend: ON$"; then
    rga_enabled=1
fi

# ==================== 4. 离线与板端通用 bench (CPU / Mock) ====================

if command -v python3 >/dev/null 2>&1; then
    write_cfg "$tmp_dir/prep_cpu.yaml" <<'EOF'
version: 1
preprocess:
  resize: letterbox
  src:
    width: 128
    height: 96
    format: rgb888
    memory: host
  dst:
    width: 64
    height: 64
    format: rgb888
bench:
  target: preprocess
  backends: cpu
  warmup: 2
  runs: 3
EOF
    prep_cpu_json=$("$EDGEFLOW" bench -c "$tmp_dir/prep_cpu.yaml")
    if printf '%s' "$prep_cpu_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert d['options']['src_width'] == 128 and d['options']['src_height'] == 96
assert d['options']['dst_width'] == 64 and d['options']['dst_height'] == 64
assert d['options']['resize_mode'] == 'letterbox'
assert d['options']['backends'] == 'cpu'
assert 'cpu' in d['results'] and 'rga' not in d['results']
assert d['results']['cpu']['process']['delta']['open_fds_delta'] == 0"; then
        echo "[PASS] edgeflow bench preprocess CPU YAML emitted valid JSON"
    else
        echo "[FAIL] edgeflow bench preprocess CPU YAML JSON validation failed" >&2
        echo "$prep_cpu_json" >&2
        failures=$((failures + 1))
    fi

    # 写入文件与输入输出同文件保护
    prep_out_file="$tmp_dir/prep_cpu.json"
    write_cfg "$tmp_dir/prep_cpu_file.yaml" <<EOF
version: 1
preprocess:
  resize: stretch
  src:
    width: 64
    height: 64
  dst:
    width: 32
    height: 32
bench:
  target: preprocess
  backends: cpu
  warmup: 1
  runs: 2
  output: "$prep_out_file"
EOF
    if "$EDGEFLOW" bench -c "$tmp_dir/prep_cpu_file.yaml" >/dev/null 2>&1 &&
       python3 -c "import json, sys; d = json.load(open(sys.argv[1])); assert d['options']['resize_mode'] == 'stretch' and 'cpu' in d['results']" "$prep_out_file"; then
        echo "[PASS] edgeflow bench preprocess output wrote valid JSON file"
    else
        echo "[FAIL] edgeflow bench preprocess output file check failed" >&2
        failures=$((failures + 1))
    fi

    same_io_file="$tmp_dir/same_io.jpg"
    printf 'sentinel-image-bytes' > "$same_io_file"
    write_cfg "$tmp_dir/prep_same_io.yaml" <<EOF
version: 1
bench:
  target: preprocess
  backends: cpu
  input: "$same_io_file"
  output: "$same_io_file"
  warmup: 1
  runs: 1
EOF
    check_exit 2 bench -c "$tmp_dir/prep_same_io.yaml"
    if [ "$(cat "$same_io_file")" = "sentinel-image-bytes" ]; then
        echo "[PASS] edgeflow bench preprocess preserved input when output points to same file"
    else
        echo "[FAIL] edgeflow bench preprocess overwrote input file" >&2
        failures=$((failures + 1))
    fi

    # bench scheduler mock sustained
    write_cfg "$tmp_dir/sched_mock_sustained.yaml" <<'EOF'
version: 1
model:
  backend: mock
preprocess:
  backend: cpu
  src:
    width: 64
    height: 64
    format: rgb888
    memory: host
scheduler:
  workers: 2
  queue_size: 8
  backpressure: block
bench:
  target: scheduler
  workload: sustained
  streams: 2
  inflight: 4
  warmup: 2
  requests: 20
  mock:
    delay_us: 200
    dst_size: 32
EOF
    sched_sustained_json=$("$EDGEFLOW" bench -c "$tmp_dir/sched_mock_sustained.yaml")
    if printf '%s' "$sched_sustained_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert d['environment']['rknn_runtime_source'] == 'mock'
c = d['results']['counts']
assert c['submitted'] == 20 and c['completed'] == 20
assert c['conservation_ok'] is True and c['scheduler_metrics_match'] is True
assert c['in_flight_after'] == 0 and c['queue_current_size_after'] == 0 and c['live_frames_after'] == 0
assert d['process']['delta']['open_fds_delta'] == 0"; then
        echo "[PASS] edgeflow bench scheduler mock sustained YAML JSON validated"
    else
        echo "[FAIL] edgeflow bench scheduler mock sustained YAML validation failed" >&2
        echo "$sched_sustained_json" >&2
        failures=$((failures + 1))
    fi

    # bench scheduler mock burst + priority + deadline
    write_cfg "$tmp_dir/sched_mock_burst.yaml" <<'EOF'
version: 1
model:
  backend: mock
preprocess:
  backend: cpu
  src:
    width: 64
    height: 64
    format: rgb888
    memory: host
scheduler:
  workers: 2
  queue_size: 8
  backpressure: drop_oldest
  deadline_ms: 40
bench:
  target: scheduler
  workload: burst
  streams: 4
  warmup: 2
  high_priority_pct: 15
  burst:
    steady_fps: 120
    burst_fps: 1600
    steady_ms: 100
    burst_ms: 200
    recovery_ms: 120
  mock:
    delay_us: 3000
    dst_size: 32
EOF
    sched_burst_json=$("$EDGEFLOW" bench -c "$tmp_dir/sched_mock_burst.yaml")
    if printf '%s' "$sched_burst_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert d['options']['workload'] == 'burst' and d['options']['backpressure'] == 'drop_oldest'
c = d['results']['counts']
assert c['conservation_ok'] is True and c['scheduler_metrics_match'] is True
assert c['queue_peak_size'] <= 8 and c['live_frames_after'] == 0
assert d['results']['goodput']['deadline_ms'] == 40
assert d['results']['priority_breakdown']['high']['submitted'] > 0
assert d['process']['delta']['open_fds_delta'] == 0"; then
        echo "[PASS] edgeflow bench scheduler mock burst YAML JSON validated"
    else
        echo "[FAIL] edgeflow bench scheduler mock burst YAML validation failed" >&2
        echo "$sched_burst_json" >&2
        failures=$((failures + 1))
    fi

    # 磁盘只读路径故障注入
    ro_dir="$tmp_dir/readonly_out"
    mkdir -p "$ro_dir"
    chmod 555 "$ro_dir"
    if [ "$(id -u)" -ne 0 ]; then
        ro_target="$ro_dir/report.json"
    else
        ro_target="$tmp_dir/missing_dir/report.json"
    fi
    write_cfg "$tmp_dir/sched_ro.yaml" <<EOF
version: 1
model:
  backend: mock
preprocess:
  backend: cpu
  src:
    width: 32
    height: 32
    format: rgb888
scheduler:
  workers: 1
bench:
  target: scheduler
  streams: 1
  warmup: 0
  requests: 4
  mock:
    delay_us: 100
    dst_size: 32
  output: "$ro_target"
EOF
    check_exit 1 bench -c "$tmp_dir/sched_ro.yaml"
    chmod 755 "$ro_dir"

    # CLI 级 SIGTERM 优雅退出
    sigterm_json="$tmp_dir/sigterm_sched.json"
    write_cfg "$tmp_dir/sched_sigterm.yaml" <<EOF
version: 1
model:
  backend: mock
preprocess:
  backend: cpu
  src:
    width: 32
    height: 32
    format: rgb888
scheduler:
  workers: 2
  queue_size: 4
  backpressure: block
bench:
  target: scheduler
  streams: 4
  inflight: 4
  warmup: 0
  requests: 5000
  mock:
    delay_us: 20000
    dst_size: 32
  output: "$sigterm_json"
EOF
    "$EDGEFLOW" bench -c "$tmp_dir/sched_sigterm.yaml" >/dev/null 2>&1 &
    sched_pid=$!
    sleep 0.15
    kill -TERM "$sched_pid" 2>/dev/null || true
    if wait "$sched_pid" && python3 -c "import json, sys
d = json.load(open(sys.argv[1]))
c = d['results']['counts']
assert c['interrupted_by_signal'] is True and c['conservation_ok'] is True
assert c['in_flight_after'] == 0 and c['queue_current_size_after'] == 0 and c['live_frames_after'] == 0
assert d['process']['delta']['open_fds_delta'] == 0" "$sigterm_json"; then
        echo "[PASS] edgeflow bench scheduler handled SIGTERM gracefully with valid JSON"
    else
        echo "[FAIL] edgeflow bench scheduler SIGTERM graceful shutdown check failed" >&2
        failures=$((failures + 1))
    fi
fi

# ==================== 5. 编译开关关闭时的快速拦截 ====================

if [ "$rknn_enabled" -eq 0 ]; then
    write_cfg "$tmp_dir/rknn_off.yaml" <<'EOF'
version: 1
model:
  backend: rknn
bench:
  target: scheduler
  requests: 4
EOF
    check_exit 1 bench -c "$tmp_dir/rknn_off.yaml"
fi

if [ "$rga_enabled" -eq 0 ]; then
    write_cfg "$tmp_dir/rga_off_prep.yaml" <<'EOF'
version: 1
preprocess:
  src:
    width: 64
    height: 64
  dst:
    width: 32
    height: 32
bench:
  target: preprocess
  backends: rga
  warmup: 1
  runs: 1
EOF
    check_exit 1 bench -c "$tmp_dir/rga_off_prep.yaml"

    write_cfg "$tmp_dir/rga_off_infer.yaml" <<EOF
version: 1
preprocess:
  backend: rga
infer:
  input: "$tmp_dir/nonexistent.jpg"
EOF
    no_rga_rc=0
    no_rga_out=$("$EDGEFLOW" infer -c "$tmp_dir/rga_off_infer.yaml" 2>&1) || no_rga_rc=$?
    if [ "$no_rga_rc" -eq 1 ] && echo "$no_rga_out" | grep -q "EDGEFLOW_WITH_RGA=OFF"; then
        echo "[PASS] edgeflow infer preprocess=rga failed fast with EDGEFLOW_WITH_RGA=OFF"
    else
        echo "[FAIL] edgeflow infer preprocess=rga error check failed (rc=$no_rga_rc)" >&2
        echo "$no_rga_out" >&2
        failures=$((failures + 1))
    fi
fi

# ==================== 6. 板端 RGA 与 RKNN 端到端回归 ====================

if [ "$rga_enabled" -eq 1 ] && [ -r /dev/rga ] && [ -w /dev/rga ] && command -v python3 >/dev/null 2>&1; then
    write_cfg "$tmp_dir/prep_1080p.yaml" <<'EOF'
version: 1
preprocess:
  resize: letterbox
  src:
    width: 1920
    height: 1080
    format: rgb888
    memory: host
  dst:
    width: 640
    height: 640
    format: rgb888
bench:
  target: preprocess
  backends: both
  warmup: 2
  runs: 5
EOF
    prep_1080p_json=$("$EDGEFLOW" bench -c "$tmp_dir/prep_1080p.yaml")
    if printf '%s' "$prep_1080p_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert 'cpu' in d['results'] and 'rga' in d['results']
assert d['results']['rga']['rga_runs'] == 5 and d['results']['rga']['cpu_fallbacks'] == 0
pe = d['comparison']['pixel_error']
assert pe['letterbox_match'] is True and pe['border_max_diff'] == 0 and pe['mae'] < 2.0"; then
        echo "[PASS] edgeflow bench preprocess 1920x1080->640x640 RGA vs CPU validated"
    else
        echo "[FAIL] edgeflow bench preprocess 1920x1080->640x640 validation failed" >&2
        failures=$((failures + 1))
    fi

    if [ -r /dev/dma_heap/system ] && [ -w /dev/dma_heap/system ]; then
        write_cfg "$tmp_dir/prep_dma_nv12.yaml" <<'EOF'
version: 1
preprocess:
  resize: letterbox
  src:
    width: 1280
    height: 720
    format: nv12
    memory: dmabuf
  dst:
    width: 640
    height: 640
    format: rgb888
bench:
  target: preprocess
  backends: both
  warmup: 2
  runs: 5
EOF
        prep_dma_json=$("$EDGEFLOW" bench -c "$tmp_dir/prep_dma_nv12.yaml")
        if printf '%s' "$prep_dma_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert d['options']['src_format'] == 'NV12' and d['options']['src_memory'] == 'dmabuf'
assert d['results']['rga']['rga_runs'] == 5 and d['results']['rga']['cpu_fallbacks'] == 0
assert d['results']['rga']['process']['delta']['open_fds_delta'] == 0"; then
            echo "[PASS] edgeflow bench preprocess DMA-BUF NV12 validated"
        else
            echo "[FAIL] edgeflow bench preprocess DMA-BUF NV12 validation failed" >&2
            failures=$((failures + 1))
        fi
    fi
fi

default_model="/usr/share/model/RK3576/mobilenet_v1.rknn"
dog_jpg="/usr/share/model/dog_224x224.jpg"
if [ "$rknn_enabled" -eq 1 ] && [ -r "$default_model" ] && [ -r "$dog_jpg" ] && [ -r /dev/dri/renderD129 ] && [ -w /dev/dri/renderD129 ]; then
    write_cfg "$tmp_dir/infer_mobile.yaml" <<EOF
version: 1
model:
  path: "$default_model"
infer:
  input: "$dog_jpg"
EOF
    cls_out=$("$EDGEFLOW" infer -c "$tmp_dir/infer_mobile.yaml")
    if echo "$cls_out" | grep -q "^---- Top5 ----$" && echo "$cls_out" | grep -q "^Model SHA-256: (skipped)$"; then
        echo "[PASS] edgeflow infer mobilenet_v1 classify mode validated"
    else
        echo "[FAIL] edgeflow infer mobilenet_v1 check failed" >&2
        failures=$((failures + 1))
    fi

    if [ "$rga_enabled" -eq 1 ] && [ -r /dev/rga ] && [ -w /dev/rga ] && [ -r /dev/dma_heap/system ] && [ -w /dev/dma_heap/system ]; then
        write_cfg "$tmp_dir/infer_mobile_dma.yaml" <<EOF
version: 1
model:
  path: "$default_model"
  output_mode: native
  zero_copy: true
infer:
  input: "$dog_jpg"
  runs: 2
EOF
        cls_dma_out=$("$EDGEFLOW" infer -c "$tmp_dir/infer_mobile_dma.yaml")
        if echo "$cls_dma_out" | grep -q "^RKNN input: DMA-BUF, bindings=1, output\[0\]=Float16$" && echo "$cls_dma_out" | grep -q "0\.935059 - 156"; then
            echo "[PASS] edgeflow infer mobilenet_v1 zero_copy native validated"
        else
            echo "[FAIL] edgeflow infer mobilenet_v1 zero_copy native failed" >&2
            echo "$cls_dma_out" >&2
            failures=$((failures + 1))
        fi
    fi

    if command -v python3 >/dev/null 2>&1; then
        write_cfg "$tmp_dir/bench_rknn_mobile.yaml" <<EOF
version: 1
model:
  path: "$default_model"
bench:
  target: rknn
  input: "$dog_jpg"
  warmup: 1
  runs: 2
EOF
        bench_json=$("$EDGEFLOW" bench -c "$tmp_dir/bench_rknn_mobile.yaml")
        if printf '%s' "$bench_json" | python3 -c "import json, sys; d = json.load(sys.stdin); h = d['options']['model_sha256']; assert len(h) == 64 and 'cpu_usage_pct' in d['process']['delta']"; then
            echo "[PASS] edgeflow bench rknn YAML JSON validated"
        else
            echo "[FAIL] edgeflow bench rknn YAML JSON validation failed" >&2
            failures=$((failures + 1))
        fi
    fi
fi

yolo_model="$repo_root/models/yolov8n.rknn"
bus_jpg="$repo_root/models/bus.jpg"
if [ "$rknn_enabled" -eq 1 ] && [ -r "$yolo_model" ] && [ -r "$bus_jpg" ] && [ -r /dev/dri/renderD129 ] && [ -w /dev/dri/renderD129 ]; then
    write_cfg "$tmp_dir/infer_yolo.yaml" <<EOF
version: 1
model:
  path: "$yolo_model"
  output_mode: native
postprocess:
  task: detect
  conf_threshold: 0.25
  iou_threshold: 0.45
infer:
  input: "$bus_jpg"
  runs: 2
EOF
    yolo_out=$("$EDGEFLOW" infer -c "$tmp_dir/infer_yolo.yaml")
    if echo "$yolo_out" | grep -q "^RKNN input: Host, bindings=0, output\[0\]=Int8$" &&
       echo "$yolo_out" | grep -q "^---- Detections (5) ----$" &&
       echo "$yolo_out" | grep -q " - bus (id=5) \["; then
        echo "[PASS] edgeflow infer yolov8n native detection validated"
    else
        echo "[FAIL] edgeflow infer yolov8n native detection failed" >&2
        echo "$yolo_out" >&2
        failures=$((failures + 1))
    fi

    write_cfg "$tmp_dir/infer_yolo_bad_task.yaml" <<EOF
version: 1
model:
  path: "$yolo_model"
postprocess:
  task: classify
infer:
  input: "$bus_jpg"
EOF
    check_exit 1 infer -c "$tmp_dir/infer_yolo_bad_task.yaml"

    if [ "$rga_enabled" -eq 1 ] && [ -r /dev/rga ] && [ -w /dev/rga ] && [ -r /dev/dma_heap/system ] && [ -w /dev/dma_heap/system ] && command -v python3 >/dev/null 2>&1; then
        write_cfg "$tmp_dir/sched_rknn.yaml" <<EOF
version: 1
model:
  path: "$yolo_model"
  backend: rknn
  output_mode: native
  zero_copy: true
  bind_native_outputs: true
preprocess:
  backend: rga
  src:
    width: 1920
    height: 1080
    format: nv12
    memory: dmabuf
scheduler:
  npu_mode: dual_core
  queue_size: 16
bench:
  target: scheduler
  streams: 2
  inflight: 4
  warmup: 4
  requests: 12
EOF
        sched_rknn_json=$("$EDGEFLOW" bench -c "$tmp_dir/sched_rknn.yaml")
        if printf '%s' "$sched_rknn_json" | python3 -c "import json, sys
d = json.load(sys.stdin)
assert d['environment']['rknn_sdk_version'] and d['environment']['rknn_driver_version']
c = d['results']['counts']
assert c['submitted'] == 12 and c['completed'] == 12 and c['conservation_ok'] is True
bp = d['results']['backend_profile']
assert bp['bound_outputs_enabled'] is True and bp['dma_bindings_total'] == 2 and bp['rga_fallbacks_total'] == 0
assert d['process']['delta']['open_fds_delta'] == 0"; then
            echo "[PASS] edgeflow bench scheduler RKNN dual_core YAML JSON validated"
        else
            echo "[FAIL] edgeflow bench scheduler RKNN dual_core YAML failed" >&2
            echo "$sched_rknn_json" >&2
            failures=$((failures + 1))
        fi

        # 跨分辨率 1280x720 + 奇数宽 641x640 回退与严格拒绝
        if python3 -c "import gi; gi.require_version('GdkPixbuf', '2.0'); from gi.repository import GdkPixbuf" >/dev/null 2>&1; then
            wide_jpg="$tmp_dir/bus_1280x720.jpg"
            odd_jpg="$tmp_dir/bus_641x640.jpg"
            python3 - "$bus_jpg" "$wide_jpg" "$odd_jpg" <<'PY'
import sys, gi
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GdkPixbuf
bus = GdkPixbuf.Pixbuf.new_from_file(sys.argv[1])
canvas = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 1280, 720)
canvas.fill(0x202020ff)
bus.copy_area(0, 0, 640, 640, canvas, 320, 40)
canvas.savev(sys.argv[2], "jpeg", ["quality"], ["95"])
odd = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 641, 640)
odd.fill(0x202020ff)
bus.copy_area(0, 0, 640, 640, odd, 0, 0)
odd.savev(sys.argv[3], "jpeg", ["quality"], ["95"])
PY
            write_cfg "$tmp_dir/infer_wide.yaml" <<EOF
version: 1
model:
  path: "$yolo_model"
infer:
  input: "$wide_jpg"
EOF
            wide_out=$("$EDGEFLOW" infer -c "$tmp_dir/infer_wide.yaml")
            if echo "$wide_out" | grep -q "(rga, letterbox 1280x720 -> 640x640)" && echo "$wide_out" | grep -q " - bus (id=5) \["; then
                echo "[PASS] edgeflow infer 1280x720 RGA letterbox validated"
            else
                echo "[FAIL] edgeflow infer 1280x720 RGA letterbox failed" >&2
                failures=$((failures + 1))
            fi

            write_cfg "$tmp_dir/infer_odd_rga.yaml" <<EOF
version: 1
model:
  path: "$yolo_model"
preprocess:
  backend: rga
infer:
  input: "$odd_jpg"
EOF
            check_exit 1 infer -c "$tmp_dir/infer_odd_rga.yaml"

            write_cfg "$tmp_dir/infer_odd_auto.yaml" <<EOF
version: 1
model:
  path: "$yolo_model"
preprocess:
  backend: auto
infer:
  input: "$odd_jpg"
EOF
            odd_out=$("$EDGEFLOW" infer -c "$tmp_dir/infer_odd_auto.yaml")
            if echo "$odd_out" | grep -q "(cpu \[rga fallback\], letterbox 641x640 -> 640x640)" && echo "$odd_out" | grep -q " - bus (id=5) \["; then
                echo "[PASS] edgeflow infer unaligned 641x640 auto fallback validated"
            else
                echo "[FAIL] edgeflow infer unaligned 641x640 auto fallback failed" >&2
                failures=$((failures + 1))
            fi
        fi
    fi
fi

# 7. 汇总测试结果
if [ "$failures" -eq 0 ]; then
    echo "[PASS] all CLI integration tests passed"
    exit 0
fi

echo "[FAIL] $failures CLI integration test(s) failed" >&2
exit 1
