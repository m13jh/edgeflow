#!/usr/bin/env python3
"""Draw EdgeFlow YOLOv8 detection boxes onto an image.

Supports two workflows:
1. Pipe mode (reads `edgeflow infer` stdout from stdin):
   ./build/release/edgeflow infer -c ./configs/infer_yolov8n.yaml \
     | python3 ./scripts/draw_detections.py --input ./models/bus.jpg --output ./models/bus_det.jpg

2. One-shot mode (invokes `edgeflow infer -c <yaml>` automatically):
   python3 ./scripts/draw_detections.py \
     --config ./configs/infer_yolov8n.yaml --input ./models/bus.jpg --output ./models/bus_det.jpg
   # Or specify --model directly (auto-generates a temporary YAML config):
   python3 ./scripts/draw_detections.py \
     --model ./models/yolov8n.rknn --input ./models/bus.jpg --output ./models/bus_det.jpg

Headless-safe: uses system Cairo + GdkPixbuf (zero X11/Wayland requirement) and
falls back to Pillow (PIL) when available.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple


DETECTION_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*-\s*(.+?)\s*\(id=(\d+)\)\s*"
    r"\[\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*"
    r"(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*\]\s*$"
)

# High-contrast RGB color palette (0..255) for distinct COCO classes
PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (255, 56, 56),
    (255, 157, 151),
    (255, 112, 31),
    (255, 178, 29),
    (207, 210, 49),
    (72, 249, 10),
    (146, 204, 23),
    (61, 219, 134),
    (26, 147, 52),
    (0, 212, 187),
    (44, 153, 168),
    (0, 194, 255),
    (52, 69, 147),
    (100, 115, 255),
    (0, 24, 236),
    (132, 56, 255),
    (82, 0, 133),
    (203, 56, 255),
    (255, 149, 200),
    (255, 55, 199),
)


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


def color_for_class(class_id: int) -> Tuple[int, int, int]:
    return PALETTE[class_id % len(PALETTE)]


def parse_detections(text: str) -> List[Detection]:
    detections: List[Detection] = []
    for line in text.splitlines():
        match = DETECTION_RE.match(line)
        if not match:
            continue
        score = float(match.group(1))
        label = match.group(2).strip()
        class_id = int(match.group(3))
        x1, y1, x2, y2 = (float(match.group(i)) for i in range(4, 8))
        detections.append(Detection(class_id, label, score, x1, y1, x2, y2))
    return detections


def _pixbuf_to_cairo_bgra(pixbuf) -> Tuple[bytearray, int, int]:
    width = pixbuf.get_width()
    height = pixbuf.get_height()
    n_channels = pixbuf.get_n_channels()
    rowstride = pixbuf.get_rowstride()
    raw = memoryview(pixbuf.get_pixels())
    if n_channels not in (3, 4):
        raise RuntimeError(f"Unsupported image channel count: {n_channels}")

    if rowstride == width * n_channels:
        buf = bytearray(width * height * 4)
        buf[0::4] = raw[2::n_channels]
        buf[1::4] = raw[1::n_channels]
        buf[2::4] = raw[0::n_channels]
        if n_channels == 4:
            buf[3::4] = raw[3::4]
        else:
            buf[3::4] = b"\xff" * (width * height)
        return buf, width, height

    buf = bytearray(width * height * 4)
    opaque_row = b"\xff" * width
    for y in range(height):
        src = raw[y * rowstride : y * rowstride + width * n_channels]
        dst_off = y * width * 4
        dst_end = dst_off + width * 4
        buf[dst_off + 0 : dst_end : 4] = src[2::n_channels]
        buf[dst_off + 1 : dst_end : 4] = src[1::n_channels]
        buf[dst_off + 2 : dst_end : 4] = src[0::n_channels]
        if n_channels == 4:
            buf[dst_off + 3 : dst_end : 4] = src[3::4]
        else:
            buf[dst_off + 3 : dst_end : 4] = opaque_row
    return buf, width, height


def draw_with_cairo(
    input_path: Path,
    output_path: Path,
    detections: Sequence[Detection],
    line_width: float,
    font_size: float,
) -> None:
    import cairo
    import gi

    gi.require_version("GdkPixbuf", "2.0")
    from gi.repository import GdkPixbuf

    pixbuf = GdkPixbuf.Pixbuf.new_from_file(str(input_path))
    buf, width, height = _pixbuf_to_cairo_bgra(pixbuf)
    surface = cairo.ImageSurface.create_for_data(
        buf, cairo.FORMAT_ARGB32, width, height, width * 4
    )
    ctx = cairo.Context(surface)
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(font_size)

    for det in detections:
        r, g, b = (c / 255.0 for c in color_for_class(det.class_id))
        x1 = max(0.0, min(float(width), det.x1))
        y1 = max(0.0, min(float(height), det.y1))
        x2 = max(0.0, min(float(width), det.x2))
        y2 = max(0.0, min(float(height), det.y2))
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)

        # Bounding box
        ctx.set_source_rgb(r, g, b)
        ctx.set_line_width(line_width)
        ctx.rectangle(x1, y1, box_w, box_h)
        ctx.stroke()

        # Label background
        text = f"{det.label} {det.score:.2f}"
        extents = ctx.text_extents(text)
        pad_x = 4.0
        pad_y = 3.0
        tag_w = extents.width + pad_x * 2.0
        tag_h = extents.height + pad_y * 2.0

        tag_x = min(max(0.0, x1), max(0.0, width - tag_w))
        tag_y = y1 - tag_h
        if tag_y < 0.0:
            tag_y = min(max(0.0, y1), max(0.0, height - tag_h))

        ctx.set_source_rgba(r, g, b, 0.88)
        ctx.rectangle(tag_x, tag_y, tag_w, tag_h)
        ctx.fill()

        # Label text (choose black or white for contrast)
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        if luminance > 0.65:
            ctx.set_source_rgb(0.0, 0.0, 0.0)
        else:
            ctx.set_source_rgb(1.0, 1.0, 1.0)
        ctx.move_to(tag_x + pad_x - extents.x_bearing, tag_y + pad_y - extents.y_bearing)
        ctx.show_text(text)

    surface.flush()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".png":
        surface.write_to_png(str(output_path))
    elif suffix in (".jpg", ".jpeg"):
        rgb = bytearray(width * height * 3)
        rgb[0::3] = buf[2::4]
        rgb[1::3] = buf[1::4]
        rgb[2::3] = buf[0::4]
        out_pixbuf = GdkPixbuf.Pixbuf.new_from_data(
            bytes(rgb),
            GdkPixbuf.Colorspace.RGB,
            False,
            8,
            width,
            height,
            width * 3,
        )
        out_pixbuf.savev(str(output_path), "jpeg", ["quality"], ["95"])
    else:
        raise ValueError(f"Unsupported output extension '{suffix}' (use .png or .jpg)")


def draw_with_pillow(
    input_path: Path,
    output_path: Path,
    detections: Sequence[Detection],
    line_width: float,
    font_size: float,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(input_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    width, height = img.size
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", int(round(font_size)))
    except OSError:
        font = ImageFont.load_default()

    stroke_w = max(1, int(round(line_width)))
    for det in detections:
        rgb = color_for_class(det.class_id)
        x1 = max(0.0, min(float(width), det.x1))
        y1 = max(0.0, min(float(height), det.y1))
        x2 = max(0.0, min(float(width), det.x2))
        y2 = max(0.0, min(float(height), det.y2))
        draw.rectangle([x1, y1, x2, y2], outline=rgb, width=stroke_w)

        text = f"{det.label} {det.score:.2f}"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        pad_x, pad_y = 4, 3
        tag_w = text_w + pad_x * 2
        tag_h = text_h + pad_y * 2
        tag_x = min(max(0.0, x1), max(0.0, width - tag_w))
        tag_y = y1 - tag_h
        if tag_y < 0.0:
            tag_y = min(max(0.0, y1), max(0.0, height - tag_h))
        draw.rectangle([tag_x, tag_y, tag_x + tag_w, tag_y + tag_h], fill=rgb)
        luminance = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0
        text_color = (0, 0, 0) if luminance > 0.65 else (255, 255, 255)
        draw.text((tag_x + pad_x - bbox[0], tag_y + pad_y - bbox[1]), text, fill=text_color, font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def draw_detections(
    input_path: Path,
    output_path: Path,
    detections: Sequence[Detection],
    line_width: float,
    font_size: float,
) -> str:
    try:
        draw_with_cairo(input_path, output_path, detections, line_width, font_size)
        return "cairo+gdkpixbuf"
    except ImportError:
        pass
    try:
        draw_with_pillow(input_path, output_path, detections, line_width, font_size)
        return "pillow"
    except ImportError as exc:
        raise RuntimeError(
            "No supported Python drawing backend found; install python3-cairo + gir1.2-gdkpixbuf-2.0 or python3-pil"
        ) from exc


def run_edgeflow_infer(args: argparse.Namespace) -> str:
    edgeflow_bin = Path(args.edgeflow)
    if not edgeflow_bin.is_file() or not os.access(edgeflow_bin, os.X_OK):
        raise FileNotFoundError(f"edgeflow binary not executable: {edgeflow_bin}")

    if args.config:
        cmd = [str(edgeflow_bin), "infer", "-c", str(args.config)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    else:
        # 仅传入 --model 时生成临时 YAML 配置文件驱动 edgeflow infer
        lines = [
            "version: 1",
            "model:",
            f"  path: {json.dumps(str(args.model))}",
            "preprocess:",
            f"  backend: {args.preprocess or 'auto'}",
            f"  resize: {args.resize or 'auto'}",
            "postprocess:",
            "  task: detect",
        ]
        if args.conf_thres is not None:
            lines.append(f"  conf_threshold: {args.conf_thres}")
        if args.iou_thres is not None:
            lines.append(f"  iou_threshold: {args.iou_thres}")
        lines.extend([
            "infer:",
            f"  input: {json.dumps(str(args.input))}",
        ])
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tmp:
            tmp.write("\n".join(lines) + "\n")
            tmp_path = tmp.name
        try:
            cmd = [str(edgeflow_bin), "infer", "-c", tmp_path]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"edgeflow infer exited with code {proc.returncode}")
    return proc.stdout


def build_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parent.parent
    default_bin = repo_root / "build" / "release" / "edgeflow"

    parser = argparse.ArgumentParser(
        description="Draw EdgeFlow YOLOv8 detection boxes back onto an image."
    )
    parser.add_argument("--input", required=True, help="Input image path (e.g. ./models/bus.jpg)")
    parser.add_argument("--output", required=True, help="Output image path (.png or .jpg)")
    parser.add_argument(
        "--config",
        help="Optional EdgeFlow YAML config passed to `edgeflow infer -c`",
    )
    parser.add_argument(
        "--model",
        help="Optional RKNN model path; generates a temporary YAML config and runs `edgeflow infer`",
    )
    parser.add_argument(
        "--edgeflow",
        default=str(default_bin),
        help=f"Path to edgeflow CLI binary (default: {default_bin})",
    )
    parser.add_argument(
        "--preprocess",
        choices=("auto", "rga", "cpu"),
        help="Optional --preprocess backend passed to edgeflow infer",
    )
    parser.add_argument(
        "--resize",
        choices=("auto", "stretch", "letterbox"),
        help="Optional --resize mode passed to edgeflow infer",
    )
    parser.add_argument("--conf-thres", type=float, help="Optional --conf-thres passed to edgeflow infer")
    parser.add_argument("--iou-thres", type=float, help="Optional --iou-thres passed to edgeflow infer")
    parser.add_argument(
        "--detections-file",
        help="Optional text file containing saved `edgeflow infer` output (otherwise reads stdin)",
    )
    parser.add_argument("--line-width", type=float, default=2.5, help="Bounding box stroke width (default: 2.5)")
    parser.add_argument("--font-size", type=float, default=14.0, help="Label font size in px (default: 14.0)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_file():
        sys.stderr.write(f"draw_detections: input image not found: {input_path}\n")
        return 1

    try:
        if args.config or args.model:
            raw_text = run_edgeflow_infer(args)
        elif args.detections_file:
            raw_text = Path(args.detections_file).read_text(encoding="utf-8")
        else:
            if sys.stdin.isatty():
                sys.stderr.write(
                    "draw_detections: no stdin piped; pipe `edgeflow infer` output or pass --model <rknn>\n"
                )
                return 2
            raw_text = sys.stdin.read()

        detections = parse_detections(raw_text)
        backend = draw_detections(input_path, output_path, detections, args.line_width, args.font_size)
    except Exception as exc:
        sys.stderr.write(f"draw_detections: {exc}\n")
        return 1

    print(f"Saved {output_path} with {len(detections)} detection(s) [backend={backend}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
