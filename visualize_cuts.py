#!/usr/bin/env python3
"""
visualize_cuts.py — 可视化胶卷照片的切割点和黑框裁切位置。

用法:
  python visualize_cuts.py 图像001.tif                     # 默认参数
  python visualize_cuts.py 图像001.tif --cols 6            # 指定画幅数
  python visualize_cuts.py 图像001.tif --scale 0.5         # 缩放比例
  python visualize_cuts.py 图像002.tif 图像003.tif         # 批量处理

输出:
  debug_preview_{文件名}.png  — 整条胶卷的切割线位置
  debug_trim_{文件名}.png     — 单张照片的黑边裁切位置
  控制台输出切割坐标、周期等数据
"""

import os
import sys
import argparse
import numpy as np
import cv2
import tifffile

# 从 split_film.py 导入核心算法
from split_film import (
    find_film_strips,
    strip_white_margins,
    detect_frame_boundaries,
    trim_black_border,
    _compute_uniform_trim,
    auto_detect_num_frames,
    read_tiff,
)

# ── 颜色常量 (BGR) ──
COLOR_CUT = (0, 0, 255)          # 红 — 切割线
COLOR_TRIM = (0, 255, 0)         # 绿 — 黑边裁切框
COLOR_FRAME_NUM = (255, 200, 0)  # 青 — 编号
COLOR_PROFILE = (200, 200, 200)  # 浅灰 — 暗像素剖面


def _downscale(img: np.ndarray, scale: float) -> np.ndarray:
    """等比例缩小图像。"""
    h, w = img.shape[:2]
    nh, nw = int(h * scale), int(w * scale)
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def visualize_strip_cuts(strip: np.ndarray, boundaries: list[int],
                         period: int, scale: float = 1.0,
                         num_frames: int = 0) -> np.ndarray:
    """在胶卷条带状图上画出切割线和编号，返回可视化图 (BGR uint8)。"""
    if strip.ndim == 3 and strip.shape[2] >= 3:
        # 转灰度再做伪彩色底
        gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    else:
        gray = strip.copy()

    # 归一化到 0-255 并转 BGR 伪彩色（方便画彩色线）
    gray8 = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    vis = cv2.cvtColor(gray8, cv2.COLOR_GRAY2BGR)

    # 如果需要缩放
    if scale != 1.0:
        vis = _downscale(vis, scale)
        bound_scaled = [int(b * scale) for b in boundaries]
    else:
        bound_scaled = list(boundaries)

    h_vis = vis.shape[0]

    # ── 画切割线 ──
    for i, x in enumerate(bound_scaled):
        cv2.line(vis, (x, 0), (x, h_vis - 1), COLOR_CUT, 2)
        # 标注编号
        if i < len(bound_scaled) - 1:
            label = str(i + 1)
            cx = (x + bound_scaled[i + 1]) // 2
            cv2.putText(vis, label, (cx - 10, h_vis - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_FRAME_NUM, 2)

    # ── 画周期标注 ──
    if period > 0:
        label = f"Period={period}px" if scale == 1.0 else f"Period≈{int(period*scale)}px"
        cv2.putText(vis, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_CUT, 2)

    return vis


def visualize_trim_boxes(strip: np.ndarray, boundaries: list[int],
                         trim_mode: str = "per-frame",
                         scale: float = 1.0,
                         num_frames: int = 0) -> np.ndarray:
    """画出每张照片的黑边裁切框位置，返回可视化图 (BGR uint8)。"""
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY) if strip.ndim == 3 else strip
    gray8 = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    vis = cv2.cvtColor(gray8, cv2.COLOR_GRAY2BGR)

    num = len(boundaries) - 1
    raw_crops = [strip[:, boundaries[i]:boundaries[i+1]].copy()
                 for i in range(num)]

    if trim_mode == "uniform" and num > 1:
        ux0, uy0, ux1, uy1 = _compute_uniform_trim(raw_crops)
        # 将统一裁切框映射到 strip 坐标系
        # （注意：uniform trim 返回的是 crop 内坐标，而 crops 对齐 top）
        trim_boxes = [(ux0, uy0, ux1, uy1) for _ in range(num)]
    else:
        trim_boxes = []
        for crop in raw_crops:
            hc, wc = crop.shape[:2]
            # 模拟 trim_black_border 的裁切逻辑
            g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
            g8 = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            mask = ((g8 > 10) & (g8 < 245)).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                    cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                x, y, wc2, hc2 = cv2.boundingRect(cnt)
                if wc2 >= wc * 0.3 and hc2 >= hc * 0.3:
                    x0 = max(0, x - 6)
                    y0 = max(0, y - 6)
                    x1 = min(wc, x + wc2 + 6)
                    y1 = min(hc, y + hc2 + 6)
                    trim_boxes.append((x0, y0, x1, y1))
                else:
                    trim_boxes.append((0, 0, wc, hc))
            else:
                trim_boxes.append((0, 0, wc, hc))

    if scale != 1.0:
        vis = _downscale(vis, scale)

    h_vis, w_vis = vis.shape[:2]

    # 画 trim box（注意不同 crop 的 box 要加上 x 偏移）
    for i, (bx0, by0, bx1, by1) in enumerate(trim_boxes):
        if scale != 1.0:
            x0 = int((boundaries[i] + bx0) * scale)
            y0 = int(by0 * scale)
            x1 = int((boundaries[i] + bx1) * scale)
            y1 = int(by1 * scale)
        else:
            x0 = boundaries[i] + bx0
            y0 = by0
            x1 = boundaries[i] + bx1
            y1 = by1
        x0 = max(0, min(w_vis - 1, x0))
        y0 = max(0, min(h_vis - 1, y0))
        x1 = max(0, min(w_vis - 1, x1))
        y1 = max(0, min(h_vis - 1, y1))
        cv2.rectangle(vis, (x0, y0), (x1, y1), COLOR_TRIM, 2)
        label = f"Frame {i+1}"
        cv2.putText(vis, label, (x0 + 4, y0 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TRIM, 2)

    # 图例
    legend_y = 30
    cv2.putText(vis, f"Trim mode: {trim_mode}", (10, legend_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TRIM, 2)

    return vis


def visualize_dark_profile(strip: np.ndarray, boundaries: list[int],
                           num_frames: int = 0) -> np.ndarray:
    """画出暗像素剖面图和切割点位置，返回灰度图 (BGR uint8)。"""
    from split_film import _dark_column_profile

    profile = _dark_column_profile(strip)
    h_strip = strip.shape[0]

    # 归一化 profile 到 0-255
    p_norm = cv2.normalize(profile, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    n = len(p_norm)

    # 创建剖面图：宽 = profile 长度，高 = 200px
    prof_h = 200
    prof_img = np.ones((prof_h, max(n, 800), 3), dtype=np.uint8) * 255

    # 画 profile 曲线
    for x in range(n - 1):
        y1 = prof_h - 1 - int(float(p_norm[x]) / 255.0 * (prof_h - 20))
        y2 = prof_h - 1 - int(float(p_norm[x + 1]) / 255.0 * (prof_h - 20))
        x1_p = int(x / n * (prof_img.shape[1] - 1))
        x2_p = int((x + 1) / n * (prof_img.shape[1] - 1))
        cv2.line(prof_img, (x1_p, y1), (x2_p, y2), (80, 80, 80), 1)

    # 画切割线
    for i, b in enumerate(boundaries):
        bx = int(b / n * (prof_img.shape[1] - 1))
        cv2.line(prof_img, (bx, 0), (bx, prof_h - 1), COLOR_CUT, 2)
        cv2.putText(prof_img, str(i), (bx - 8, prof_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_CUT, 1)

    # 标注
    cv2.putText(prof_img, "Dark pixel profile (top) + cut lines (red)",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    return prof_img


def process_and_visualize(tiff_path: str, args) -> None:
    """处理单个 TIFF 文件并输出可视化。"""
    base = os.path.splitext(os.path.basename(tiff_path))[0]
    print(f"\n{'='*60}")
    print(f"📷 处理: {base}")
    print(f"{'='*60}")

    # ── 读取并缩小 ──
    print("  ▶ 读取 TIFF (可能很慢，大文件请耐心)...")
    img = read_tiff(tiff_path)

    # 缩小系数：如果图片过大则缩小到指定最长边
    orig_h, orig_w = img.shape[:2]
    scale = args.scale
    if scale is None:
        max_dim = max(orig_h, orig_w)
        scale = min(1.0, 3000.0 / max_dim)  # 限制最长边 ~3000px
    if args.verbose:
        print(f"  ▶ 原始: {orig_w}×{orig_h}, 缩放: {scale:.3f}")

    # ── 检测胶卷条带 ──
    print("  ▶ 检测胶卷条带...")
    try:
        strips = find_film_strips(img, debug=False)
    except RuntimeError as e:
        print(f"  ❌ 错误: {e}")
        return

    if args.strips and args.strips < len(strips):
        strips = strips[:args.strips]

    print(f"  ▶ 检测到 {len(strips)} 条胶卷段")

    # 估计画幅数
    if args.cols:
        num_cols = args.cols
    else:
        num_cols = auto_detect_num_frames(strips[0])
    print(f"  ▶ 每段画幅数: {num_cols}")

    # 创建输出目录
    outdir = args.output_dir
    os.makedirs(outdir, exist_ok=True)

    for si, strip in enumerate(strips, 1):
        print(f"\n  ── 胶卷段 {si} ──")
        orig_strip_w = strip.shape[1]
        print(f"     原始: {strip.shape[1]}×{strip.shape[0]}")

        # 裁白边
        strip_trimmed = strip_white_margins(strip)
        print(f"     去白边后: {strip_trimmed.shape[1]}×{strip_trimmed.shape[0]}")

        # 检测切分边界
        boundaries, period = detect_frame_boundaries(strip_trimmed, num_cols)
        widths = [boundaries[i+1] - boundaries[i] for i in range(num_cols)]

        print(f"     周期: {period}px")
        print(f"     切割点 (X坐标): {boundaries}")
        print(f"     各帧宽度: {widths}")
        print(f"     平均宽高比: {np.mean(widths)/strip_trimmed.shape[0]:.3f}")

        # ── 保存切割线可视化 ──
        # 先缩小到合理大小再画线（加快速度）
        vis_scale = min(1.0, 2000.0 / strip_trimmed.shape[1])
        vis = visualize_strip_cuts(strip_trimmed, boundaries, period,
                                   scale=vis_scale, num_frames=num_cols)
        out_cuts = os.path.join(outdir, f"{base}_段{si}_切割线.png")
        cv2.imwrite(out_cuts, vis)
        print(f"     📄 切割线图: {out_cuts}")

        # ── 保存黑边裁切可视化 ──
        trim_vis = visualize_trim_boxes(strip_trimmed, boundaries,
                                        trim_mode=args.trim_mode,
                                        scale=vis_scale,
                                        num_frames=num_cols)
        out_trim = os.path.join(outdir, f"{base}_段{si}_裁切框.png")
        cv2.imwrite(out_trim, trim_vis)
        print(f"     📄 裁切框图: {out_trim}")

        # ── 保存暗像素剖面图 ──
        if args.profile:
            prof_vis = visualize_dark_profile(strip_trimmed, boundaries,
                                              num_frames=num_cols)
            out_prof = os.path.join(outdir, f"{base}_段{si}_剖面图.png")
            cv2.imwrite(out_prof, prof_vis)
            print(f"     📄 剖面图: {out_prof}")

    print(f"\n  ✅ 可视化完成 -> {outdir}/")


def main():
    parser = argparse.ArgumentParser(
        description="可视化胶卷照片的切割点和黑框裁切位置",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n"
               "  %(prog)s 图像001.tif\n"
               "  %(prog)s 图像001.tif --cols 6\n"
               "  %(prog)s 图像001.tif 图像002.tif\n"
               "  %(prog)s 图像001.tif --scale 0.3 --profile\n",
    )
    parser.add_argument("inputs", nargs="+", help="输入 TIFF 文件路径")
    parser.add_argument("--cols", type=int, default=None,
                        help="每段画幅数量 (默认: 自动检测)")
    parser.add_argument("--strips", type=int, default=None,
                        help="最多处理前 N 条胶卷段")
    parser.add_argument("--scale", type=float, default=None,
                        help="可视化缩放比例 (默认: 自动缩小到 3000px 最长边)")
    parser.add_argument("--trim-mode", choices=["per-frame", "uniform", "none"],
                        default="per-frame",
                        help="裁切模式 (默认: per-frame)")
    parser.add_argument("--profile", action="store_true",
                        help="同时输出暗像素剖面图")
    parser.add_argument("--output-dir", "-o", default="debug_visualize",
                        help="输出目录 (默认: debug_visualize)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="详细输出")
    args = parser.parse_args()

    for tiff_path in args.inputs:
        if not os.path.exists(tiff_path):
            print(f"⚠ 文件不存在: {tiff_path}")
            continue
        process_and_visualize(tiff_path, args)

    print(f"\n{'='*60}")
    print("全部完成！用 VS Code 打开以下 PNG 文件查看可视化结果:")
    print(f"  {os.path.abspath(args.output_dir)}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
