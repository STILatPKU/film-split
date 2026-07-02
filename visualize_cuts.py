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
    _compute_perframe_trim_bounds,
    _compute_uniform_trim,
    auto_detect_num_frames,
    read_tiff,
    _add_shared_args,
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
                         num_frames: int = 0,
                         trim_boxes: list | None = None) -> np.ndarray:
    """画出每张照片的黑边裁切框位置，返回可视化图 (BGR uint8)。"""
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY) if strip.ndim == 3 else strip
    gray8 = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    vis = cv2.cvtColor(gray8, cv2.COLOR_GRAY2BGR)

    num = len(boundaries) - 1
    if trim_boxes is None:
        raw_crops = [strip[:, boundaries[i]:boundaries[i+1]].copy()
                     for i in range(num)]
        if trim_mode == "uniform" and num > 1:
            trim_boxes = _compute_uniform_trim(raw_crops, pad=0)
        else:
            trim_boxes = _compute_perframe_trim_bounds(raw_crops, pad=0)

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

    # 创建剖面图：保持与原胶片段相同的宽高比
    # 限制最大宽高，避免输出图过大
    aspect = n / h_strip if h_strip > 0 else 1.0
    MAX_PROF_W = 2000
    prof_h = min(200, h_strip)
    prof_w = min(int(round(prof_h * aspect)), MAX_PROF_W)
    if prof_w < 400:
        prof_w = 400  # 保证至少能看清
    prof_img = np.ones((prof_h, prof_w, 3), dtype=np.uint8) * 255

    # 画 profile 曲线
    for x in range(n - 1):
        y1 = prof_h - 1 - int(float(p_norm[x].item()) / 255.0 * (prof_h - 20))
        y2 = prof_h - 1 - int(float(p_norm[x + 1].item()) / 255.0 * (prof_h - 20))
        x1_p = int(x / n * (prof_w - 1))
        x2_p = int((x + 1) / n * (prof_w - 1))
        cv2.line(prof_img, (x1_p, y1), (x2_p, y2), (80, 80, 80), 1)

    # 画切割线
    for i, b in enumerate(boundaries):
        bx = int(b / n * (prof_w - 1))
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
        strips = find_film_strips(img, debug=False, no_warp=args.no_warp)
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
        boundaries, period = detect_frame_boundaries(strip_trimmed, num_cols,
                                                      cut_period=args.cut)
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

        # ── 计算裁切框并输出各帧内容位置 ──
        raw_crops = [strip_trimmed[:, boundaries[i]:boundaries[i+1]].copy()
                     for i in range(num_cols)]
        phys_cut_left = (boundaries[0] == 0)
        phys_cut_right = (boundaries[-1] == strip_trimmed.shape[1])
        if args.trim_mode == "uniform" and num_cols > 1:
            trim_boxes = _compute_uniform_trim(raw_crops, pad=0,
                                               phys_cut_left=phys_cut_left,
                                               phys_cut_right=phys_cut_right)
        else:
            trim_boxes = _compute_perframe_trim_bounds(raw_crops, pad=0,
                                                       phys_cut_left=phys_cut_left,
                                                       phys_cut_right=phys_cut_right)

        print(f"     裁切模式: {args.trim_mode}  裁切框 (x0,y0,x1,y1):")
        for fi, (bx0, by0, bx1, by1) in enumerate(trim_boxes):
            rw, rh = raw_crops[fi].shape[1], raw_crops[fi].shape[0]
            cw, ch = bx1 - bx0, by1 - by0
            lm, rm, tm, bm = bx0, rw - bx1, by0, rh - by1
            print(f"       帧{fi+1}: ({bx0},{by0},{bx1},{by1})  {cw}×{ch}  L{lm} R{rm} T{tm} B{bm}")

        # ── 保存黑边裁切可视化 ──
        trim_vis = visualize_trim_boxes(strip_trimmed, boundaries,
                                        trim_mode=args.trim_mode,
                                        scale=vis_scale,
                                        num_frames=num_cols,
                                        trim_boxes=trim_boxes)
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
    _add_shared_args(parser)
    parser.add_argument("--scale", type=float, default=None,
                        help="可视化缩放比例 (默认: 自动缩小到 3000px 最长边)")
    parser.add_argument("--profile", action="store_true",
                        help="同时输出暗像素剖面图")
    parser.add_argument("--output-dir", "-o", default="debug_visualize",
                        help="输出目录 (默认: debug_visualize)")
    args = parser.parse_args()
    args.trim_mode = args.trim  # 共用 _add_shared_args 的 --trim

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
