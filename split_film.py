#!/usr/bin/env python3
"""
split_film.py — 自动识别胶片扫描件(TIFF)中的胶卷照片，提取为单张图片。

原理：
  1. 在白色背景上找到各条胶卷段的四边形轮廓，每条独立透视矫正
  2. 裁掉条带两侧白边，利用片基黑色条带的周期分布定位切割位置
  3. 按周期裁切并保存为单张 TIFF（支持统一裁切模式）

用法：
  python split_film.py -i 图像001.tif
  python split_film.py -i 图像001.tif --trim uniform
  python split_film.py -i 图像001.tif --trim none

裁切模式：
  per-frame  逐帧独立裁黑边（默认）
  uniform    同段统一裁切（推荐，保证同一段尺寸一致）
  none       不裁切，保留原始裁切区域

输出：
  {outdir}/{文件名}/{文件名}-01.tif
  {outdir}/{文件名}/{文件名}-02.tif
  ...

注意：
  - 首末张照片可能缺少片基黑边（扫描切割导致），边缘亮部豁免
  - 同一胶卷段内照片宽度由周期决定，高度一致
"""

import os
import argparse
import numpy as np
import cv2
import tifffile

# ════════════════════════════════════════════════════════════════
#  全局常量
# ════════════════════════════════════════════════════════════════

# 胶片条带检测
STRIP_MIN_AREA_RATIO = 0.05      # 轮毂面积/全图面积最小比
STRIP_MIN_ASPECT = 3.0           # 条带细长比下限
CONTOUR_APPROX_EPS = 0.02        # 多边形逼近精度
DOWNCALE_MAX_DIM = 2000          # 缩小检测的最大边长

# 白边裁切
WHITE_THRESHOLD = 245            # 8-bit 白边截止值
MARGIN_PAD = 15                  # 裁边保留余量

# 暗像素剖面
PROFILE_BAND = (0.20, 0.80)      # 分析区域(y向)
DARK_PERCENTILE = 25             # 暗像素分位阈值

# 自相关周期估计
PERIOD_SEARCH_RANGE = (0.6, 1.5) # 候选周期搜索范围(相对期望)
PERIOD_SEARCH_FRAC = 0.03        # 精细搜索半径(相对周期)
TOP_PEAK_COUNT = 15              # 自相关峰值候选数
AUTOCORR_SIGMA_FRAC = 0.03       # 平滑核相对大小

# 画幅评分
CV_PENALTY_WEIGHT = 3.0          # 宽度不一致惩罚权重

# 切点锁定
SNAP_HALF_FRAC = 0.08            # 黑带锁定搜索窗口(相对周期)

# 黑边裁切
TRIM_PAD = 6                     # 裁切保留余量
TRIM_THRESH = 10                 # 内容/黑边区分阈值
TRIM_MIN_SIZE = 0.3              # 最小内容占比

# 画幅数自动检测
NUM_FRAME_RANGE = (2, 15)        # 合理画幅数范围
AUTO_SAMPLE_COUNT = 200          # 候选均匀采样数
AUTO_TOP_PEAKS = 20              # 自相关峰值选入数
BRIGHT_RATIO_THR = 0.6           # 亮度惩罚触发阈值
BRIGHT_PENALTY_COEFF = 8.0       # 亮度惩罚系数
AR_HINT_START = 2.0              # 宽高比提示起始值
AR_HINT_COEFF = 1.0              # 宽高比提示斜率
AR_STRONG_START = 2.8            # 宽高比强惩罚起始
AR_STRONG_COEFF = 7.0            # 宽高比强惩罚斜率

# 边缘检查
EDGE_THR_FRAC = 0.5              # 边缘亮度阈值(相对95分位)

# ════════════════════════════════════════════════════════════════
#  图像 I/O
# ════════════════════════════════════════════════════════════════


def read_tiff(path: str) -> np.ndarray:
    """读取 TIFF，返回 uint16 ndarray (H,W) 或 (H,W,3)。"""
    img = tifffile.imread(path)
    if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[2] not in (3, 4):
        img = np.moveaxis(img, 0, -1)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    return np.ascontiguousarray(img)


def save_tiff(path: str, img: np.ndarray) -> None:
    """无损保存 TIFF (deflate 压缩)。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    photometric = "rgb" if (img.ndim == 3 and img.shape[2] == 3) else "minisblack"
    tifffile.imwrite(path, img, compression="deflate", photometric=photometric)


def strip_white_margins(strip: np.ndarray, margin: int = MARGIN_PAD
                         ) -> np.ndarray:
    """裁掉胶卷条带两侧的纯白扫描背景，保留胶片内容+黑边。

    用 16-bit 原始亮度检测白边：白底的 16-bit 值远高于胶片内容。
    取条带中间高度区域，统计每列亮度 > 全图均值 80% 的比例，
    找到左/右两侧最靠内的白边位置。
    """
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY) if strip.ndim == 3 else strip
    gray_f = gray.astype(np.float32)
    h, w = gray_f.shape

    y0, y1 = int(h * 0.10), int(h * 0.90)
    roi = gray_f[y0:y1, :]

    # 用 16-bit 值找白边：白底亮度 ≈ 全图最大值，胶片明显更暗
    full_max = float(roi.max())
    white_thr = full_max * 0.85  # 大于最大值 85% 为白底
    col_white_pct = (roi > white_thr).mean(axis=0)

    # 从左向右扫，找到非白列占比 > 5% 的第一列
    content_mask = col_white_pct < 0.05
    if not content_mask.any():
        return strip

    cols = np.where(content_mask)[0]
    x_left = int(cols[0])
    x_right = int(cols[-1]) + 1

    # 如果内容几乎占满宽度则不裁
    if x_right - x_left >= w * 0.95:
        return strip

    x0 = max(0, x_left - margin)
    x1 = min(w, x_right + margin)
    return strip[:, x0:x1].copy()


# ════════════════════════════════════════════════════════════════
#  胶片条带检测 + 透视矫正
# ════════════════════════════════════════════════════════════════


def _order_points(pts: np.ndarray) -> np.ndarray:
    """4 角点 → [左上, 右上, 右下, 左下]。"""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _four_point_warp(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """四点透视变换。"""
    rect = _order_points(pts.astype(np.float32))
    tl, tr, br, bl = rect
    max_w = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    max_h = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (max_w, max_h), flags=cv2.INTER_CUBIC)


def find_film_strips(image: np.ndarray, min_area_ratio: float = 0.05,
                     debug: bool = False) -> list[np.ndarray]:
    """在扫描件中找到所有胶卷条带，透视矫正为水平矩形。"""
    h, w = image.shape[:2]
    total_area = h * w

    scale = 1.0
    max_dim = 2000
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        small = cv2.resize(image, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
    else:
        small = image.copy()

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    k = max(3, int(round(min(bw.shape) * 0.005)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(bw.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("未找到任何轮廓。图像非白底+暗胶片？")

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        orig_area = area / (scale * scale)
        if orig_area < total_area * min_area_ratio:
            continue

        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect = max(cw, ch) / float(min(cw, ch))
        if aspect < 3.0:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) < 4 or len(approx) != 4:
            box = cv2.boxPoints(cv2.minAreaRect(cnt))
            quad_small = box
        else:
            quad_small = approx.reshape(-1, 2).astype(np.float32)

        quad_orig = quad_small / scale
        candidates.append((orig_area, quad_orig))

    if not candidates:
        raise RuntimeError("未找到胶卷条带轮廓。")

    candidates.sort(key=lambda x: x[0], reverse=True)

    if debug:
        os.makedirs("debug", exist_ok=True)
        dbg = small.copy()
        for _, qs in candidates:
            qs_small = qs * scale
            cv2.drawContours(dbg, [qs_small.astype(np.int32)], -1, (0, 255, 0), 3)
        cv2.imwrite("debug/01_film_quads.png",
                     dbg if dbg.ndim == 2 else cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR))
        cv2.imwrite("debug/02_binarized.png", bw)

    warped_strips = []
    for _, quad in candidates:
        strip = _four_point_warp(image, quad)
        if strip.shape[0] > strip.shape[1]:
            strip = cv2.rotate(strip, cv2.ROTATE_90_CLOCKWISE)
        warped_strips.append(strip)

    return warped_strips


# ════════════════════════════════════════════════════════════════
#  画幅检测（X 方向周期切割）
# ════════════════════════════════════════════════════════════════


def _dark_column_profile(strip: np.ndarray) -> np.ndarray:
    """列方向暗像素比例剖面。"""
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY) if strip.ndim == 3 else strip
    gray8 = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h, w = gray8.shape

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray8)

    y0, y1 = int(h * PROFILE_BAND[0]), int(h * PROFILE_BAND[1])
    roi = enhanced[y0:y1, :]

    thr = np.percentile(roi, DARK_PERCENTILE)
    dark = (roi <= thr).astype(np.float32)
    profile = dark.mean(axis=0)

    k = max(31, (w // 300) * 2 + 1)
    return cv2.GaussianBlur(profile.reshape(1, -1), (k, 1), 0).reshape(-1)


def _estimate_period(profile: np.ndarray, num_frames: int) -> int:
    """自相关估计黑带周期。"""
    NEG_INF = -1e18
    n = profile.size
    base = n / float(num_frames)
    lo = max(5, int(base * PERIOD_SEARCH_RANGE[0]))
    hi = min(n // 2, int(base * PERIOD_SEARCH_RANGE[1]))
    if hi <= lo:
        return int(base)

    s = profile - profile.mean()
    ac = np.correlate(s, s, mode="full")[n - 1:]
    ac[:lo] = NEG_INF
    ac[hi + 1:] = NEG_INF

    k_smooth = max(3, int(base * AUTOCORR_SIGMA_FRAC) // 2 * 2 + 1)
    ac_sm = cv2.GaussianBlur(ac.reshape(1, -1), (k_smooth, 1), 0).reshape(-1)
    peak_p = int(np.argmax(ac_sm))

    candidates = {int(base), peak_p}
    diff = np.diff(ac_sm)
    peaks = np.where((diff[:-1] > 0) & (diff[1:] <= 0))[0] + 1
    peaks = peaks[(peaks >= lo) & (peaks <= hi)]
    if len(peaks):
        for p in peaks[np.argsort(ac_sm[peaks])[-TOP_PEAK_COUNT:]]:
            candidates.add(int(p))

    search_radius = max(5, int(base * PERIOD_SEARCH_FRAC))
    search_step = max(1, search_radius // 10)

    best_p, best_score = peak_p, NEG_INF
    for p0 in candidates:
        p0 = max(lo, min(hi, p0))
        for p in range(max(lo, p0 - search_radius), min(hi, p0 + search_radius + 1), search_step):
            if p < 5 or p * num_frames >= n:
                continue
            off = _find_best_phase(profile, p)
            rng = list(range(off, n, p))
            if len(rng) < num_frames:
                continue
            cuts = rng[1:num_frames]
            if len(cuts) != num_frames - 1:
                continue
            score = _score_cuts(profile, cuts)
            if score > best_score:
                best_score = score
                best_p = p
    return best_p


def _find_best_phase(profile: np.ndarray, period: int) -> int:
    """找使切点暗像素总和最大的相位偏移（向量化，~200x加速）。"""
    n = profile.size
    if period <= 0:
        return 0
    # 补零使长度可整除 period，reshape 后按列求和
    padded = np.zeros(((n + period - 1) // period * period,), dtype=profile.dtype)
    padded[:n] = profile
    sums = padded.reshape(-1, period).T.sum(axis=1)
    return int(np.argmax(sums))


def _score_cuts(profile: np.ndarray, cuts: list[int]) -> float:
    """切点评分：高暗度 + 宽度一致。"""
    if len(cuts) < 2:
        return -1e18
    cuts_arr = np.array(cuts)
    strength = float(profile[cuts_arr].mean())
    boundaries = [0] + list(cuts) + [len(profile)]
    widths = np.diff(boundaries)
    cv_w = float(np.std(widths) / (np.mean(widths) + 1e-6))
    return strength - CV_PENALTY_WEIGHT * cv_w


def detect_frame_boundaries(strip: np.ndarray, num_frames: int
                            ) -> tuple[list[int], int]:
    """
    检测胶卷条中 num_frames 张画幅的垂直切分边界。

    自相关先给出周期初估值。然后用居中网格估算首尾切点理论位置，
    锁定到实际片基黑带后反算校准周期，最后严格等差排列。
    这消除了自相关周期的小偏差导致的累积漂移。

    返回 (boundaries, period):
      boundaries = [0, x1, ..., x_{N-1}, W]
      period = 估计的周期（像素）
    """
    profile = _dark_column_profile(strip)
    period = _estimate_period(profile, num_frames)
    w = strip.shape[1]

    if num_frames <= 2:
        step = w // num_frames
        boundaries = [step * i for i in range(num_frames + 1)]
        boundaries[-1] = w
        return boundaries, period

    # 平滑 profile
    k_smooth = max(3, int(period * AUTOCORR_SIGMA_FRAC) // 2 * 2 + 1)
    prof_s = cv2.GaussianBlur(profile.reshape(1, -1), (k_smooth, 1), 0).reshape(-1)

    def _snap(c: int, half_frac: float = SNAP_HALF_FRAC) -> int:
        """在候选位置附近找黑带峰值。"""
        half = max(5, int(period * half_frac))
        lo = max(1, c - half)
        hi = min(w - 2, c + half)
        return lo + int(np.argmax(prof_s[lo:hi + 1]))

    # ── 居中网格估算首尾切点理论位置 ──
    interior = (num_frames - 2) * period
    first_est = (w - interior) // 2
    last_est = first_est + interior

    # ── 双黑带锁定：首尾分别 snap 到真实黑带 ──
    # 尾切用稍大窗口（15%）补偿首切窗口外的累积偏差
    first_cut = _snap(first_est, half_frac=SNAP_HALF_FRAC)
    last_cut = _snap(last_est, half_frac=0.15)

    # ── 从中心点做严格等差切分（首末帧地位对称） ──
    # 中心锚点 = 首尾锁定的中点，切点从中向两侧辐射
    calib_period = (last_cut - first_cut) / float(num_frames - 2)
    mid = (first_cut + last_cut) / 2.0                      # 中间切点理论位置
    mid_idx = num_frames / 2.0                               # cuts 数组中心索引 (i=1..N-1, 中心= N/2)
    calib_cuts = [int(round(mid + (i - mid_idx) * calib_period))
                  for i in range(1, num_frames)]

    # ── 原周期方案（首切锚定，用于验证对比） ──
    orig_cuts = [int(round(first_cut - period + i * period))
                 for i in range(1, num_frames)]

    # ── 验证校准方案 ──
    # 每个校准切点处的剖面值 ≥ 原方案对应切点局部峰值的 70%
    valid = True
    snap_half = max(5, int(period * SNAP_HALF_FRAC))
    for co, oo in zip(calib_cuts, orig_cuts):
        lo = max(0, oo - snap_half)
        hi = min(w - 1, oo + snap_half)
        local_peak = float(prof_s[lo:hi + 1].max())
        cv = float(prof_s[max(0, min(w - 1, co))])
        if local_peak > 0 and cv < 0.7 * local_peak:
            valid = False
            break

    if valid:
        cuts = [min(max(1, c), w - 2) for c in calib_cuts]
    else:
        # 回退：首切锚定 + 原周期 + 中位数漂移修正
        offset = first_cut - period
        fb_cuts = [int(round(offset + i * period))
                   for i in range(1, num_frames)]
        drift_half = max(3, int(period * 0.03))
        drifts = []
        for c in fb_cuts:
            lo = max(1, c - drift_half)
            hi = min(w - 2, c + drift_half)
            peak = lo + int(np.argmax(prof_s[lo:hi + 1]))
            drifts.append(peak - c)
        if drifts:
            delta = int(np.median(drifts))
            cuts = [min(max(1, c + delta), w - 2) for c in fb_cuts]
        else:
            cuts = [min(max(1, c), w - 2) for c in fb_cuts]

    cuts = sorted(set(cuts))

    if len(cuts) != num_frames - 1:
        step = w // num_frames
        cuts = [step * i for i in range(1, num_frames)]

    boundaries = [0] + cuts + [w]
    for i in range(1, len(boundaries)):
        if boundaries[i] <= boundaries[i - 1]:
            boundaries[i] = min(w, boundaries[i - 1] + 1)

    return boundaries, period


# ════════════════════════════════════════════════════════════════
#  后处理
# ════════════════════════════════════════════════════════════════


def trim_black_border(crop: np.ndarray, pad: int = TRIM_PAD) -> np.ndarray:
    """裁掉单张照片四周的黑框。"""
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
    gray8 = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h, w = gray8.shape

    # 双阈值 mask：排除黑边(≤TRIM_THRESH)和白边(≥245)
    mask = ((gray8 > TRIM_THRESH) & (gray8 < 245)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return crop
    cnt = max(contours, key=cv2.contourArea)
    x, y, cw, ch = cv2.boundingRect(cnt)
    if cw < w * TRIM_MIN_SIZE or ch < h * TRIM_MIN_SIZE:
        return crop
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(w, x + cw + pad)
    y1 = min(h, y + ch + pad)
    return crop[y0:y1, x0:x1].copy()


def _compute_uniform_trim(strip_crops: list[np.ndarray], pad: int = TRIM_PAD
                          ) -> tuple[int, int, int, int]:
    """对一批画幅计算统一的裁切区域，确保同一胶卷段尺寸一致。"""
    boxes = []
    for crop in strip_crops:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
        gray8 = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        h, w = gray8.shape

        mask = ((gray8 > TRIM_THRESH) & (gray8 < 245)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            boxes.append((0, 0, w, h))
            continue
        cnt = max(contours, key=cv2.contourArea)
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw < w * TRIM_MIN_SIZE or ch < h * TRIM_MIN_SIZE:
            boxes.append((0, 0, w, h))
        else:
            boxes.append((x, y, x + cw, y + ch))

    x0 = max(b[0] for b in boxes)
    y0 = max(b[1] for b in boxes)
    x1 = min(b[2] for b in boxes)
    y1 = min(b[3] for b in boxes)

    if x1 <= x0 or y1 <= y0:
        h = strip_crops[0].shape[0]
        w = strip_crops[0].shape[1]
        return (pad, pad, w - pad, h - pad)

    return (max(0, x0 - pad), max(0, y0 - pad),
            x1 + pad, y1 + pad)


# ════════════════════════════════════════════════════════════════
#  主流程
# ════════════════════════════════════════════════════════════════


def process_image(image: np.ndarray, args) -> tuple[int, int]:
    """处理单张扫描图像。返回 (条带数, 总画幅数)。"""
    if args.verbose:
        print("▶ 检测胶卷条带并透视矫正...")

    strips = find_film_strips(image, debug=args.debug)

    if args.strips is not None and args.strips < len(strips):
        strips = strips[:args.strips]

    if args.verbose:
        for si, s in enumerate(strips, 1):
            print(f"   胶卷段 {si}: {s.shape[1]}×{s.shape[0]}")

    num_cols = args.cols
    if num_cols is None:
        num_cols = auto_detect_num_frames(strips[0])
        if args.verbose:
            print(f"   自动检测画幅数: 每段 {num_cols} 张")

    total = 0
    edge_warnings = []

    for si, strip in enumerate(strips, 1):
        strip = strip_white_margins(strip)
        boundaries, period = detect_frame_boundaries(strip, num_cols)

        if args.verbose:
            widths = [boundaries[i + 1] - boundaries[i] for i in range(num_cols)]
            print(f"   胶卷段 {si}: 周期={period}px")
            print(f"     边界: {boundaries}")
            print(f"     宽度: {widths}")

        raw_crops = []
        for i in range(num_cols):
            x0, x1 = boundaries[i], boundaries[i + 1]
            raw_crops.append(strip[:, x0:x1].copy())

        if args.trim == 'none':
            final_crops = raw_crops
        elif args.trim == 'uniform':
            ux0, uy0, ux1, uy1 = _compute_uniform_trim(raw_crops)
            sh = strip.shape[0]
            final_crops = []
            for crop in raw_crops:
                cw = crop.shape[1]
                cx0 = max(0, ux0)
                cx1 = min(cw, ux1)
                cy0 = max(0, uy0)
                cy1 = min(sh, uy1)
                if cx1 <= cx0 or cy1 <= cy0:
                    final_crops.append(crop)
                else:
                    final_crops.append(crop[cy0:cy1, cx0:cx1].copy())
        else:
            final_crops = [trim_black_border(c) for c in raw_crops]

        for i, crop in enumerate(final_crops):
            total += 1

            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
            gray8 = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            # 检查边缘 3 列的中位数（比均值更抗噪）
            left = np.median(gray8[:, :3])
            right = np.median(gray8[:, -3:])
            edge_thr = np.percentile(gray8, 95) * EDGE_THR_FRAC

            phys_edge_left = (i == 0)
            phys_edge_right = (i == num_cols - 1)

            # 首末帧各自只有一侧是物理切割边，另一侧仍会被检查
            exempt_edges = []
            if (left > edge_thr) and phys_edge_left:
                exempt_edges.append("左侧(物理切割)")
            if (right > edge_thr) and phys_edge_right:
                exempt_edges.append("右侧(物理切割)")
            if exempt_edges and args.verbose:
                print(f"   ⚠ 胶卷段{si}第{i+1}张 {'、'.join(exempt_edges)}偏亮，已豁免")

            # 非豁免侧的边缘亮部记入警告
            if (left > edge_thr) and not phys_edge_left:
                edge_warnings.append((si, i + 1, "左侧", left))
            if (right > edge_thr) and not phys_edge_right:
                edge_warnings.append((si, i + 1, "右侧", right))

            fname = f"{args.prefix}-{total:02d}.tif"
            save_tiff(os.path.join(args.outdir, fname), crop)

    if edge_warnings:
        print(f"\n⚠ 检测到 {len(edge_warnings)} 处边缘有亮部信号（非物理切割侧）：")
        for si, idx, side, val in edge_warnings[:5]:
            print(f"   胶卷段{si}第{idx}张: {side}={val:.0f}")
        if len(edge_warnings) > 5:
            print(f"   ... 还有 {len(edge_warnings) - 5} 处")

    return len(strips), total


def auto_detect_num_frames(strip: np.ndarray) -> int:
    """
    自动估计画幅数量。

    自相关找候选周期，评分后选最优。
    评分 = 切点暗度 - 宽度CV×3 - 亮度惩罚(防次谐波) - 宽高比提示(防谐波)
    """
    profile = _dark_column_profile(strip)
    n = profile.size
    h = strip.shape[0]

    lo_all = max(10, n // 20)
    hi_all = n // 3
    s = profile - profile.mean()
    ac = np.correlate(s, s, mode="full")[n - 1:]

    k_smooth = max(3, int(lo_all * AUTOCORR_SIGMA_FRAC) // 2 * 2 + 1)
    ac_sm = cv2.GaussianBlur(ac.reshape(1, -1), (k_smooth, 1), 0).reshape(-1)

    num_samples = min(AUTO_SAMPLE_COUNT, hi_all - lo_all)
    candidates = set()
    for p in np.linspace(lo_all, hi_all, num_samples, dtype=int):
        candidates.add(p)
    diff = np.diff(ac_sm)
    peaks = np.where((diff[:-1] > 0) & (diff[1:] <= 0))[0] + 1
    peaks = peaks[(peaks >= lo_all) & (peaks <= hi_all)]
    if len(peaks):
        for p in peaks[np.argsort(ac_sm[peaks])[-min(AUTO_TOP_PEAKS, len(peaks)):]]:
            candidates.add(int(p))

    scored = []
    for period in candidates:
        period = int(period)
        if period < 5:
            continue
        num = int(round(n / period))
        if num < 2 or num > 15:
            continue
        if num * period >= n:
            continue

        off = _find_best_phase(profile, period)
        cuts = [off + i * period for i in range(1, num)]
        cuts = [min(max(1, int(c)), n - 2) for c in cuts]
        cuts = sorted(set(cuts))
        if len(cuts) != num - 1:
            continue

        raw = _score_cuts(profile, cuts)
        boundaries = [0] + cuts + [n]
        widths = np.diff(boundaries)
        w_cv = float(np.std(widths) / (np.mean(widths) + 1e-6))
        scored.append((period, num, raw, w_cv, cuts))

    gray_16 = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY) if strip.ndim == 3 else strip
    col_brightness = gray_16.mean(axis=0).astype(np.float32)
    full_mean = float(col_brightness.mean())

    best_num, best_score = 2, -1e18
    for period, num, raw, w_cv, cuts in scored:
        mean_w = n / float(num)
        ar = mean_w / float(h)

        cut_vals = np.array([col_brightness[min(int(c), n - 1)] for c in cuts])
        bright_ratio = (cut_vals > full_mean * 0.5).mean()

        # 亮度惩罚：排除次谐波(切点落在照片中)
        brightness_pen = 0.0
        if bright_ratio > BRIGHT_RATIO_THR:
            brightness_pen = (bright_ratio - BRIGHT_RATIO_THR) * BRIGHT_PENALTY_COEFF

        # 宽高比提示：排除谐波(ar过大)
        ar_hint = 0.0
        if ar > AR_HINT_START:
            ar_hint = (ar - AR_HINT_START) * AR_HINT_COEFF
        if ar > AR_STRONG_START:
            ar_hint += (ar - AR_STRONG_START) * AR_STRONG_COEFF

        score = raw - CV_PENALTY_WEIGHT * w_cv - brightness_pen - ar_hint
        if score > best_score:
            best_score = score
            best_num = num

    return best_num


def main():
    parser = argparse.ArgumentParser(
        description="split_film.py — 自动识别胶片扫描件中的胶卷照片，提取为单张图片。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  %(prog)s -i 图像001.tif\n"
               "  %(prog)s -i 图像001.tif --trim uniform\n"
               "  %(prog)s -i 图像001.tif --trim none --cols 6\n",
    )
    parser.add_argument("-i", "--input", required=True, help="输入 TIFF 文件路径")
    parser.add_argument("--outdir", default="output_frames",
                        help="输出根目录 (默认: output_frames)")
    parser.add_argument("--prefix", help="输出前缀 (默认: 输入文件名)")
    parser.add_argument("--strips", "--rows", type=int, default=None, dest="strips",
                        help="最多处理前 N 条胶卷段 (默认: 全部)")
    parser.add_argument("--cols", type=int, default=None,
                        help="每段画幅数量 (默认: 自动检测)")
    parser.add_argument("--trim", choices=["none", "per-frame", "uniform"],
                        default="per-frame",
                        help="裁切模式: none=不裁, per-frame=逐帧独立裁(默认), "
                             "uniform=同段统一裁(推荐保证尺寸一致)")
    parser.add_argument("--no-trim", action="store_true",
                        help="等价于 --trim none (快捷方式)")
    parser.add_argument("--debug", action="store_true",
                        help="保存调试图像到 debug/")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="详细输出")
    args = parser.parse_args()

    if args.no_trim:
        args.trim = "none"

    if not args.prefix:
        args.prefix = os.path.splitext(os.path.basename(args.input))[0]
    args.outdir = os.path.join(args.outdir, args.prefix)

    if args.verbose:
        print(f"读取: {args.input}")
    image = read_tiff(args.input)
    if args.verbose:
        print(f"   尺寸: {image.shape}, dtype: {image.dtype}")
        print(f"   裁切模式: {args.trim}")

    num_strips, total = process_image(image, args)

    print(f"\n✅ 完成！共识别 {num_strips} 条胶卷段，提取 {total} 张照片。")
    print(f"   输出目录: {args.outdir}/")


if __name__ == "__main__":
    main()
