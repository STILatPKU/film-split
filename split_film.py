#!/usr/bin/env python3
"""
split_film.py — 胶片扫描件自动识别与照片提取工具。

将冲扫店发回的 TIFF 扫描件中的胶卷条自动识别、透视矫正、周期切分、
黑边裁切，输出为单张 TIFF 照片文件。

处理流程：
  1. 白底上检测四边形胶卷条 → 各自独立透视矫正为水平矩形
  2. 裁掉条带两侧扫描白边
  3. 暗像素列剖面 → 自相关周期估计 → 画幅数自动检测
  4. 双黑带锁定 + 中心锚点对称切分 → 画幅切割
  5. 跨帧验证 + 推断裁剪 → 黑边裁切 (per-frame / uniform)
  6. 输出 uint16 TIFF (Deflate 压缩)

用法示例：
  python split_film.py -i 图像001.tif              # 默认: 统一裁切(推荐)
  python split_film.py -i 图像001.tif --trim per-frame  # 逐帧独立裁
  python split_film.py -i 图像001.tif --trim none -v  # 不裁黑边 + 详细输出

完整文档见 README.md。
"""

import os
import argparse
import numpy as np
import cv2
import tifffile

# ════════════════════════════════════════════════════════════════
#  全局常量
# ════════════════════════════════════════════════════════════════

# 白边裁切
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
TRIM_MIN_SIZE = 0.3              # 最小内容占比

# 画幅数自动检测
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
                     debug: bool = False,
                     no_warp: bool = False) -> list[np.ndarray]:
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
        if not no_warp:
            strip = _four_point_warp(image, quad)
        else:
            # 直接矩形裁剪（不矫正旋转/透视）
            pts = quad.astype(np.int32)
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(image.shape[1], x1), min(image.shape[0], y1)
            strip = image[y0:y1, x0:x1].copy()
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
            # 多候选相位：取 _find_best_phase（黑暗最优）+ offset=0 + 均匀间隔
            # 用 _score_cuts（含宽度均匀性）选最优相位，而非只取最暗偏移
            off_darkest = _find_best_phase(profile, p)
            phase_candidates = {0, off_darkest}
            for extra in range(0, p, max(1, p // 5)):
                phase_candidates.add(extra)

            best_off_score = NEG_INF
            best_cuts = None
            for off in phase_candidates:
                rng = list(range(off, n, p))
                if len(rng) < num_frames:
                    continue
                cuts = rng[1:num_frames]
                if len(cuts) != num_frames - 1:
                    continue
                s = _score_cuts(profile, cuts)
                if s > best_off_score:
                    best_off_score = s
                    best_cuts = cuts

            if best_cuts is not None and best_off_score > best_score:
                best_score = best_off_score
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


def detect_frame_boundaries(strip: np.ndarray, num_frames: int,
                            cut_period: int | None = None
                            ) -> tuple[list[int], int]:
    """
    检测胶卷条中 num_frames 张画幅的垂直切分边界。

    自相关先给出周期初估值。然后用居中网格估算首尾切点理论位置，
    锁定到实际片基黑带后反算校准周期，最后严格等差排列。
    这消除了自相关周期的小偏差导致的累积漂移。

    若 cut_period 指定，跳过自相关估计，直接使用指定周期。

    返回 (boundaries, period):
      boundaries = [0, x1, ..., x_{N-1}, W]
      period = 估计的周期（像素）
    """
    profile = _dark_column_profile(strip)
    period = cut_period if cut_period is not None else _estimate_period(profile, num_frames)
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


def _trim_content_bbox(gray: np.ndarray, pad: int = TRIM_PAD,
                       dark_thr: int | None = None
                       ) -> tuple[int, int, int, int]:
    """基于暗像素比例扫描找到照片内容区域的边界框。

    思路：将"黑边"定义为像素值低于自适应阈值的像素。
    对每列/每行统计暗像素比例，找到比例突降的区域边界，
    即为内容区与黑边的分界线。

    在 16-bit 原始数据上操作，避免归一化放大黑边。
    列和行方向使用相同的保守阈值 0.40。

    返回 (x0, y0, x1, y1)。
    """
    h, w = gray.shape

    # 暗阈值：取全量程的 7.6%（5000/65535），自适应位深度
    # 片基黑边亮度 ≈ 扫描仪最暗值的 7.6%，各帧一致
    max_val = float(np.iinfo(gray.dtype).max) if gray.dtype.kind == 'u' else 65535.0
    if dark_thr is None:
        dark_thr = int(max_val * 0.076)

    # 列/行方向暗像素比例
    dark_col = (gray <= dark_thr).mean(axis=0).astype(np.float32)
    dark_row = (gray <= dark_thr).mean(axis=1).astype(np.float32)
    dark_col = cv2.GaussianBlur(dark_col.reshape(1, -1), (1, 15), 0).reshape(-1)
    dark_row = cv2.GaussianBlur(dark_row.reshape(-1, 1), (15, 1), 0).reshape(-1)

    # 固定比例阈值：片基暗比例通常0.37-0.99，内容0.01-0.15
    # 两个方向统一用保守值，宁可多留黑边也不误裁内容。
    # 检测不出的帧由跨帧验证+推断修正。
    ratio_col = ratio_row = 0.40

    # 连续最少通过列数：排除孤立噪点列
    RUN_MIN = 8

    def _find_bounds(proj: np.ndarray, size: int, thr: float
                     ) -> tuple[int, int]:
        ok = (proj < thr).astype(np.int8)
        # 从左到右，找第一个连续 RUN_MIN 列通过的起点
        left = 0
        for col in range(size - RUN_MIN):
            if ok[col:col + RUN_MIN].sum() == RUN_MIN:
                left = col
                break
        else:
            left = 0
        # 从右到左
        right = size
        for col in range(size - RUN_MIN, -1, -1):
            if ok[col:col + RUN_MIN].sum() == RUN_MIN:
                right = col + RUN_MIN
                break
        return max(0, left - pad), min(size, right + pad)

    x0, x1 = _find_bounds(dark_col, w, ratio_col)
    y0, y1 = _find_bounds(dark_row, h, ratio_row)
    return x0, y0, x1, y1


# ════════════════════════════════════════════════════════════════
#  跨帧验证 & 推断裁剪（PRD 优化算法）
# ════════════════════════════════════════════════════════════════


def _detect_all_frame_bboxes(strip_crops: list[np.ndarray], pad: int = TRIM_PAD,
                              dark_thr: int | None = None
                              ) -> list[tuple[int, int, int, int, int, int]]:
    """批量检测所有画幅的内容区边界框。

    对每帧调用 _trim_content_bbox，统一返回 (x0, y0, x1, y1, w, h) 格式。
    """
    if dark_thr is None:
        # 取第一帧的 dtype 确定位深度，dark_thr = 全量程的 7.6%
        sample = strip_crops[0]
        sample_gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY) if sample.ndim == 3 else sample
        max_val = float(np.iinfo(sample_gray.dtype).max) if sample_gray.dtype.kind == 'u' else 65535.0
        dark_thr = int(max_val * 0.076)

    results = []
    for crop in strip_crops:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
        h, w = gray.shape
        x0, y0, x1, y1 = _trim_content_bbox(gray, pad=pad, dark_thr=dark_thr)
        if (x1 - x0) < w * TRIM_MIN_SIZE or (y1 - y0) < h * TRIM_MIN_SIZE:
            x0, y0, x1, y1 = 0, 0, w, h
        results.append((x0, y0, x1, y1, w, h))
    return results


def _validate_frame_detections(per_frame_data: list, num_frames: int,
                               phys_cut_left: bool = False,
                               phys_cut_right: bool = False
                               ) -> tuple[list[bool], dict]:
    """验证各帧的黑边检测结果，标记识别错误的帧。

    内部帧（索引 1..N-2）验证规则：
      - 总裁切量 < 10px → 未检测到黑边（如暗帧）→ invalid
      - 内容宽度偏离中位数 > 5% → invalid
      - 左侧/右侧黑边宽度偏离对应中位数 > 100% → invalid

    首末帧验证规则（按优先级）：
      1. 内容宽度 > 内部中位数 × 1.02 → invalid（包含邻域黑带）
      2. 首帧右侧黑边 > 平均值 × 2.0 → invalid
      3. 末帧左侧黑边 > 平均值 × 2.0 → invalid
      4. 物理切割首帧且 left_m == 0 → valid（物理切割导致内容偏窄）
      5. 物理切割末帧且 right_m == 0 → valid（物理切割导致内容偏窄）
      6. 内容宽度 < 内部中位数 × 0.975 → invalid（并非物理切割导致的偏窄）
      7. 否则 → valid

    返回:
      valid_flags: list[bool] — 每帧是否被正确识别
      stats: dict — 包含 median_width, avg_left_margin, avg_right_margin 等
    """
    n = len(per_frame_data)
    if n < 3:
        return [True] * n, {}

    internal = list(range(1, n - 1))

    widths = [per_frame_data[i][2] - per_frame_data[i][0] for i in internal]
    left_margins = [per_frame_data[i][0] for i in internal]
    right_margins = [per_frame_data[i][4] - per_frame_data[i][2] for i in internal]

    median_w = float(np.median(widths)) if widths else 0.0
    # 用中位数（代替均值）排除异常值影响
    avg_left = float(np.median(left_margins)) if left_margins else 0.0
    avg_right = float(np.median(right_margins)) if right_margins else 0.0

    stats = {
        'median_width': median_w,
        'avg_left_margin': avg_left,
        'avg_right_margin': avg_right,
        'num_internal': len(internal),
    }

    valid = [True] * n

    for idx in internal:
        x0, _, x1, _, w, _ = per_frame_data[idx]
        fw = x1 - x0
        left_m = x0
        right_m = w - x1
        total_trim = w - fw

        # 总裁切量 < 10px → 未检测到黑边，标记无效
        if total_trim < 10:
            valid[idx] = False
            continue

        # 宽度偏差 > 5% → 识别错误
        if median_w > 1 and abs(fw - median_w) / median_w > 0.05:
            valid[idx] = False
            continue

        # 左侧位置偏差超过平均值的 100%
        if avg_left > 2 and abs(left_m - avg_left) > avg_left:
            valid[idx] = False
            continue

        # 右侧位置偏差超过平均值的 100%
        if avg_right > 2 and abs(right_m - avg_right) > avg_right:
            valid[idx] = False
            continue

    # 首末帧
    FIRSTLAST_TOLERANCE = 1.02
    if n > 1 and median_w > 0:
        for idx in [0, n - 1]:
            x0_f, _, x1_f, _, w_f, _ = per_frame_data[idx]
            fw = x1_f - x0_f
            left_m = x0_f
            right_m = w_f - x1_f
            is_first = (idx == 0)
            is_last = (idx == n - 1)
            is_phys_cut = (is_first and phys_cut_left) or (is_last and phys_cut_right)

            # 条件1：内容比内部更宽，或者首帧右侧/末帧左侧偏离>100%
            right_bad = (avg_right > 2 and right_m > avg_right * 2.0)
            left_bad = (avg_left > 2 and left_m > avg_left * 2.0)
            if fw > median_w * FIRSTLAST_TOLERANCE:
                valid[idx] = False
            elif is_first and right_bad:
                valid[idx] = False
            elif is_last and left_bad:
                valid[idx] = False
            # 条件2：物理切割且切割侧没有识别黑边 → 合格
            elif is_phys_cut and ((is_first and left_m == 0) or (is_last and right_m == 0)):
                valid[idx] = True
            # 条件3：内容偏窄 → 不合格
            elif fw < median_w * 0.975:
                valid[idx] = False
            else:
                valid[idx] = True

    return valid, stats


def _pick_median_even_larger(values: list) -> float:
    """取中位数，偶数个时选偏大的那个。"""
    s = sorted(values)
    if not s:
        return 0.0
    if len(s) % 2 == 1:
        return float(s[len(s) // 2])
    mid = len(s) // 2
    return float(max(s[mid - 1], s[mid]))


def _infer_frame_bounds(i: int, per_frame_data: list, valid: list[bool],
                         crop_w: int,
                         phys_cut_left: bool = False,
                         phys_cut_right: bool = False
                         ) -> tuple[int, int]:
    """推断裁剪：基于邻近正确帧推算第 i 帧的裁切范围 (x0, x1)。

    基本策略：
      - 左侧参考帧更近 → 用其右边界 x1 对齐本帧右边界 → x0 = x1 - crop_w
      - 右侧参考帧更近 → 用其左边界 x0 对齐本帧左边界 → x1 = x0 + crop_w

    物理切割首帧（raw_w < period）：
      各帧 raw_w 不同，直接用参考帧的绝对 x1 会偏右。
      改用 right_margin 对齐：x1 = w_i - (w_ref - x1_ref)，
      因为各帧右侧黑边宽度一致。

    物理切割末帧（raw_w < period）：
      改用 left_margin 对齐：x0 = (x0_ref)（左边界对齐）。

    若最近正确帧在对面侧（物理切割首帧只有右侧帧等），回退中位数。

    返回 (x0, x1)。
    """
    n = len(per_frame_data)

    # 向两侧找最近正确帧
    k = None  # 右侧距离
    for t in range(1, n - i):
        if i + t > n - 1:
            break
        if valid[i + t]:
            k = t
            break

    j = None  # 左侧距离
    for t in range(1, i + 1):
        if i - t < 0:
            break
        if valid[i - t]:
            j = t
            break

    w_i = per_frame_data[i][4]
    is_phys_cut_first = (i == 0 and phys_cut_left)
    is_phys_cut_last = (i == n - 1 and phys_cut_right)

    # 物理切割首帧：右侧黑边（right_margin）对齐，不能用绝对 x1
    # 各帧 raw_w 不同，用 right_margin = w_k - x1_k 来定位 x1 更准确
    if is_phys_cut_first:
        if j is not None:
            _, _, x1_j, _, w_j, _ = per_frame_data[i - j]
            right_margin = w_j - x1_j
            x1_infer = w_i - right_margin
            x0_infer = x1_infer - crop_w
        elif k is not None and j is None:
            # 只有右侧帧 → 用其右侧黑边宽度定位本帧 x1
            _, _, x1_k, _, w_k, _ = per_frame_data[i + k]
            right_margin = w_k - x1_k
            x1_infer = w_i - right_margin
            x0_infer = x1_infer - crop_w
        else:
            # 无邻近正确帧 → 用内部帧右侧黑边中位数定位 x1，再反推 x0
            internal_right = [per_frame_data[idx][4] - per_frame_data[idx][2]
                              for idx in range(1, n - 1)]
            right_margin = int(np.median(internal_right)) if internal_right else 0
            x1_infer = w_i - right_margin
            x0_infer = max(0, x1_infer - crop_w)

    # 物理切割末帧：只能用右帧 x0（左边界对齐），不能用左帧 x1
    elif is_phys_cut_last:
        if k is not None:
            x0_k, _, _, _, _, _ = per_frame_data[i + k]
            x0_infer = x0_k
            x1_infer = x0_infer + crop_w
        elif j is not None and k is None:
            # 只有左侧帧 → 用左帧 x0 对齐左侧
            x0_j, _, _, _, _, _ = per_frame_data[i - j]
            x0_infer = x0_j
            x1_infer = x0_infer + crop_w
        else:
            internal_x0 = [per_frame_data[idx][0] for idx in range(1, n - 1)]
            x0_infer = int(np.median(internal_x0)) if internal_x0 else 0
            x1_infer = x0_infer + crop_w

    # 普通帧：左侧帧更近 → x1 对齐；右侧帧更近 → x0 对齐
    elif j is not None and (k is None or j <= k):
        _, _, x1_j, _, _, _ = per_frame_data[i - j]
        x1_infer = x1_j
        x0_infer = x1_infer - crop_w
    elif k is not None:
        x0_k, _, _, _, _, _ = per_frame_data[i + k]
        x0_infer = x0_k
        x1_infer = x0_infer + crop_w
    else:
        internal_x0 = [per_frame_data[idx][0] for idx in range(1, n - 1)]
        x0_infer = int(np.median(internal_x0)) if internal_x0 else 0
        x1_infer = x0_infer + crop_w

    x0_clamped = max(0, x0_infer)
    x1_clamped = min(w_i, x1_infer)

    return (x0_clamped, x1_clamped)


# ════════════════════════════════════════════════════════════════
#  两种裁切模式的完整批处理
# ════════════════════════════════════════════════════════════════


def _compute_perframe_trim_bounds(strip_crops: list[np.ndarray],
                                  pad: int = TRIM_PAD,
                                  phys_cut_left: bool = False,
                                  phys_cut_right: bool = False
                                  ) -> list[tuple[int, int, int, int]]:
    """Per-frame 裁切：逐帧检测 + 跨帧验证 + 推断裁剪（PRD §per-frame）。

    流程：
      1. 检测各帧内容区边界框
      2. 跨帧验证检测结果，标记识别错误
      3. 正确识别的内部帧：保留自身检测范围
      4. 错误的内部帧 + 首末帧：推断裁剪

    返回 list of (x0, y0, x1, y1) 每帧裁切范围。
    """
    per_frame = _detect_all_frame_bboxes(strip_crops, pad=pad)
    n = len(strip_crops)
    valid, stats = _validate_frame_detections(per_frame, n,
                                                phys_cut_left=phys_cut_left,
                                                phys_cut_right=phys_cut_right)

    # 取内部帧内容宽度中位数（偶数选偏大），排除无黑边检测的帧
    internal_widths = [per_frame[i][2] - per_frame[i][0]
                       for i in range(1, n - 1)
                       if (per_frame[i][4] - (per_frame[i][2] - per_frame[i][0])) >= 10]
    median_w = int(_pick_median_even_larger(internal_widths)) if internal_widths else 0

    results = []
    for i in range(n):
        x0, y0, x1, y1, w, h = per_frame[i]
        is_firstlast = (i == 0 or i == n - 1)

        if not valid[i]:
            # 识别错误 → 推断裁剪
            x0, x1 = _infer_frame_bounds(i, per_frame, valid, median_w,
                                          phys_cut_left=phys_cut_left,
                                          phys_cut_right=phys_cut_right)
            valid[i] = True
            # 更新per_frame数据供后续帧参考
            pf_list = list(per_frame[i])
            pf_list[0], pf_list[2] = x0, x1
            per_frame[i] = tuple(pf_list)
        elif is_firstlast and valid[i]:
            # 首末帧有效 → 保留原检测
            pass
        else:
            # 正确识别 → 保留自身检测
            pass

        if (x1 - x0) < w * TRIM_MIN_SIZE or (y1 - y0) < h * TRIM_MIN_SIZE:
            x0, y0, x1, y1 = 0, 0, w, h

        results.append((x0, y0, x1, y1))

    return results


def _compute_uniform_trim(strip_crops: list[np.ndarray], pad: int = TRIM_PAD,
                          phys_cut_left: bool = False,
                          phys_cut_right: bool = False
                          ) -> list[tuple[int, int, int, int]]:
    """统一裁切：相同尺寸 + 跨帧验证 + 推断裁剪（PRD §uniform）。

    流程：
      1. 检测各帧内容区边界框
      2. 跨帧验证检测结果，标记识别错误
      3. 取内部帧内容宽度中位数为统一裁切宽度（偶数选偏大）
      4. 正确识别的帧：从检测到的 x0 开始切统一宽度
      5. 错误识别的帧：推断 x0，切统一宽度
      6. 首末帧宽度 < 中位数时保留原检测（物理切割变窄）

    返回 list of (x0, y0, x1, y1) 每帧裁切范围。
    """
    per_frame = _detect_all_frame_bboxes(strip_crops, pad=0)
    n = len(strip_crops)
    valid, stats = _validate_frame_detections(per_frame, n,
                                                phys_cut_left=phys_cut_left,
                                                phys_cut_right=phys_cut_right)

    # 统一裁切宽度 = 内部帧内容宽度中位数（偶数选偏大），排除无黑边检测的帧
    internal_widths = [per_frame[i][2] - per_frame[i][0]
                       for i in range(1, n - 1)
                       if (per_frame[i][4] - (per_frame[i][2] - per_frame[i][0])) >= 10]
    if internal_widths:
        crop_w = int(_pick_median_even_larger(internal_widths))
    else:
        crop_w = strip_crops[0].shape[1]

    # 行方向共识
    y0_vals = [p[1] for p in per_frame]
    y1_vals = [p[3] for p in per_frame]
    cy0 = int(np.median(y0_vals))
    cy1 = int(np.median(y1_vals))

    results = []
    for i in range(n):
        x0, _, x1, _, w, h = per_frame[i]
        is_firstlast = (i == 0 or i == n - 1)

        if not valid[i]:
            # 识别错误 → 推断裁剪，标记valid供后续帧参考
            x0, x1 = _infer_frame_bounds(i, per_frame, valid, crop_w,
                                          phys_cut_left=phys_cut_left,
                                          phys_cut_right=phys_cut_right)
            valid[i] = True
            # 更新per_frame数据供后续帧的inference使用
            pf_list = list(per_frame[i])
            pf_list[0], pf_list[2] = x0, x1
            per_frame[i] = tuple(pf_list)
        elif is_firstlast and valid[i]:
            # 首末帧有效 → 保留原检测（可能不对称）
            pass
        else:
            # 正确识别 → 从检测到的 x0 开始，切 crop_w 宽度
            if x0 + crop_w <= w:
                x1 = x0 + crop_w
            else:
                # x0 偏右导致溢出 → 用原始检测 x1 右对齐（保留右侧黑边）
                x1 = per_frame[i][2]
                x0 = max(0, x1 - crop_w)

        by0 = max(0, cy0 - pad)
        by1 = min(h, cy1 + pad)

        if (x1 - x0) < w * TRIM_MIN_SIZE or (by1 - by0) < h * TRIM_MIN_SIZE:
            x0, by0, x1, by1 = 0, 0, w, h

        results.append((x0, by0, x1, by1))

    return results


# ════════════════════════════════════════════════════════════════
#  主流程
# ════════════════════════════════════════════════════════════════


def process_image(image: np.ndarray, args) -> tuple[int, int]:
    """处理单张扫描图像。返回 (条带数, 总画幅数)。"""
    if args.verbose:
        print("▶ 检测胶卷条带并透视矫正...")

    strips = find_film_strips(image, debug=args.debug, no_warp=args.no_warp)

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
        boundaries, period = detect_frame_boundaries(strip, num_cols,
                                                      cut_period=args.cut)

        if args.verbose:
            widths = [boundaries[i + 1] - boundaries[i] for i in range(num_cols)]
            print(f"   胶卷段 {si}: 周期={period}px")
            print(f"     边界: {boundaries}")
            print(f"     宽度: {widths}")

        raw_crops = []
        for i in range(num_cols):
            x0, x1 = boundaries[i], boundaries[i + 1]
            raw_crops.append(strip[:, x0:x1].copy())

        # 物理切割检测：首帧左侧=strip左边缘，末帧右侧=strip右边缘
        phys_cut_left = (boundaries[0] == 0)
        phys_cut_right = (boundaries[-1] == strip.shape[1])

        if args.trim == 'none':
            final_crops = raw_crops
        elif args.trim == 'uniform':
            trim_bounds = _compute_uniform_trim(raw_crops,
                                                phys_cut_left=phys_cut_left,
                                                phys_cut_right=phys_cut_right)
            final_crops = []
            for crop, (x0, y0, x1, y1) in zip(raw_crops, trim_bounds):
                if (x1 - x0) < crop.shape[1] * TRIM_MIN_SIZE or (y1 - y0) < crop.shape[0] * TRIM_MIN_SIZE:
                    final_crops.append(crop)
                else:
                    final_crops.append(crop[y0:y1, x0:x1].copy())
        else:  # per-frame
            trim_bounds = _compute_perframe_trim_bounds(raw_crops,
                                                         phys_cut_left=phys_cut_left,
                                                         phys_cut_right=phys_cut_right)
            final_crops = []
            for crop, (x0, y0, x1, y1) in zip(raw_crops, trim_bounds):
                if (x1 - x0) < crop.shape[1] * TRIM_MIN_SIZE or (y1 - y0) < crop.shape[0] * TRIM_MIN_SIZE:
                    final_crops.append(crop)
                else:
                    final_crops.append(crop[y0:y1, x0:x1].copy())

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


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    """添加共享命令行参数（split_film 和 visualize_cuts 通用）。"""
    parser.add_argument("--strips", "--rows", type=int, default=None, dest="strips",
                        help="最多处理前 N 条胶卷段 (默认: 全部)")
    parser.add_argument("--cols", type=int, default=None,
                        help="每段画幅数量 (默认: 自动检测)")
    parser.add_argument("--trim", choices=["none", "per-frame", "uniform"],
                        default="uniform",
                        help="裁切模式: none=不裁, per-frame=逐帧独立裁, "
                             "uniform=同段统一裁(推荐保证尺寸一致)")
    parser.add_argument("--no-trim", action="store_true",
                        help="等价于 --trim none (快捷方式)")
    parser.add_argument("--cut", type=int, default=None,
                        help="指定切割间距（像素），覆盖自动检测的周期")
    parser.add_argument("--no-warp", action="store_true",
                        help="关闭透视校正，改用矩形裁剪（避免重采样误差）")
    parser.add_argument("--debug", action="store_true",
                        help="保存调试图像到 debug/")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="详细输出")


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
    _add_shared_args(parser)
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
