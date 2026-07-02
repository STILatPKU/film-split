# 黑边裁切（trim）算法完整文档

> 对应 `split_film.py` 中 `_trim_content_bbox` 开始的全部 trim 相关函数。

---

## 概述

Trim 算法在全流程中的位置：

```
detect_frame_boundaries(切分胶卷) → trim(裁切黑边) → 输出 TIFF
```

输入：N 张已切割好的原始帧（`raw_crops`，16-bit RGB）
输出：每帧的内容区域边界 `(x0, y0, x1, y1)`

支持两种模式：

- **uniform**（推荐）— 段内统一裁切尺寸，保证输出照片等宽
- **per-frame** — 逐帧独立裁切，各帧尺寸可能不同

---

## 一、单帧黑边检测 `_trim_content_bbox`

### 原理

在 16-bit 原始灰度图上，统计每列像素值低于自适应暗阈值的比例 → 生成列方向暗剖面 → 阈值判断 → 找到内容与黑边的分界。

### 步骤

1. **暗阈值**（固定）
   ```
   dark_thr = max_val × 0.076     # 全量程的 7.6%
   ```
   `max_val` 根据位深度自适应（uint16 → 65535）。片基黑边亮度各帧一致，不再按画面亮度调节。

2. **暗剖面**：每列 `(pixel < dark_thr)` 占比 → GaussianBlur 平滑

3. **比例阈值**：统一使用固定值 `0.40`，列和行方向相同。两个方向用保守值，宁可多留黑边也不误裁内容。检测不出的帧由跨帧验证 + 推断修正。

4. **扫描内容边界**：从左右向内扫，找第一个连续 8 列暗比例低于阈值的列，加 6px 余量。代码使用严格小于（`proj < thr`），效果与 ≤ 一致。

---

## 二、跨帧验证 `_validate_frame_detections`

用内部帧（索引 `1..N-2`）的一致性验证各帧检测结果。

### 统计量（全部用中位数，防离群值污染）

- `median_width` — 内部帧内容宽度中位数
- `avg_left_margin` / `avg_right_margin` — 内部帧左/右黑边宽度中位数

### 内部帧验证

任一条件满足 → `valid=False`：

| 条件 | 阈值 | 含义 |
|------|:----:|------|
| 总裁切量 < 10px | — | 未检测到黑边（如暗帧） |
| 内容宽度偏差 | `\|fw - median_w\| / median_w > 5%` | 宽度异常 |
| 左黑边偏差 | `\|left_m - avg_left\| > avg_left` | 左侧偏离 >100% |
| 右黑边偏差 | `\|right_m - avg_right\| > avg_right` | 右侧偏离 >100% |

### 首末帧验证

优先级顺序：

| 条件 | 动作 | 典型场景 |
|------|------|---------|
| `fw > median_w × 1.02` | `valid = False` | 包含邻域黑带 |
| 首帧且 `right_m > avg_right × 2.0` | `valid = False` | 右侧异常偏亮 |
| 末帧且 `left_m > avg_left × 2.0` | `valid = False` | 左侧异常偏亮 |
| 物理切割且 `left_m == 0` / `right_m == 0` | `valid = True` | 缺侧黑边严格检查 |
| `fw < median_w × 0.975` | `valid = False` | 内容偏窄 |
| 其他 | `valid = True` | — |

> **注意**：物理切割帧残留侧黑边 > 0 时被标记为 invalid，转由 `_infer_frame_bounds` 用 right_margin/left_margin 修正。

---

## 三、推断裁剪 `_infer_frame_bounds`

某帧 `valid=False` 时，用邻近正确帧推算裁切边界。

### 参数

- `crop_w` — 目标裁切宽度

### 策略

```
若左侧参考帧更近:
  x1 = x1(frame[i-j])  → 右边界对齐 → x0 = x1 - crop_w
若右侧参考帧更近:
  x0 = x0(frame[i+k])  → 左边界对齐 → x1 = x0 + crop_w

物理切割首帧（各帧 raw_w 不同）:
  right_margin = w_ref - x1_ref        # 参考帧右侧黑边
  x1 = w_i - right_margin              # 本帧右边界
  x0 = x1 - crop_w

物理切割末帧（各帧 raw_w 不同）:
  left_margin = x0_ref                 # 参考帧左侧黑边
  x0 = left_margin                      # 本帧左边界
  x1 = x0 + crop_w
```

### 故障保护

- 推断结果 clamp 到 `[0, w-crop_w]`
- 无邻近正确帧时回退到内部帧 x0 中位数

---

## 四、两种裁切模式

### 4.1 Per-frame `_compute_perframe_trim_bounds`

```
裁切尺寸 = median_w
for each frame i:
  valid且首末帧 → 保留原检测
  not valid → 推断 x0, 切 median_w
  其他 → 保留原检测
```

无统一宽度约束。

### 4.2 Uniform `_compute_uniform_trim`

```
crop_w = 内部帧内容宽中位数（偶数选偏大）
cy0/cy1 = 行方向 y0/y1 中位数

for each frame i:
  not valid → 推断 x0/x1, 标记 valid
  首末 valid  → 保留原检测（裁剪侧可能不对称）
  其他 valid  → 从检测 x0 切 crop_w 宽度
                 if x0 + crop_w ≤ w:
                   x1 = x0 + crop_w  # 正常
                 else:
                   # 溢出：右对齐
                   x1 = orig_x1
                   x0 = max(0, x1 - crop_w)
```

#### 溢出保护

当前代码采用简洁的 2 分支处理：

| 条件 | 处理 |
|------|------|
| `x0 + crop_w ≤ w` | 正常切统一宽度 |
| `x0 + crop_w > w` | 右对齐：`x1 = orig_x1`, `x0 = max(0, x1 - crop_w)` |

无额外黑边判断分支。因物理切割导致帧宽不足 `crop_w` 时，右对齐可能仍不足，在保存阶段由 `TRIM_MIN_SIZE` 保护回退为原图。

> **注意**：per-frame 模式内帧检测使用 `pad=TRIM_PAD`（6px），uniform 模式使用 `pad=0`。这是因为 uniform 模式下最终使用统一行方向中位数，各帧原始像素级偏移需消除以减少行方向不一致。

---

## 附：detect_frame_boundaries 返回值说明

`detect_frame_boundaries` 返回的 `period` 来自 `_estimate_period()`（自相关周期初估值）。实际切割间距为校准后值：

```
calib_period = (last_cut - first_cut) / (num_frames - 2)
```

当存在累积漂移时，两者可能不同。例如 Picture 004：返回 period=3202，校准后实际间距=3277。

---

## 五、验证结果

### 图像系列（内容宽度 2288~2323px）

| 测试 | uniform CV | 特殊处理 |
|------|:----------:|----------|
| 图像001 段1 | **0.0000** | 帧1/2 推断修正（right_margin对齐） |
| 图像001 段2 | **0.0024** | 帧1/5/6 推断修正 |
| 图像002 段1 | **0.0024** | 帧1物理切割 + 右对齐 |
| 图像002 段2 | **0.0002** | — |
| 图像003 段1 | **0.0000** | 帧4~6推断 + 末帧右对齐 |
| 图像003 段2 | **0.0000** | 全部推断，完全一致 |

### Picture 系列（内容宽度 2970~3127px）

| 测试 | 说明 |
|------|------|
| Picture002 | **CV=0.0024**，帧1物理切割+右对齐，帧6保留原检测 |
| Picture003 | **CV=0.0024**，帧1/6物理切割保留单侧 |

---

## 六、关键修复记录

| 问题 | 根因 | 修复 |
|------|------|------|
| 暗帧内容被误裁 | ratio_base 过低(0.50) | 极暗帧用 0.70 高阈值 |
| 首帧偏移 | infer 用黑带周期而非帧间距 | 改用 cut_spacing |
| 框架无法容纳 crop_w | 溢出保护覆盖不全 | 分 4 种情况处理（后续简化为 2 分支右对齐） |
| 物理切割误判 | `period × 0.9` 不够精确 | `cut_spacing × 0.95` |
| 首末帧边界异常 | 只检查内容宽度 | 加边界位置检查 |
| 边缘统计量被污染 | 均值含离群值 | 改用中位数 |
| 物理切割首帧偏右 | 绝对 x1 对齐(各帧 raw_w 不同) | right_margin 对齐 |
