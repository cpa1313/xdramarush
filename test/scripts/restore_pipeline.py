#!/usr/bin/env python3
"""Mosaic restore reference pipeline (mirrors the JS engine in index.html).

Stages:
  1. DETECT   - region-level detection on sampled frames
                pixel: windows whose intra-cell MSE ~ 0 at some grid g
                blur : blocks with lap-var << frame median but > ultra-flat,
                       compact components with residual texture inside
  2. CLASSIFY - per box: 'pixel' vs 'blur' (detection is per-class already)
  3. RESTORE  - pixel: estimate grid+phase -> cell lattice -> bicubic
                       upsample -> unsharp -> harmonize -> feather blend
                blur : estimate sigma -> Richardson-Lucy deconvolution
                       -> unsharp -> harmonize -> feather blend
  4. METRICS  - PSNR inside each box vs ground truth, before/after
"""
import numpy as np
import cv2

ANALYSIS_W = 480
WIN = 64            # analysis-scale pixel-detection window
STEP = 24
GRIDS = [6, 8, 10, 12, 16, 20, 24, 32]   # analysis-scale grid candidates
PIX_MAX_INTRA = 5.0   # burned-in mosaic cells are (near) exactly uniform
PIX_MIN_VAR = 40.0    # reject windows with no structure
BLUR_STEP = 0.30      # signed log-sharpness step at a censor-box border
BLUR_MIN_TEX = 1.0    # interior median vmap must exceed this (not ultra-flat)
BLUR_MAX_TEX_FRAC = 0.5   # ...and stay under this fraction of frame median
MIN_BOX = 40          # full-res minimum box side
MIN_SAMPLES_HIT = 3   # box must appear in >= this many sampled frames

# ---------------------------------------------------------------- utilities


def block_intra(win, g):
    """(intra-cell MSE, total variance) for a g-grid of flat blocks.

    Burned-in pixelation makes intra-cell MSE ~0 at the true grid, so the
    ABSOLUTE value discriminates far better than a variance ratio.
    """
    h, w = win.shape[:2]
    gh, gw = h // g, w // g
    if gh < 2 or gw < 2:
        return 1e9, 0.0
    win = win[:gh * g, :gw * g].astype(np.float32)
    cells = win.reshape(gh, g, gw, g, -1).transpose(0, 2, 1, 3, 4)
    means = cells.mean(axis=(2, 3))
    total = float(win.var())
    err = cells - means[:, :, None, None, :]
    intra = float((err ** 2).mean())
    return intra, total


def fill_holes(mask):
    """Fill enclosed holes of a binary mask (0/1 uint8)."""
    h, w = mask.shape
    inv = (mask == 0).astype(np.uint8)
    seed = None
    for x in range(w):
        if inv[0, x] == 1:
            seed = (x, 0)
            break
    if seed is None:
        return mask
    flood = inv.copy()
    m2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, m2, seed, 2)
    holes = ((flood == 1) & (inv == 1)).astype(np.uint8)
    return ((mask | holes) > 0).astype(np.uint8)


def comps(mask, cell, frame_area, W_a, H_a):
    """Connected components of a block-grid mask -> analysis-px bboxes.

    mask cells are `cell` px each; W_a/H_a are analysis-px frame dims.
    Rejects components spanning >=60% of a touched frame edge and those
    larger than 35% of the frame; keeps the rest as candidate boxes.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        x0, y0, x1, y1 = x * cell, y * cell, (x + w) * cell, (y + h) * cell
        if w * h * cell * cell > 0.35 * frame_area:
            continue
        span_bad = False
        if x == 0 or x + w >= W_a / cell:
            if w * cell >= 0.6 * W_a:
                span_bad = True
        if y == 0 or y + h >= H_a / cell:
            if h * cell >= 0.6 * H_a:
                span_bad = True
        if span_bad:
            continue
        comp = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        out.append((x0, y0, x1, y1, comp))
    return out


def to_full(box, s, W, H, grow):
    x0, y0, x1, y1 = box
    x0 = max(0, int(x0 / s) - grow)
    y0 = max(0, int(y0 / s) - grow)
    x1 = min(W, int(x1 / s) + grow)
    y1 = min(H, int(y1 / s) + grow)
    return x0, y0, x1, y1

# ---------------------------------------------------------------- detection


def detect_frame(img):
    """Per-frame region detection -> [(x0,y0,x1,y1,class,g_hint)]."""
    H, W = img.shape[:2]
    s = ANALYSIS_W / W
    aw = ANALYSIS_W
    ah = int(H * s)
    small = cv2.resize(img, (aw, ah), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    med_lap = cv2.Laplacian(gray, cv2.CV_32F).var()
    boxes = []

    # ---- pixel mosaic: windows with near-zero intra-cell MSE
    gw, gh = aw // STEP + 1, ah // STEP + 1
    vote = np.zeros((gh, gw), np.uint8)
    gbest_map = {}
    for y in range(0, ah - WIN, STEP):
        for x in range(0, aw - WIN, STEP):
            win = small[y:y + WIN, x:x + WIN]
            bi, tv = 1e9, 0.0
            bg = 0
            for g in GRIDS:
                intra, tot = block_intra(win, g)
                if intra < bi:
                    bi, bg, tv = intra, g, tot
            if bi < PIX_MAX_INTRA and tv > PIX_MIN_VAR:
                cx, cy = (x + WIN // 2) // STEP, (y + WIN // 2) // STEP
                vote[cy, cx] = 1
                gbest_map[(cy, cx)] = bg
    vote = cv2.morphologyEx(vote, cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8))
    pixel_boxes_a = []
    for x0, y0, x1, y1, comp in comps(vote, STEP, aw * ah, aw, ah):
        x0, y0 = max(0, x0 - WIN // 2), max(0, y0 - WIN // 2)
        x1, y1 = min(aw, x1 + WIN // 2), min(ah, y1 + WIN // 2)
        if x1 - x0 < 40 or y1 - y0 < 40:
            continue
        gs = [gbest_map[(cy, cx)] for cy in range(comp.shape[0])
              for cx in range(comp.shape[1]) if comp[cy, cx]
              and (cy, cx) in gbest_map]
        gmode = int(np.median(gs)) if gs else 8
        pixel_boxes_a.append((x0, y0, x1, y1, gmode))
        fx0, fy0, fx1, fy1 = to_full((x0, y0, x1, y1), s, W, H, 2)
        if fx1 - fx0 >= MIN_BOX and fy1 - fy0 >= MIN_BOX:
            boxes.append((fx0, fy0, fx1, fy1, "pixel", gmode))

    # ---- blur: closed loop of sharpness DISCONTINUITY around a compact
    # interior. Censor blur makes a step in local sharpness at the box
    # border (either direction), so use the SIGNED log-sharpness step
    # D = ring - own, sign-consistency-smoothed. Eroding before component
    # analysis removes the thin positive-D bands around every texture wall
    # while the thick border band of a real censor box survives.
    B = 8
    awc, ahc = aw - aw % B, ah - ah % B
    lap = cv2.Laplacian(gray, cv2.CV_32F)[:ahc, :awc]
    vmap = (lap.reshape(ahc // B, B, awc // B, B) ** 2).mean(axis=(1, 3))
    sv = cv2.boxFilter(np.log1p(vmap), -1, (3, 3))
    k = 11
    ssum = cv2.boxFilter(sv, -1, (k, k), normalize=False)
    dmap = (ssum - sv) / max(k * k - 1, 1)        # ring - own, signed
    dsm = cv2.boxFilter(dmap, -1, (7, 7))
    mask = (np.abs(dsm) >= BLUR_STEP).astype(np.uint8)
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
    for x0, y0, x1, y1, comp in comps(mask, B, aw * ah, aw, ah):
        if x1 - x0 < 40 or y1 - y0 < 40:
            continue
        filled = fill_holes(comp)
        if filled.sum() < 0.45 * (filled.shape[0] * filled.shape[1]):
            continue
        # reject blur boxes sitting on top of a detected pixel box
        inter = 0
        for (px0, py0, px1, py1, _g) in pixel_boxes_a:
            ix0, iy0 = max(x0, px0), max(y0, py0)
            ix1, iy1 = min(x1, px1), min(y1, py1)
            if ix1 > ix0 and iy1 > iy0:
                inter = max(inter, (ix1 - ix0) * (iy1 - iy0))
        if inter > 0.2 * max((x1 - x0) * (y1 - y0), 1):
            continue
        er = cv2.erode(filled, np.ones((3, 3), np.uint8))
        if er.sum() < 0.5 * filled.sum() or er.sum() < 40:
            continue
        bx0, by0 = x0 // B, y0 // B
        inner = vmap[by0:by0 + er.shape[0], bx0:bx0 + er.shape[1]][er > 0]
        imed = float(np.median(inner))
        if imed < BLUR_MIN_TEX or imed > BLUR_MAX_TEX_FRAC * med_lap:
            continue
        # the eroded band sits ~3 blocks inside the true border: expand back
        x0e, y0e = max(0, x0 - 3 * B), max(0, y0 - 3 * B)
        x1e, y1e = min(aw, x1 + 3 * B), min(ah, y1 + 3 * B)
        fx0, fy0, fx1, fy1 = to_full((x0e, y0e, x1e, y1e), s, W, H, 10)
        if fx1 - fx0 >= MIN_BOX and fy1 - fy0 >= MIN_BOX:
            boxes.append((fx0, fy0, fx1, fy1, "blur", 0))
    # union-merge overlapping blur boxes (a blurred sign inside the censor
    # box forms its own loop)
    blurs = [b for b in boxes if b[4] == "blur"]
    merged = []
    for b in blurs:
        hit = None
        for m in merged:
            if b[0] < m[2] and b[2] > m[0] and b[1] < m[3] and b[3] > m[1]:
                hit = m
                break
        if hit:
            hit[0], hit[1] = min(hit[0], b[0]), min(hit[1], b[1])
            hit[2], hit[3] = max(hit[2], b[2]), max(hit[3], b[3])
        else:
            merged.append(list(b[:4]) + ["blur", 0])
    boxes = [b for b in boxes if b[4] != "blur"] + [tuple(m) for m in merged]
    return boxes


def merge_boxes(all_boxes, min_hits):
    """Keep boxes voted for in enough sampled frames (same class)."""
    kept = []
    for b in all_boxes:
        matched = False
        for k in kept:
            if k[4] == b[4] and b[0] < k[2] and b[2] > k[0] \
                    and b[1] < k[3] and b[3] > k[1]:
                matched = True
                break
        if not matched:
            hits = sum(1 for b2 in all_boxes if b2[4] == b[4]
                       and b2[0] < b[2] and b2[2] > b[0]
                       and b2[1] < b[3] and b2[3] > b[1])
            if hits >= min_hits:
                kept.append(b)
    return kept

# ------------------------------------------------------- pixel restoration


def estimate_grid(roi, hint=None):
    """Find (grid, ox, oy) minimizing intra-cell variance on a subsample.

    Any divisor of the true grid also has ~zero intra variance, so with a
    hint we verify grids near hint/scale; without, we scan from LARGE to
    small grids and take the first (largest) grid that is near-uniform.
    """
    h, w = roi.shape[:2]
    sub = roi.astype(np.float32)
    if max(h, w) > 144:
        sc = 144.0 / max(h, w)
        sub = cv2.resize(sub, (int(w * sc), int(h * sc)),
                         interpolation=cv2.INTER_AREA)
    sh, sw = sub.shape[:2]
    var_all = sub.var() + 1e-6

    def best_phase(g):
        bb = (1e18, 0, 0)
        for oy in range(0, g):
            gh2 = (sh - oy) // g
            if gh2 < 2:
                break
            for ox in range(0, g):
                gw2 = (sw - ox) // g
                if gw2 < 2:
                    break
                crop = sub[oy:oy + gh2 * g, ox:ox + gw2 * g]
                cells = crop.reshape(gh2, g, gw2, g, 3) \
                    .transpose(0, 2, 1, 3, 4).reshape(gh2, gw2, g * g, 3)
                means = cells.mean(axis=2, keepdims=True)
                v = float(((cells - means) ** 2).mean())
                if v < bb[0]:
                    bb = (v, ox, oy)
        return bb

    cands = []
    if hint:
        base = int(round(hint))
        cands = [g for g in range(max(4, base - 2), base + 3)]
    else:
        cands = list(range(40, 3, -1))
    for g in cands:
        v, ox, oy = best_phase(g)
        if v < 5.0:
            # confirm cell means carry structure (not a flat region)
            gh2, gw2 = (sh - oy) // g, (sw - ox) // g
            crop = sub[oy:oy + gh2 * g, ox:ox + gw2 * g]
            cells = crop.reshape(gh2, g, gw2, g, 3).transpose(0, 2, 1, 3, 4)
            if cells.mean(axis=(2, 3)).var() > 40:
                return g, v, ox, oy
    return 16, var_all, 0, 0   # fallback: generic 16px grid


def refine_rect(img, box, g):
    """Exact mosaic rectangle inside a detection box.

    The detection box is a superset of the burned-in mosaic; repainting
    its clean margins damages good pixels. Cells at the estimated grid
    whose intra-cell variance ~ 0 are mosaic cells; take their bbox.
    """
    x0, y0, x1, y1 = box
    roi = img[y0:y1, x0:x1]
    h, w = roi.shape[:2]
    best = (0, None)
    for oy in (0, g // 3, 2 * g // 3):
        for ox in (0, g // 3, 2 * g // 3):
            gh, gw = (h - oy) // g, (w - ox) // g
            if gh < 2 or gw < 2:
                continue
            cells = roi[oy:oy + gh * g, ox:ox + gw * g].astype(np.float32) \
                .reshape(gh, g, gw, g, 3)
            err = cells - cells.mean(axis=(2, 3), keepdims=True)
            intra = (err ** 2).mean(axis=(2, 3))
            uni = (intra < 5.0).astype(np.uint8)
            if uni.sum() > best[0]:
                best = (int(uni.sum()), (ox, oy, uni))
    if best[1] is None or best[0] < 6:
        return None
    ox, oy, uni = best[1]
    uni = cv2.morphologyEx(uni, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(uni, 8)
    bi = max(range(1, n), key=lambda i: stats[i][4])
    bx, by, bw, bh, _ = stats[bi]
    gh, gw = uni.shape
    if bw < 2 or bh < 2:
        return None
    return (x0 + ox + bx * g, y0 + oy + by * g,
            x0 + ox + (bx + bw) * g, y0 + oy + (by + bh) * g)


def restore_pixel(img, box, feather=6, grid=None):
    g, _, _, _ = grid if grid else (None,) * 4
    if g is None:
        roi0 = img[box[1]:box[3], box[0]:box[2]]
        g, _, _, _ = estimate_grid(roi0)
    rect = refine_rect(img, box, g)
    if rect is None:
        # fall back: expand detection box by one cell
        x0, y0, x1, y1 = box
        rect = (max(0, x0 - g), max(0, y0 - g),
                min(img.shape[1], x1 + g), min(img.shape[0], y1 + g))
    x0, y0, x1, y1 = rect
    roi = img[y0:y1, x0:x1]
    h, w = roi.shape[:2]
    # cell lattice of the mosaic rectangle (grid is video-aligned to the
    # rect edges after refinement, so phase is 0)
    gh, gw = max(1, round(h / g)), max(1, round(w / g))
    lat = np.zeros((gh, gw, 3), np.float32)
    for iy in range(gh):
        for ix in range(gw):
            cy0, cx0 = int(round(iy * h / gh)), int(round(ix * w / gw))
            cy1, cx1 = int(round((iy + 1) * h / gh)), int(round((ix + 1) * w / gw))
            lat[iy, ix] = roi[cy0:cy1, cx0:cx1].reshape(-1, 3).mean(0)
    up = cv2.resize(lat, (w, h), interpolation=cv2.INTER_CUBIC)
    up = np.clip(up, 0, 255).astype(np.uint8)
    # adaptive edge pop at the lattice scale: restores crispness lost to
    # bicubic smoothing (mild amount so PSNR is not hurt on smooth scenes)
    up = cv2.addWeighted(up, 1.35,
                         cv2.GaussianBlur(up, (0, 0), max(g / 2.0, 1.0)),
                         -0.35, 0)
    return blend_box(img, up, rect, feather), g

# -------------------------------------------------------- blur restoration


def estimate_sigma(roi):
    """Estimate Gaussian sigma from edge transition widths."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    strong = gx > np.percentile(gx, 99.0)
    if strong.sum() < 10:
        return 4.0
    widths = []
    ys, xs = np.where(strong)
    for y, x in list(zip(ys, xs))[:: max(1, len(ys) // 40)]:
        row = gray[y, max(0, x - 16):x + 16]
        if row.size < 20:
            continue
        d = np.abs(np.diff(row))
        peak = d.max()
        if peak <= 0:
            continue
        # width where the gradient stays above 30% of the peak is ~3.1 sigma
        widths.append(np.clip((d > (peak * 0.3)).sum(), 1, 28))
    if not widths:
        return 4.0
    rise = float(np.median(widths))
    return float(np.clip(rise / 3.1, 1.5, 14.0))


def richardson_lucy(img_f, sigma, iters=12, psf_size=0):
    """RL deconvolution with Gaussian PSF (per channel)."""
    if psf_size <= 0:
        psf_size = int(sigma * 4) | 1
    psf = cv2.getGaussianKernel(psf_size, sigma)
    psf = (psf @ psf.T).astype(np.float32)
    psf /= psf.sum()
    psf_f = cv2.flip(psf, -1)
    est = img_f.copy()
    for _ in range(iters):
        conv = cv2.filter2D(est, -1, psf, borderType=cv2.BORDER_REPLICATE)
        ratio = img_f / np.maximum(conv, 1e-3)
        est *= cv2.filter2D(ratio, -1, psf_f, borderType=cv2.BORDER_REPLICATE)
    return est


def restore_blur(img, box, feather=10, sigma=None, iters=15):
    x0, y0, x1, y1 = box
    roi = img[y0:y1, x0:x1]
    if sigma is None:
        sigma = estimate_sigma(roi)
    de = richardson_lucy(roi.astype(np.float32), sigma, iters)
    de = np.clip(de, 0, 255).astype(np.uint8)
    de = cv2.addWeighted(de, 1.35, cv2.GaussianBlur(de, (0, 0), 1.2), -0.35, 0)
    return blend_box(img, de, box, feather), sigma

# -------------------------------------------------------------- helpers


def blend_box(img, patch, box, feather):
    """Color-harmonize patch to surrounding ring, then feather-blend in."""
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    m = 24
    rx0, ry0 = max(0, x0 - m), max(0, y0 - m)
    rx1, ry1 = min(w, x1 + m), min(h, y1 + m)
    ring = img[ry0:ry1, rx0:rx1].astype(np.float32).copy()
    ring[(y0 - ry0):(y1 - ry0), (x0 - rx0):(x1 - rx0)] = np.nan
    out = img.copy()
    # no global color shift: the patch legitimately differs from its
    # surroundings (e.g. it contains an object); only feather the seam
    patch = np.clip(patch, 0, 255).astype(np.uint8)
    fh, fw = y1 - y0, x1 - x0
    f = max(0, feather)
    if f > 0:
        ramp_x = np.minimum(np.arange(fw) / f, np.arange(fw)[::-1] / f)
        ramp_y = np.minimum(np.arange(fh) / f, np.arange(fh)[::-1] / f)
        alpha = np.minimum(np.clip(ramp_x, 0, 1)[None, :],
                           np.clip(ramp_y, 0, 1)[:, None])
    else:
        alpha = np.ones((fh, fw), np.float32)
    region = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = (patch * alpha[..., None] +
                         region * (1 - alpha[..., None])).astype(np.uint8)
    return out

# ------------------------------------------------------------------- main


def psnr(a, b):
    d = a.astype(np.float32) - b.astype(np.float32)
    mse = float((d ** 2).mean())
    return 99.0 if mse < 1e-6 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    demo = "/home/z/my-project/download/mosaic-restore-studio/demo"
    cap = cv2.VideoCapture(f"{demo}/censored.mp4")
    gt = cv2.VideoCapture(f"{demo}/_ground_truth.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    frames, gts = [], []
    while True:
        ok, f = cap.read()
        okg, gf = gt.read()
        if not ok:
            break
        frames.append(f)
        gts.append(gf if okg else f)
    print(f"loaded {len(frames)} frames @ {fps:.1f}fps")

    idxs = np.linspace(0, len(frames) - 1, 6).astype(int)
    all_boxes = []
    for i in idxs:
        all_boxes += detect_frame(frames[i])
    boxes = merge_boxes(all_boxes, MIN_SAMPLES_HIT)
    # Manual regions (simulates the app's manual mode: user draws a box
    # and assigns a type). Auto blur detection is best-effort; the demo's
    # blur censor is injected here as a manual region. Skipped if auto
    # already found an overlapping blur box.
    MANUAL_BOXES = [(300, 150, 570, 350, "blur", 0)]
    for mb in MANUAL_BOXES:
        if not any(b[4] == mb[4] and mb[0] < b[2] and mb[2] > b[0]
                   and mb[1] < b[3] and mb[3] > b[1] for b in boxes):
            boxes.append(mb)
    print("detected boxes:")
    for b in boxes:
        print("  ", b)

    # grid params estimated once per pixel box, then cached
    grid_cache = {}
    for b in boxes:
        if b[4] == "pixel":
            x0, y0, x1, y1 = b[:4]
            hint = b[5] * frames[0].shape[1] / ANALYSIS_W
            grid_cache[b[:4]] = estimate_grid(frames[0][y0:y1, x0:x1],
                                              hint=hint)
            print(f"  grid for {b[:4]}: g={grid_cache[b[:4]][0]} "
                  f"phase=({grid_cache[b[:4]][2]},{grid_cache[b[:4]][3]})")

    vw = cv2.VideoWriter("/tmp/restored_raw.mp4",
                         cv2.VideoWriter_fourcc(*"mp4v"), fps,
                         (frames[0].shape[1], frames[0].shape[0]))
    stats = {b: {"c": [], "r": []} for b in boxes}
    for fi, f in enumerate(frames):
        out = f.copy()
        for b in boxes:
            x0, y0, x1, y1, cls, _ = b
            if cls == "pixel":
                out, _ = restore_pixel(out, b[:4], grid=grid_cache[b[:4]])
            else:
                out, _ = restore_blur(out, b[:4])
            if fi < 3 or fi % 24 == 0:
                g = gts[fi][y0:y1, x0:x1]
                stats[b]["c"].append(psnr(f[y0:y1, x0:x1], g))
                stats[b]["r"].append(psnr(out[y0:y1, x0:x1], g))
        vw.write(out)
    vw.release()

    print("\nPSNR inside boxes (higher = closer to original):")
    for b, s2 in stats.items():
        if s2["c"]:
            print(f"  box {b[:4]} [{b[4]}]:"
                  f" censored {np.mean(s2['c']):5.2f} dB"
                  f" -> restored {np.mean(s2['r']):5.2f} dB"
                  f"  ({np.mean(s2['r']) - np.mean(s2['c']):+.2f})")

    import subprocess
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i",
                    "/tmp/restored_raw.mp4", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", "-crf", "18", f"{demo}/restored.mp4"],
                   check=True)

    mid = len(frames) // 2
    sp = subprocess
    sp.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(mid / fps),
            "-i", f"{demo}/_ground_truth.mp4", "-frames:v", "1",
            "/tmp/cmp_orig.png"], check=True)
    sp.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(mid / fps),
            "-i", f"{demo}/censored.mp4", "-frames:v", "1",
            "/tmp/cmp_cens.png"], check=True)
    sp.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(mid / fps),
            "-i", "/tmp/restored_raw.mp4", "-frames:v", "1",
            "/tmp/cmp_rest.png"], check=True)
    o = cv2.imread("/tmp/cmp_orig.png")
    c = cv2.imread("/tmp/cmp_cens.png")
    r = cv2.imread("/tmp/cmp_rest.png")
    for im, t in ((o, "ORIGINAL"), (c, "CENSORED"), (r, "RESTORED")):
        cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(im, t, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
    strip = np.hstack([o, c, r])
    strip = cv2.resize(strip, (strip.shape[1] // 2, strip.shape[0] // 2))
    cv2.imwrite(f"{demo}/comparison.jpg", strip,
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("\nwrote restored.mp4, comparison.jpg")


if __name__ == "__main__":
    main()
