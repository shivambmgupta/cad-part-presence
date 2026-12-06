"""
CAD-vs-Real part presence checker
=================================

Inputs (one view):
  * CAD render         (e.g. FG_00.png)
  * Real photo         (e.g. BG_00_TestImage.png)
  * Stencil mask       (e.g. Mask_00_00.bmp)  - pixel value = part StencilValue
  * Part map JSON      (e.g. 0000.json)       - {"<mask file>": [{"Name", "StencilValue"}, ...]}

Pipeline
  1. Load + normalise inputs (mask channel auto-detected, JSON keyed by mask name).
  2. Register real -> CAD frame (ECC on gradient images, SIFT+RANSAC fallback).
  3. For every part visible in the mask, score evidence that it exists in the photo:
       a. edge evidence: share of the part's CAD edges with a clear photo gradient nearby (adaptive threshold)
       b. coverage     : the same, per angular sector - catches partly missing / cut-off parts
       c. shape        : straight-edge evidence for prismatic parts (hex heads), rotation-invariant
       d. offset       : best local fit shift (input for the location check of Problem 2)
       e. deep sim     : (optional) DINOv2 patch-feature cosine similarity, when torch is available
     Combined into one confidence in [0, 1].
  4. Decide PRESENT / ABSENT / UNCERTAIN / NOT_VISIBLE and render overlays + report.

Usage
  python part_presence.py --cad FG_00.png --real BG_00_TestImage.png \
      --mask Mask_00_00.bmp --json 0000.json --out results/test1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from dataclasses import dataclass, asdict

import cv2
import numpy as np

# ----------------------------------------------------------------------------- config
WORK_W = 2016            # processing width (half of 4032) - plenty for parts of this size
MIN_VISIBLE_PX = 150     # at WORK_W; smaller visible area => cannot be judged from this view
EDGE_TOL_PX = 6          # registration tolerance (px at WORK_W)
MAX_SHIFT = 12           # local offset search radius (px at WORK_W)
N_SECTORS = 8
SHAPE_MIN_CAD = 1.0      # CAD straight-edge length (x part size) above which the shape check applies
ROUND_RESIDUAL = 0.02     # ellipse-fit residual separating round from polygonal silhouettes
SHAPE_RATIO = 0.4        # photo needs >= 40% of the CAD straight-edge length for full shape score
T_PRESENT = 0.55         # confidence >= this  -> PRESENT
T_ABSENT = 0.40          # confidence <  this  -> ABSENT (in between: UNCERTAIN)

COLORS = {               # BGR
    "PRESENT": (80, 200, 60),
    "ABSENT": (40, 40, 235),
    "UNCERTAIN": (0, 170, 255),
    "NOT_VISIBLE": (160, 160, 160),
}


@dataclass
class PartResult:
    stencil: int
    name: str
    group: str
    visible_px: int
    edge_score: float      # sector-averaged CAD-edge evidence in the photo
    coverage: float        # share of angular sectors with evidence (partial-loss detector)
    offset_dx: int         # best local fit offset, px at WORK_W (feeds the Problem-2 location check)
    offset_dy: int
    shape_score: float | None  # straight-edge (hex/prismatic) evidence vs CAD; None for round parts
    deep_sim: float | None
    confidence: float
    status: str
    bbox: tuple  # x, y, w, h in CAD/work frame


# ----------------------------------------------------------------------------- IO
def load_rgb(path: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    elif im.shape[2] == 4:
        im = im[..., :3]
    return im


def load_mask(path: str, stencil_values: set[int]) -> np.ndarray:
    """Return a single-channel label image. Picks the channel that best matches the JSON stencils."""
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 2:
        return m.astype(np.int32)
    best, best_hits = None, -1
    for c in range(min(3, m.shape[2])):
        u = set(np.unique(m[..., c]).tolist()) - {0}
        hits = len(u & stencil_values) - 0.01 * len(u - stencil_values)
        if hits > best_hits:
            best, best_hits = c, hits
    return m[..., best].astype(np.int32)


def load_parts(json_path: str, mask_path: str) -> list[dict]:
    with open(json_path) as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    key = os.path.basename(mask_path)
    if key in data:
        return data[key]
    # fall back: single entry, or match on stem
    stem = os.path.splitext(key)[0]
    for k, v in data.items():
        if os.path.splitext(k)[0] == stem:
            return v
    return next(iter(data.values()))


def resize_to(im, w, interp=cv2.INTER_AREA):
    h = int(round(im.shape[0] * w / im.shape[1]))
    return cv2.resize(im, (w, h), interpolation=interp)


# ----------------------------------------------------------------------------- registration
def _grad(gray):
    g = cv2.GaussianBlur(gray, (0, 0), 2)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return mag / (np.percentile(mag, 99.5) + 1e-6)


def register(real: np.ndarray, cad: np.ndarray, obj_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Warp `real` into the CAD frame. Returns (warped, H, method)."""
    s = 0.25
    cg = cv2.cvtColor(cv2.resize(cad, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY).astype(np.float32)
    rg = cv2.cvtColor(cv2.resize(real, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY).astype(np.float32)
    roi = cv2.resize(obj_mask.astype(np.uint8), (cg.shape[1], cg.shape[0]), interpolation=cv2.INTER_NEAREST)
    roi = cv2.dilate(roi, np.ones((25, 25), np.uint8))
    S = np.diag([1 / s, 1 / s, 1]).astype(np.float64)
    Si = np.linalg.inv(S)

    # 1) ECC on gradient magnitude - works across render/photo appearance gap when roughly aligned
    try:
        warp = np.eye(3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
        cc, warp = cv2.findTransformECC(_grad(cg), _grad(rg), warp, cv2.MOTION_HOMOGRAPHY, crit, roi, 5)
        H_small = warp.astype(np.float64)
        H = S @ H_small @ Si
        shift = np.abs(H_small - np.eye(3)).max()
        if cc > 0.3 and shift < 0.5:
            h, w = cad.shape[:2]
            # ECC warp maps CAD coords -> real coords, so sample with the inverse-map flag
            out = cv2.warpPerspective(real, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            return out, H, f"ECC homography (cc={cc:.2f})"
    except cv2.error:
        pass

    # 2) SIFT + RANSAC fallback for larger viewpoint differences
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(cg.astype(np.uint8), roi)
    k2, d2 = sift.detectAndCompute(rg.astype(np.uint8), None)
    if d1 is not None and d2 is not None and len(k1) > 8 and len(k2) > 8:
        m = cv2.BFMatcher().knnMatch(d1, d2, k=2)
        good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < 0.75 * b.distance]
        if len(good) >= 12:
            p1 = np.float32([k1[g.queryIdx].pt for g in good])
            p2 = np.float32([k2[g.trainIdx].pt for g in good])
            Hs, inl = cv2.findHomography(p2, p1, cv2.RANSAC, 4.0)
            if Hs is not None and inl.sum() >= 10:
                H = S @ Hs @ Si
                h, w = cad.shape[:2]
                return cv2.warpPerspective(real, H, (w, h)), H, f"SIFT+RANSAC ({int(inl.sum())} inliers)"
    return real.copy(), np.eye(3), "identity (inputs assumed pre-aligned)"


# ----------------------------------------------------------------------------- evidence
def _edges(img_bgr, lo, hi):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.bilateralFilter(g, 7, 40, 7)
    return cv2.Canny(g, lo, hi)


class DeepFeatures:
    """Optional DINOv2 patch features (used when torch + hub weights are available, e.g. in Colab)."""

    def __init__(self):
        import torch  # noqa
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(self.dev).eval()

    def patch_feats(self, bgr, size=896):
        t = self.torch
        im = cv2.cvtColor(cv2.resize(bgr, (size, size * bgr.shape[0] // bgr.shape[1] // 14 * 14)),
                          cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        im = (im - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        x = t.from_numpy(im.transpose(2, 0, 1)).float()[None].to(self.dev)
        with t.no_grad():
            f = self.model.forward_features(x)["x_norm_patchtokens"][0]
        gh, gw = x.shape[2] // 14, x.shape[3] // 14
        f = t.nn.functional.normalize(f, dim=-1).reshape(gh, gw, -1).cpu().numpy()
        return f


def _grad_raw(bgr, sigma=1.5):
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), sigma)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))


def part_group(name: str) -> str:
    """'M10_nuts_3' -> 'M10_nuts', 'hex nut ..._BRep_1.019' -> 'hex nut ..._BRep_1'"""
    return re.sub(r"[_.]?\d+$", "", name)


def _is_prismatic(reg) -> bool:
    """True if the part's silhouette is polygonal (hex head, nut, plate) rather than round (washer).
    Test: residual of an ellipse fit to the outer contour (a circle in perspective is an ellipse)."""
    cnts, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return False
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 20:
        return False
    (cx, cy), (ax1, ax2), ang = cv2.fitEllipse(c)
    pts = c.reshape(-1, 2).astype(np.float64) - (cx, cy)
    t = np.deg2rad(ang)
    u = pts[:, 0] * np.cos(t) + pts[:, 1] * np.sin(t)
    w = -pts[:, 0] * np.sin(t) + pts[:, 1] * np.cos(t)
    rho = np.sqrt((u / (ax1 / 2)) ** 2 + (w / (ax2 / 2)) ** 2)   # 1.0 on the ellipse
    return float(np.std(rho)) > ROUND_RESIDUAL


def _straight_edge_len(img, reg, others=None):
    """Total length of long straight edge segments inside a part, relative to its size.
    Rotation-invariant evidence for prismatic shapes (hex heads, nuts, plate edges).
    Circular parts (washers) score ~0 in CAD too and are then exempt from this check."""
    x, y, w, h = cv2.boundingRect(reg)
    pad = 10
    x0, y0 = max(0, x - pad), max(0, y - pad)
    crop = cv2.cvtColor(img[y0:y + h + pad, x0:x + w + pad], cv2.COLOR_BGR2GRAY)
    z = cv2.dilate(reg, np.ones((9, 9), np.uint8))
    if others is not None:          # never borrow straight edges from neighbouring parts
        z[others] = 0
    z = z[y0:y + h + pad, x0:x + w + pad]
    e = cv2.Canny(cv2.GaussianBlur(crop, (0, 0), 1.2), 20, 60)
    e[z == 0] = 0
    L = cv2.HoughLinesP(e, 1, np.pi / 180, 15, minLineLength=max(8, int(0.25 * max(w, h))), maxLineGap=4)
    if L is None:
        return 0.0
    L = L.reshape(-1, 4)
    return float(np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1]).sum() / max(w, h))


def score_parts(cad, real, labels, parts, deep: "DeepFeatures | None" = None) -> list[PartResult]:
    e_cad = _edges(cad, 30, 90)
    gr = _grad_raw(real)
    tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_TOL_PX + 1,) * 2)
    gr_max = cv2.dilate(gr, tol)
    real_lab = cv2.cvtColor(real, cv2.COLOR_BGR2LAB)
    ring_k_in = np.ones((9, 9), np.uint8)
    ring_k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    H, W = labels.shape

    fc = fr = None
    if deep is not None:
        fc, fr = deep.patch_feats(cad), deep.patch_feats(real)

    out: list[PartResult] = []
    for p in parts:
        v, name = int(p["StencilValue"]), p["Name"]
        reg = (labels == v).astype(np.uint8)
        n = int(reg.sum())
        x, y, w, h = cv2.boundingRect(reg) if n else (0, 0, 0, 0)
        if n < MIN_VISIBLE_PX:
            out.append(PartResult(v, name, part_group(name), n, 0, 0, 0, 0, None, None, 0, "NOT_VISIBLE", (x, y, w, h)))
            continue

        # CAD edge pixels of this part (+ its silhouette outline)
        zone = cv2.dilate(reg, np.ones((7, 7), np.uint8)).astype(bool)
        outline = cv2.morphologyEx(reg, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        ey, ex = np.nonzero(((e_cad > 0) & zone) | outline)

        # adaptive threshold: gradient must clearly beat the photo's surface texture around the part
        ring = cv2.dilate(reg, ring_k_out).astype(bool) & ~cv2.dilate(reg, ring_k_in).astype(bool)
        floor = float(np.median(gr[ring])) if ring.any() else float(np.median(gr))
        thr = max(3.0 * floor, 6.0)
        strong = (gr_max > thr)

        # (1) local offset search: where does the CAD edge pattern best fit in the photo?
        best = (-1.0, 0, 0)
        for dy in range(-MAX_SHIFT, MAX_SHIFT + 1, 2):
            yy = ey + dy
            ok_y = (yy >= 0) & (yy < H)
            for dx in range(-MAX_SHIFT, MAX_SHIFT + 1, 2):
                xx = ex + dx
                ok = ok_y & (xx >= 0) & (xx < W)
                if not ok.any():
                    continue
                s = strong[yy[ok], xx[ok]].mean()
                if s > best[0] + 0.02 or (abs(s - best[0]) <= 0.02 and dx * dx + dy * dy < best[1] ** 2 + best[2] ** 2):
                    best = (max(s, best[0]), dx, dy)
        _, odx, ody = best

        # (2) sector-wise edge recall at that offset - catches *partly* missing parts
        cx, cy = ex.mean(), ey.mean()
        ang = ((np.arctan2(ey - cy, ex - cx) + np.pi) / (2 * np.pi) * N_SECTORS).astype(int) % N_SECTORS
        yy, xx = np.clip(ey + ody, 0, H - 1), np.clip(ex + odx, 0, W - 1)
        hit = strong[yy, xx]
        sec = [hit[ang == k].mean() for k in range(N_SECTORS) if (ang == k).sum() >= 5]
        edge = float(np.mean(sec)) if sec else 0.0
        coverage = float(np.mean(np.array(sec) > 0.5)) if sec else 0.0

        # (3) shape check from CAD: if the CAD part has straight edges (hex head, nut), the photo must too
        reg_s = np.roll(np.roll(reg, ody, 0), odx, 1)
        s_cad = _straight_edge_len(cad, reg)
        shape = None
        if _is_prismatic(reg) and s_cad >= SHAPE_MIN_CAD:
            # measured on the unshifted region: the offset search must not be allowed to 'look away' from damage
            shape = round(min(1.0, _straight_edge_len(real, reg) / (SHAPE_RATIO * s_cad)), 3)

        ds = None
        if fc is not None:
            gh, gw = fc.shape[:2]
            rs = cv2.resize(reg_s.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.3
            if not rs.any():
                rs[min(gh - 1, int((cy + ody) * gh / H)), min(gw - 1, int((cx + odx) * gw / W))] = True
            ds = round(float((fc[rs] * fr[rs]).sum(-1).mean()), 3)

        out.append(PartResult(v, name, part_group(name), n, round(edge, 3), round(coverage, 3),
                              odx, ody, shape, ds, 0, "", (x, y, w, h)))

    # (4) fuse. Evidence is AND-like: a part is only PRESENT if its CAD structure is found
    #     (edge), on all sides (coverage) and, for prismatic parts, with the right shape.
    for r in out:
        if r.status == "NOT_VISIBLE":
            continue
        terms = [(0.6, r.edge_score), (0.15, r.coverage)]
        if r.shape_score is not None:
            terms.append((0.25, r.shape_score))
        if r.deep_sim is not None:
            terms.append((0.25, max(r.deep_sim, 0.0)))
        conf = sum(w * s for w, s in terms) / sum(w for w, _ in terms)
        gates = [r.edge_score, r.coverage + 0.2] + ([r.shape_score + 0.05] if r.shape_score is not None else [])
        conf = min(conf, min(gates))
        r.confidence = round(conf, 3)
        r.status = "PRESENT" if conf >= T_PRESENT else "ABSENT" if conf < T_ABSENT else "UNCERTAIN"
    return out


# ----------------------------------------------------------------------------- visualisation
def _draw(img, labels, results, show=("PRESENT", "ABSENT", "UNCERTAIN"), fill=0.35):
    canvas = img.copy()
    over = img.copy()
    for r in results:
        if r.status not in show:
            continue
        reg = (labels == r.stencil).astype(np.uint8)
        over[reg > 0] = COLORS[r.status]
    canvas = cv2.addWeighted(over, fill, canvas, 1 - fill, 0)
    for r in results:
        if r.status not in show:
            continue
        reg = (labels == r.stencil).astype(np.uint8)
        cnts, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnts, -1, COLORS[r.status], 3 if r.status == "ABSENT" else 2)
        x, y, w, h = r.bbox
        tag = str(r.stencil)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
        cv2.rectangle(canvas, (x, y - th - 12), (x + tw + 12, y), COLORS[r.status], -1)
        cv2.putText(canvas, tag, (x + 6, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
    return canvas


def _banner(img, text, color=(40, 40, 40)):
    bar = np.full((70, img.shape[1], 3), color, np.uint8)
    cv2.putText(bar, text, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    return np.vstack([bar, img])


def _legend(width, rows):
    """rows: list of (color, text). Renders a strip listing parts under a figure."""
    if not rows:
        rows = [((120, 120, 120), "none")]
    h = 30 + 46 * len(rows)
    bar = np.full((h, width, 3), 25, np.uint8)
    for i, (col, txt) in enumerate(rows):
        y = 40 + 46 * i
        cv2.rectangle(bar, (20, y - 24), (48, y + 4), col, -1)
        cv2.putText(bar, txt, (64, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 235, 235), 2, cv2.LINE_AA)
    return bar


def render_outputs(cad, real_w, labels, results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pres = [r for r in results if r.status == "PRESENT"]
    absn = [r for r in results if r.status in ("ABSENT", "UNCERTAIN")]

    # 1) parts present in BOTH CAD and real
    a = _banner(_draw(cad, labels, results, ("PRESENT",)), f"CAD - parts present ({len(pres)})")
    b = _banner(_draw(real_w, labels, results, ("PRESENT",)), f"REAL - parts present ({len(pres)})")
    cv2.imwrite(os.path.join(out_dir, "1_present_cad_vs_real.jpg"), np.hstack([a, b]), [cv2.IMWRITE_JPEG_QUALITY, 88])

    # 2) parts absent from the real image (highlighted on both, so you see what should be there)
    a = _banner(_draw(cad, labels, results, ("ABSENT", "UNCERTAIN"), 0.55), "CAD - expected part")
    b = _banner(_draw(real_w, labels, results, ("ABSENT", "UNCERTAIN"), 0.55),
                f"REAL - missing ({sum(r.status == 'ABSENT' for r in results)}) / uncertain "
                f"({sum(r.status == 'UNCERTAIN' for r in results)})")
    fig = np.hstack([a, b])
    fig = np.vstack([fig, _legend(fig.shape[1], [(COLORS[r.status], f"#{r.stencil}  {r.name}   -  {r.status}  (confidence {r.confidence:.2f})")
                                                 for r in sorted(absn, key=lambda r: r.stencil)])])
    cv2.imwrite(os.path.join(out_dir, "2_absent_in_real.jpg"), fig, [cv2.IMWRITE_JPEG_QUALITY, 88])

    # 3) close-ups of every absent / uncertain part: CAD crop | real crop
    stale = os.path.join(out_dir, "3_absent_closeups.jpg")
    if os.path.exists(stale):
        os.remove(stale)
    tiles = []
    for r in absn:
        x, y, w, h = r.bbox
        pad = int(max(w, h) * 0.6) + 10
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(cad.shape[1], x + w + pad), min(cad.shape[0], y + h + pad)
        reg = (labels[y0:y1, x0:x1] == r.stencil).astype(np.uint8)
        cnts, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cc, rc = cad[y0:y1, x0:x1].copy(), real_w[y0:y1, x0:x1].copy()
        for im in (cc, rc):
            cv2.drawContours(im, cnts, -1, COLORS[r.status], 2)
        pair = np.hstack([cv2.resize(cc, (240, 240)), cv2.resize(rc, (240, 240))])
        cap = np.full((34, 480, 3), 30, np.uint8)
        cv2.putText(cap, f"#{r.stencil} {r.name[:30]}  conf={r.confidence:.2f}", (6, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[r.status], 1, cv2.LINE_AA)
        tiles.append(np.vstack([cap, pair]))
    if tiles:
        cols = 3
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        cv2.imwrite(os.path.join(out_dir, "3_absent_closeups.jpg"), np.vstack(rows))

    # 4) machine-readable report
    with open(os.path.join(out_dir, "report.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        wr.writeheader()
        for r in sorted(results, key=lambda r: r.stencil):
            wr.writerow(asdict(r))
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)


# ----------------------------------------------------------------------------- main
def run(cad_p, real_p, mask_p, json_p, out_dir, use_deep=False, verbose=True):
    parts = load_parts(json_p, mask_p)
    cad = load_rgb(cad_p)
    real = load_rgb(real_p)
    labels = load_mask(mask_p, {int(p["StencilValue"]) for p in parts})

    # common working resolution (CAD frame defines geometry)
    cad = resize_to(cad, WORK_W)
    real = resize_to(real, WORK_W) if real.shape[1] != WORK_W else real
    labels = cv2.resize(labels.astype(np.uint16), (cad.shape[1], cad.shape[0]),
                        interpolation=cv2.INTER_NEAREST).astype(np.int32)

    real_w, H, method = register(real, cad, labels > 0)

    deep = None
    if use_deep:
        try:
            deep = DeepFeatures()
        except Exception as e:  # torch missing / no internet
            print(f"[deep features disabled: {e}]")

    results = score_parts(cad, real_w, labels, parts, deep)
    render_outputs(cad, real_w, labels, results, out_dir)

    if verbose:
        print(f"registration: {method}")
        print(f"{'#':>3} {'part':<40} {'px':>6} {'edge':>5} {'cov':>4} {'shape':>5} {'dx,dy':>8} {'conf':>5}  status")
        for r in sorted(results, key=lambda r: r.stencil):
            sib = "  -  " if r.shape_score is None else f"{r.shape_score:5.2f}"
            print(f"{r.stencil:>3} {r.name[:40]:<40} {r.visible_px:>6} {r.edge_score:>5.2f} {r.coverage:>4.2f} "
                  f"{sib} {f'{r.offset_dx},{r.offset_dy}':>8} {r.confidence:>5.2f}  {r.status}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cad", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--deep", action="store_true", help="add DINOv2 similarity (needs torch)")
    a = ap.parse_args()
    run(a.cad, a.real, a.mask, a.json, a.out, a.deep)
