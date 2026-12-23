"""Bouquet of blooming roses - ultra-fine letter animation (pygame + numpy, text characters only).

Every pixel of the flower is a tiny text character. Esc or Q quits.
"""

import math
import os
import random
import time

import numpy as np
import pygame

COLS, ROWS = 336, 140
CELL_W, CELL_H = 4, 7
FONT_PX = 7
WIDTH, HEIGHT = COLS * CELL_W, ROWS * CELL_H
FPS = 30
ASPECT = CELL_H / CELL_W
S = 2.0                                   # geometry scale for the finer grid

BG = (9, 8, 12)
HEAD_X, HEAD_Y = COLS / 2.0, 42.0
BASE_X, BASE_Y = COLS / 2.0 + 14.0, ROWS - 1.0

RAMP = "@MWNQBR#DHKA8&%$GOPUZXSoaewcnuv*+=><~;:,.'`" + "/\\"
NR = len(RAMP)
NSH = NR - 2                              # last two glyphs are vein strokes only
GLOW_RAMP = ".`',:;"

PINK = (214, 150, 170)
PINK_BACK = (232, 182, 198)
SEPAL = (98, 140, 76)
HIP = (120, 144, 74)
GREEN_DARK = (32, 80, 50)
GREEN = (60, 140, 80)
GREEN_LIGHT = (134, 204, 132)
VEIN = (158, 210, 144)
DEW = (255, 250, 254)
STAMEN = (246, 206, 108)
HAZE = (56, 32, 54)
GLOWC = (255, 172, 212)
FLECKS = [(255, 196, 224), (244, 142, 186), (214, 92, 142)]
STEM_RED = (156, 72, 64)                 # reddish young growth
THORN = (178, 106, 80)
THORN_TIP = (226, 172, 126)

MATS = [PINK, PINK_BACK, GREEN_LIGHT, GREEN, GREEN_DARK, VEIN, SEPAL, HIP,
        DEW, STAMEN, HAZE, GLOWC] + FLECKS + [STEM_RED, THORN, THORN_TIP]
M_FACE, M_BACK, M_GLIGHT, M_GREEN, M_GDARK, M_VEIN, M_SEPAL, M_HIP, \
    M_DEW, M_STAMEN, M_HAZE, M_GLOW, M_FL0, M_FL1, M_FL2 = range(15)
M_SRED, M_THORN, M_TTIP = 15, 16, 17
_EX = [(170, 34, 52), (206, 80, 92), (214, 130, 112), (232, 170, 150),
       (236, 222, 204), (244, 236, 222), (160, 60, 110), (196, 110, 150),
       (104, 18, 40), (150, 44, 70), (222, 184, 96), (236, 212, 140),
       (150, 120, 86), (104, 74, 50), (214, 176, 190), (120, 22, 44),
       (196, 90, 110), (236, 236, 240), (112, 150, 134), (66, 102, 92)]
MATS += _EX
M_KRAFT, M_KRAFTD, M_TISSUE, M_RIB, M_RIBHI, M_BABY, M_EUCA, M_EUCAD = 30, 31, 32, 33, 34, 35, 36, 37
ROSE_MATS = {"pink": (M_FACE, M_BACK), "red": (18, 19), "coral": (20, 21), "cream": (22, 23),
             "magenta": (24, 25), "burgundy": (26, 27), "yellow": (28, 29)}
NLEV = 22
BMAX = 1.5

PALETTE = []
for c in MATS:
    for lv in range(NLEV):
        k = (lv + 1) / NLEV * BMAX
        PALETTE.append((min(255, int(c[0] * k)), min(255, int(c[1] * k)),
                        min(255, int(c[2] * k))))

# outermost -> innermost: (count, length, half width)
LAYERS = [
    (19, 29.0, 0.47), (17, 26.0, 0.46), (16, 23.0, 0.45), (14, 20.0, 0.44),
    (13, 17.0, 0.43), (11, 14.0, 0.44), (9, 11.0, 0.46), (8, 8.6, 0.50),
    (6, 6.2, 0.56), (5, 4.4, 0.64),
]
NLAY = len(LAYERS)
GOLDEN = 2.39996323
LIGHT = [-0.55, -0.835]                   # live key-light vector
FILL_DIR = (0.72, 0.30)


def drift_light(t):
    a = math.atan2(-0.835, -0.55) + 0.17 * math.sin(t * 0.21) + 0.05 * math.sin(t * 0.73)
    LIGHT[0], LIGHT[1] = math.cos(a), math.sin(a)

XS = np.arange(COLS, dtype=np.float32)
YS = np.arange(ROWS, dtype=np.float32)
_rng = np.random.default_rng(5)
GRAIN = (0.955 + 0.09 * _rng.random((ROWS, COLS))).astype(np.float32)


def lev(b):
    i = int(b / BMAX * NLEV)
    return 0 if i < 0 else (NLEV - 1 if i >= NLEV else i)


def ink_i(b):
    i = int((1.0 - min(1.0, b / BMAX)) * (NSH - 1))
    return 0 if i < 0 else (NSH - 1 if i >= NSH else i)


class Frame:
    """Two int grids: which character, and which palette colour."""

    def __init__(self):
        self.ch = np.full((ROWS, COLS), -1, dtype=np.int16)
        self.pal = np.zeros((ROWS, COLS), dtype=np.int16)

    def clear(self):
        self.ch.fill(-1)

    def put(self, x, y, ci, mat, b):
        if 0 <= x < COLS and 0 <= y < ROWS:
            self.ch[y, x] = ci
            self.pal[y, x] = mat * NLEV + lev(b)

    def empty(self, x, y):
        return 0 <= x < COLS and 0 <= y < ROWS and self.ch[y, x] < 0


class Petal:
    __slots__ = ("layer", "phi", "length", "width", "delay", "twist", "ruffle",
                 "seed", "lean", "ao")

    def __init__(self, layer, index, phi, length, width):
        self.layer = layer
        self.phi = phi
        self.length = length
        self.width = width
        self.delay = (layer / NLAY) * 0.74 + random.uniform(0.0, 0.05)
        self.twist = random.uniform(-0.28, 0.28)
        self.ruffle = random.uniform(0, math.tau)
        self.lean = random.uniform(0.84, 1.14)
        self.seed = index * 0.731
        self.ao = 1.0 - 0.06 * (layer / (NLAY - 1.0))

    def openness(self, bloom):
        return max(0.0, min(1.0, (bloom - self.delay) / 0.36))


def build_petals():
    petals, i = [], 0
    for layer, (count, length, width) in enumerate(LAYERS):
        for k in range(count):
            phi = i * GOLDEN + layer * 0.41 + k * (math.tau / count) * 0.12
            petals.append(Petal(layer, i, (length + random.uniform(-1.1, 1.1)) * 0 + phi,
                                (length + random.uniform(-1.1, 1.1)) * S, width))
            i += 1
    return petals


def _bnd_scalar(p, ang, t, L, o, serrate):
    w = p.width * (0.50 + 0.50 * o)
    u = abs(ang) / w
    if u > 1.0:
        return -1.0
    tip = math.cos(ang * math.pi / (2.2 * w))
    ruf = 1.0 + 0.095 * math.sin(6.0 * ang + p.ruffle + t * 0.55)
    if serrate:
        ruf += 0.030 * math.sin(ang * 19.0 + p.ruffle) + 0.020 * math.sin(ang * 33.0 - p.ruffle)
    return L * (1.0 - 0.40 * u * u) * (0.50 + 0.50 * tip) * ruf


def rasterize_petal(fr, p, bloom, t, hx, hy, scale=1.0, phi_add=0.0, flat=False, mf=M_FACE, mb=M_BACK):
    o = 1.0 if flat else p.openness(bloom)
    if o <= 0.01:
        return
    L = p.length * (0.16 + 0.84 * o) * p.lean * scale
    phi = p.phi + phi_add + p.twist * (1.0 - o) * 2.4 + 0.055 * math.sin(t * 0.5 + p.seed)
    boff = (0.9 + p.layer * 0.58) * S * bloom * scale
    ox = hx + math.cos(phi) * boff
    oy = hy + math.sin(phi) * boff / ASPECT
    serrate = p.layer <= 3
    reflex = p.layer <= 2 and o > 0.72

    xs_, ys_ = [ox], [oy]
    for k in range(-3, 4):
        a = p.width * k / 3.0
        rr = _bnd_scalar(p, a, t, L, o, serrate)
        if rr < 0:
            continue
        xs_.append(ox + math.cos(phi + a) * rr)
        ys_.append(oy + math.sin(phi + a) * rr / ASPECT)
    x0, x1 = max(0, int(min(xs_)) - 2), min(COLS, int(max(xs_)) + 3)
    y0, y1 = max(0, int(min(ys_)) - 2), min(ROWS, int(max(ys_)) + 3)
    if x1 <= x0 or y1 <= y0:
        return

    dx = XS[x0:x1][None, :] - ox
    dy = (YS[y0:y1][:, None] - oy) * ASPECT
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx) - phi
    ang = (ang + math.pi) % math.tau - math.pi

    w = p.width * (0.50 + 0.50 * o)
    u = np.abs(ang) / w
    inside = u <= 1.0
    if not inside.any():
        return
    tip = np.cos(np.clip(ang * math.pi / (2.2 * w), -math.pi, math.pi))
    ruf = 1.0 + 0.095 * np.sin(6.0 * ang + p.ruffle + t * 0.55)
    if serrate:
        ruf = ruf + 0.030 * np.sin(ang * 19.0 + p.ruffle) + 0.020 * np.sin(ang * 33.0 - p.ruffle)
    bnd = L * (1.0 - 0.40 * u * u) * (0.50 + 0.50 * tip) * ruf
    mask = inside & (r <= bnd) & (bnd > 0.01)
    if not mask.any():
        return

    bndS = np.where(bnd > 0.01, bnd, 1.0)
    f = np.clip(r / bndS, 0.0, 1.0)
    rS = np.where(r > 1e-4, r, 1e-4)
    lx, ly = math.cos(phi), math.sin(phi)
    nx = 0.60 * (dx / rS) + 0.40 * lx
    ny = 0.60 * (dy / rS) + 0.40 * ly
    nl = np.hypot(nx, ny)
    nl = np.where(nl > 1e-5, nl, 1.0)
    nx, ny = nx / nl, ny / nl
    dot = np.clip(nx * LIGHT[0] + ny * LIGHT[1], 0.0, None)
    dotraw = nx * LIGHT[0] + ny * LIGHT[1]
    fill = np.clip(nx * FILL_DIR[0] + ny * FILL_DIR[1], 0.0, None)

    base_len = max(1.0, 0.34 * L)
    cup = np.cos((f - 0.45) * 1.7)
    b = 0.76 + 0.50 * dot * (0.74 + 0.26 * cup) + 0.21 * fill
    b *= 0.85 + 0.15 * np.clip(r / base_len, 0.0, 1.0)
    b *= p.ao
    b += 0.40 * (dot ** 9) * np.clip(1.0 - np.abs(f - 0.55) * 1.6, 0.0, None)
    b *= 1.0 + 0.20 * np.where((dotraw < 0) & (f > 0.70), (f - 0.70) / 0.30, 0.0)
    if reflex:
        b *= np.where(f > 0.86, 1.10, np.where(f > 0.80, 0.90, 1.0))
    else:
        b += 0.32 * np.clip((f - 0.87) / 0.13, 0.0, None)
    b *= 1.0 - 0.07 * np.exp(-(ang * ang) / 0.0055)
    b *= 1.0 + 0.17 * f * (np.abs(np.sin(ang * 9.0)) < 0.07)
    b *= 0.96 + 0.07 * np.sin(r * 2.4 + ang * 5.0)
    b *= GRAIN[y0:y1, x0:x1]                       # fine petal grain
    b = np.clip(b, 0.66, BMAX)

    ci = ((1.0 - b / BMAX) * (NSH - 1)).astype(np.int16)
    lvl = np.clip((b / BMAX * NLEV).astype(np.int16), 0, NLEV - 1)
    if reflex:
        matv = np.where(f > 0.80, mb, mf).astype(np.int16)
    else:
        matv = np.int16(mf)
    pv = matv * NLEV + lvl

    sub_ch = fr.ch[y0:y1, x0:x1]
    sub_pal = fr.pal[y0:y1, x0:x1]
    np.copyto(sub_ch, ci, where=mask)
    np.copyto(sub_pal, pv, where=mask)


def draw_glow(fr, bloom, t, hx, hy):
    reach = LAYERS[0][1] * S * bloom
    r0, r1 = reach * 0.99, reach * 1.30
    y0, y1 = max(0, int(hy - r1 / ASPECT) - 1), min(ROWS, int(hy + r1 / ASPECT) + 2)
    x0, x1 = max(0, int(hx - r1) - 1), min(COLS, int(hx + r1) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    dx = XS[x0:x1][None, :] - hx
    dy = (YS[y0:y1][:, None] - hy) * ASPECT
    r = np.hypot(dx, dy)
    ring = (r >= r0) & (r <= r1)
    k = (1.0 - (r - r0) / max(1e-3, r1 - r0)) * (0.55 + 0.45 *
         np.sin(np.arctan2(dy, dx) * 7 + t * 0.8))
    m = ring & (k > 0.12) & (fr.ch[y0:y1, x0:x1] < 0)
    if not m.any():
        return
    kk = np.clip(k, 0.0, 1.0)
    gi = np.clip((1 - kk) * len(GLOW_RAMP), 0, len(GLOW_RAMP) - 1).astype(np.int16)
    gmap = np.array([RAMP.index(c) for c in GLOW_RAMP], dtype=np.int16)
    ci = gmap[gi]
    lvl = np.clip(((0.20 + 0.46 * kk) / BMAX * NLEV).astype(np.int16), 0, NLEV - 1)
    np.copyto(fr.ch[y0:y1, x0:x1], ci, where=m)
    np.copyto(fr.pal[y0:y1, x0:x1], M_GLOW * NLEV + lvl, where=m)


def draw_sepals(fr, bloom, t, hx, hy, tang, scale=1.0):
    peel = max(0.0, min(1.0, (bloom - 0.08) / 0.42))
    up = -math.pi / 2 + tang * 0.25
    for s in range(6):
        out = -math.pi * 0.72 + s * 0.52
        a = up + (out - up) * peel + 0.06 * math.sin(t * 0.7 + s)
        ln = (9.0 + 8.0 * (1.0 - peel) + 3.5 * (s % 2)) * S * min(1.0, bloom * 1.3 + 0.35) * scale
        rr0 = LAYERS[3][1] * S * 0.40 * bloom * scale
        n = int(ln)
        for i in range(n):
            fr_ = i / max(1.0, ln)
            rr = rr0 + i
            curl = math.sin(fr_ * 2.2) * 2.6 * S * peel * scale
            x = int(round(hx + math.cos(a) * rr))
            y = int(round(hy + math.sin(a) * rr / ASPECT + curl * fr_))
            if peel < 0.5 or fr.empty(x, y):
                b = 0.60 + 0.58 * (1 - fr_)
                ci = RAMP.index("v") if fr_ > 0.80 else ink_i(1.0 - 0.5 * fr_)
                for j in (-1, 0, 1):
                    fr.put(x + j, y, ci, M_SEPAL, b * (1.0 - 0.18 * abs(j)))


def draw_hip(fr, bloom, hx, hy):
    h = int(6 * S)
    for i in range(h):
        k = i / h
        half = (1.1 + 3.6 * (1.0 - k) * bloom) * S
        y = int(round(hy + (h - i) / ASPECT * 0.9))
        for j in range(-int(half) - 1, int(half) + 2):
            u = j / (half + 0.4)
            if abs(u) > 1.0:
                continue
            curve = math.sqrt(max(0.0, 1.0 - u * u))
            b = (0.34 + 0.9 * curve * (0.72 - 0.40 * u)) * (0.78 + 0.22 * k)
            b = max(0.3, b)
            fr.put(int(round(hx + j)), y, ink_i(b * 1.1), M_HIP, b)


def leaflet(fr, bx, by, ang, size, t, phase, grow):
    size *= grow
    if size < 6:
        return
    ca, sa = math.cos(ang), math.sin(ang)
    n = int(size)
    for i in range(1, n):
        k = i / size
        droop = math.sin(k * math.pi) * 1.1 * S + 2.0 * k * k * S
        sway = math.sin(t * 0.9 + phase) * 1.4 * S * k
        px = bx + ca * i + sway
        py = by + sa * i / ASPECT + droop
        half = (math.sin(k * math.pi) * 3.5 * (1.0 - 0.28 * k)) * S + 0.55 * S * math.sin(i * 1.15)
        if half <= 0:
            continue
        hi = int(half)
        for j in range(-hi - 1, hi + 2):
            e = abs(j) / max(0.8, half)
            if e > 1.05:
                continue
            x, y = int(round(px)), int(round(py + j))
            if abs(j) <= 1:
                fr.put(x, y, RAMP.index("="), M_VEIN, 1.1)
            elif (i * 2 + abs(j) * 3) % 17 == 0 and e < 0.85:
                fr.put(x, y, RAMP.index("/") if j > 0 else RAMP.index("\\"), M_VEIN, 0.9)
            else:
                lit = 1.0 - 0.45 * e - 0.22 * (1 if j > 0 else 0)
                b = max(0.34, lit * (0.94 + 0.26 * math.sin(i * 0.4 + phase)))
                if e < 0.24:
                    b *= 1.28                      # waxy sheen along the blade
                fr.put(x, y, ink_i(b * 1.05), M_GLIGHT if e < 0.4 else M_GREEN, b)


def stem_curve(t):
    sway = math.sin(t * 0.85) * 2.6 * S + math.sin(t * 1.9) * 0.7 * S
    hx = HEAD_X + sway
    hy = HEAD_Y + math.sin(t * 0.6) * 0.5 * S
    cx = (BASE_X + hx) / 2 - 9.0 * S + sway * 0.6
    cy = (BASE_Y + HEAD_Y) / 2 + 4.0 * S
    pts = []
    steps = 320
    for i in range(steps + 1):
        s = i / steps
        m = 1 - s
        pts.append((s, m * m * BASE_X + 2 * m * s * cx + s * s * hx,
                    m * m * BASE_Y + 2 * m * s * cy + s * s * hy))
    return pts, hx, hy


def _frame_at(pts, s_at):
    """Point on the stem plus unit tangent (aspect-corrected), pointing toward the head."""
    i = max(1, min(len(pts) - 1, int(s_at * (len(pts) - 1))))
    _, x, y = pts[i]
    _, x0, y0 = pts[i - 1]
    tx, ty = x - x0, (y - y0) * ASPECT
    tl = math.hypot(tx, ty) or 1.0
    return x, y, tx / tl, ty / tl


def _stem_half(s_at):
    return (1.0 + 2.6 * (1.0 - s_at)) * S * STEM_K


NODES = (0.26, 0.40, 0.56, 0.68)


def draw_stem(fr, pts, grow, t):
    prev = None
    for s_at, x, y in pts:
        if prev is None:
            prev = (x, y)
            continue
        tx, ty = x - prev[0], (y - prev[1]) * ASPECT
        tl = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / tl, tx / tl
        prev = (x, y)
        half = _stem_half(s_at)
        for nd in NODES:                                  # swollen leaf nodes
            d = abs(s_at - nd)
            if d < 0.014:
                half *= 1.0 + 0.24 * (1.0 - d / 0.014)
        young = max(0.0, (s_at - 0.74) / 0.26)
        hi = int(half)
        for j in range(-hi - 1, hi + 2):
            u = j / (half + 0.35)
            if abs(u) > 1.0:
                continue
            xi = int(round(x + nx * j))
            yi = int(round(y + ny * j / ASPECT))
            curve = math.sqrt(max(0.0, 1.0 - u * u))
            b = 0.36 + 0.95 * curve * (0.72 - 0.42 * u)
            b *= 0.88 + 0.16 * abs(math.sin(u * 7.0 + 0.4))   # fluted ridges
            b *= 0.95 + 0.08 * math.sin(yi * 0.5 + j * 0.7)
            if -0.58 < u < -0.34:
                b *= 1.30                                     # glossy highlight stripe
            if ((xi * 7919) ^ (yi * 104729)) % 89 == 0:
                b *= 0.64                                     # lenticel specks
            b = max(0.26, min(1.45, b))
            if young > 0 and ((xi * 31 + yi * 17) % 7) < young * 7 and abs(u) < 0.85:
                mat = M_SRED
            elif b > 0.95 and abs(u) < 0.5:
                mat = M_GLIGHT
            elif abs(u) < 0.8:
                mat = M_GREEN
            else:
                mat = M_GDARK
            fr.put(xi, yi, ink_i(b * 1.15), mat, b)

    side_shoot(fr, pts, t, grow)

    rnd = random.Random(42)
    for k in range(14):
        s_at = 0.06 + k * 0.058 + rnd.uniform(-0.014, 0.014)
        side = 1 if k % 2 == 0 else -1
        if rnd.random() < 0.3:
            side = -side
        prickle(fr, pts, s_at, side, rnd.uniform(3.0, 5.6) * S)

    for s_at, side, size, ph in ((0.26, -1, 15, 0.0), (0.40, 1, 17, 1.7),
                                 (0.56, -1, 14, 3.1), (0.68, 1, 12, 4.4)):
        compound_leaf(fr, pts, s_at, side, size * S, t, ph, grow)


def prickle(fr, pts, s_at, side, size):
    """Rose prickle: broad base on the stem, tapering and hooking back down."""
    x, y, tx, ty = _frame_at(pts, s_at)
    nx, ny = -ty * side, tx * side
    X0, Y0 = x, y * ASPECT
    hs = _stem_half(s_at) * 0.92
    L = int(size) + 1
    for k in range(L):
        fk = k / size
        w = ((1.0 - fk) ** 1.3) * size * 0.55
        hook = fk * fk * size * 0.60
        cx = X0 + nx * (hs + k) - tx * hook
        cy = Y0 + ny * (hs + k) - ty * hook
        m = -w
        while m <= w:
            e = m / max(0.6, w)
            px = cx + tx * m
            py = (cy + ty * m) / ASPECT
            b = 0.78 + 0.42 * (-e * side * 0.6 + 0.4) + 0.25 * fk
            mat = M_TTIP if fk > 0.66 else M_THORN
            fr.put(int(round(px)), int(round(py)), ink_i(b), mat, max(0.4, b))
            m += 0.7


def compound_leaf(fr, pts, s_at, side, size, t, ph, grow):
    """Real rose leaf: petiole with stipule, two leaflet pairs and a terminal leaflet."""
    if size * grow < 8:
        return
    x, y, _, _ = _frame_at(pts, s_at)
    base_ang = 0.30 if side > 0 else math.pi - 0.30
    plen = size * 1.25 * grow
    sway = math.sin(t * 0.9 + ph) * 1.0 * S
    ax = x + side * _stem_half(s_at)
    ppts = []
    n = max(2, int(plen))
    for i in range(n):
        k = i / plen
        px = ax + math.cos(base_ang) * i + sway * k
        py = y + math.sin(base_ang) * i / ASPECT + k * k * 3.0
        ppts.append((px, py))
        mat = M_SRED if k < 0.16 else M_GREEN
        fr.put(int(round(px)), int(round(py)), ink_i(1.0), mat, 1.0)
        fr.put(int(round(px)), int(round(py)) + 1, ink_i(0.75), M_GDARK, 0.75)
    for i in range(int(4 * S)):                          # stipule wing at the base
        wx = int(round(ax + math.cos(base_ang) * i))
        wy = int(round(y + math.sin(base_ang) * i / ASPECT))
        for j in range(1, 2 + int(i * 0.35)):
            fr.put(wx, wy - j, ink_i(0.95), M_GLIGHT, 0.95 - 0.05 * j)
    for frac, sc in ((0.38, 0.52), (0.70, 0.60)):
        lx, ly = ppts[int(frac * (len(ppts) - 1))]
        leaflet(fr, lx, ly, base_ang - side * 1.0, size * sc, t, ph + frac * 3.0, grow)
        leaflet(fr, lx, ly, base_ang + side * 0.85, size * sc * 0.92, t, ph + frac * 5.0, grow)
    ex, ey = ppts[-1]
    leaflet(fr, ex, ey, base_ang + 0.05 * side, size * 0.78, t, ph + 2.0, grow)


def side_shoot(fr, pts, t, grow):
    """Short side branch ending in a closed bud."""
    if grow < 0.25:
        return
    x, y, _, _ = _frame_at(pts, 0.50)
    sway = math.sin(t * 1.15 + 0.7) * 1.6 * S
    ex = x + 22.0 * S * grow + sway
    ey = y - 26.0 * grow
    cx, cy = x + 18.0 * S * grow, y - 4.0
    prev = (x, y)
    steps = 90
    for i in range(1, steps + 1):
        s_ = i / steps
        m = 1 - s_
        bx = m * m * x + 2 * m * s_ * cx + s_ * s_ * ex
        by = m * m * y + 2 * m * s_ * cy + s_ * s_ * ey
        tx, ty = bx - prev[0], (by - prev[1]) * ASPECT
        tl = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / tl, tx / tl
        prev = (bx, by)
        half = (1.5 - 0.6 * s_) * S
        hi = int(half)
        for j in range(-hi - 1, hi + 2):
            u = j / (half + 0.3)
            if abs(u) > 1.0:
                continue
            curve = math.sqrt(max(0.0, 1.0 - u * u))
            b = 0.38 + 0.92 * curve * (0.72 - 0.42 * u)
            b *= 0.90 + 0.14 * abs(math.sin(u * 5.0))
            b = max(0.28, min(1.4, b))
            mat = M_SRED if s_ > 0.75 and (i + j) % 3 == 0 else (
                M_GLIGHT if b > 0.95 else M_GREEN)
            fr.put(int(round(bx + nx * j)), int(round(by + ny * j / ASPECT)),
                   ink_i(b * 1.15), mat, b)
    bud(fr, ex, ey, t, min(1.0, (grow - 0.25) / 0.5))


def bud(fr, ex, ey, t, g):
    if g <= 0.05:
        return
    BH = 4.2 * S * g                                       # rows
    BW = 2.7 * S * g                                       # cols
    top = int(-2 * BH)
    for yy in range(top, 1):
        k = (yy - top) / max(1.0, -top)                    # 0 tip .. 1 base
        half = BW * (math.sin(math.pi * min(1.0, k * 0.92 + 0.08)) ** 0.75) * (0.35 + 0.65 * k)
        for xx in range(-int(half) - 1, int(half) + 2):
            e = xx / max(0.6, half)
            if abs(e) > 1.0:
                continue
            curve = math.sqrt(max(0.0, 1.0 - e * e))
            b = 0.74 + 0.64 * curve * (0.70 - 0.45 * e) * (0.62 + 0.38 * (1.0 - k))
            if abs(math.sin(e * 2.4 + k * 5.5)) < 0.10:
                b *= 0.84                                  # wrapped petal seams
            fr.put(int(round(ex + xx)), int(round(ey + yy)), ink_i(b), M_FACE, b)
    for sp in range(5):                                    # sepals hugging the bud
        off = (sp - 2) * BW * 0.42
        ln = int(BH * 1.25)
        for i in range(ln):
            k = i / max(1, ln)
            px = ex + off * (1.0 - k * 0.55) + math.sin(sp + k * 2.0 + t * 0.3) * 0.5
            py = ey - i
            b = 0.70 + 0.5 * (1.0 - abs(off) / (BW + 0.1)) * (1.0 - 0.4 * k)
            ch = RAMP.index("v") if k > 0.85 else ink_i(b)
            fr.put(int(round(px)), int(round(py)), ch, M_SEPAL, b)
    for i in range(int(3 * S * g)):                        # little hip under the bud
        half = (1.6 + 0.4 * i) * g
        for j in range(-int(half), int(half) + 1):
            fr.put(int(round(ex + j)), int(round(ey + 1 + i * 0.5)), ink_i(0.95), M_HIP,
                   0.95 - 0.12 * abs(j) / max(1.0, half))


def draw_stamens(fr, bloom, t, hx, hy):
    show = max(0.0, min(1.0, (bloom - 0.88) / 0.12))
    if show <= 0.02:
        return
    for k in range(int(26 * S * S)):
        a = k * GOLDEN + t * 0.08
        rr = (0.6 + 2.5 * math.sqrt(k / (26.0 * S * S))) * S * show
        x = int(round(hx + math.cos(a) * rr))
        y = int(round(hy + math.sin(a) * rr / ASPECT))
        tw = 0.55 + 0.45 * math.sin(t * 1.4 + k)
        fr.put(x, y, RAMP.index("*") if tw > 0.75 else RAMP.index("'"),
               M_STAMEN, (0.5 + 0.6 * tw) * show)


class Dew:
    def __init__(self):
        self.a = random.uniform(0, math.tau)
        self.r = random.uniform(5, 24) * S
        self.ph = random.uniform(0, math.tau)

    def place(self, fr, bloom, t, hx, hy):
        rr = self.r * bloom
        x = int(round(hx + math.cos(self.a) * rr))
        y = int(round(hy + math.sin(self.a) * rr / ASPECT))
        tw = 0.6 + 0.4 * math.sin(t * 2.3 + self.ph)
        for ox in range(-1, 2):
            for oy in range(-1, 2):
                d = abs(ox) + abs(oy)
                fr.put(x + ox, y + oy, ink_i(tw * (1.1 - 0.3 * d)), M_DEW,
                       tw * (1.0 - 0.3 * d))


class Fleck:
    def __init__(self, hy):
        self.reset(hy, True)

    def reset(self, hy, first=False):
        self.x = HEAD_X + random.uniform(-30, 30) * S
        self.y = hy + (random.uniform(-6, 12) if first else random.uniform(-16, 6)) * S
        self.vy = random.uniform(0.10, 0.32) * S
        self.vx = random.uniform(-0.07, 0.07) * S
        self.ph = random.uniform(0, math.tau)
        self.life = random.uniform(0.7, 1.0)
        self.mat = random.choice([M_FL0, M_FL1, M_FL2])

    def step(self, dt, t, hy):
        self.y += self.vy
        self.x += self.vx + math.sin(t * 1.6 + self.ph) * 0.15 * S
        self.life -= dt * 0.17
        if self.life <= 0 or self.y >= ROWS:
            self.reset(hy)

    def place(self, fr):
        x, y = int(round(self.x)), int(round(self.y))
        if fr.empty(x, y):
            b = 0.35 + 0.65 * self.life
            ci = RAMP.index("%") if self.life > 0.66 else (
                RAMP.index("*") if self.life > 0.33 else RAMP.index(";"))
            fr.put(x, y, ci, self.mat, b)
            fr.put(x + 1, y, ci, self.mat, b * 0.7)


class Faller:
    def __init__(self, petal, hx, hy):
        self.p = petal
        self.x = hx + random.uniform(-8, 8) * S
        self.y = hy + random.uniform(-2, 6) * S
        self.vy = random.uniform(0.16, 0.26) * S
        self.spin = random.uniform(-0.9, 0.9)
        self.rot = random.uniform(0, math.tau)
        self.ph = random.uniform(0, math.tau)
        self.scale = random.uniform(0.5, 0.75)

    def step(self, dt, t):
        self.y += self.vy
        self.x += math.sin(t * 1.3 + self.ph) * 0.42 * S
        self.rot += self.spin * dt
        return self.y < ROWS + 6

    def place(self, fr, t):
        rasterize_petal(fr, self.p, 1.0, t, self.x, self.y,
                        scale=self.scale, phi_add=self.rot, flat=True)


def make_vignette():
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    cx, cy = WIDTH / 2, HEIGHT * 0.42
    maxd = math.hypot(cx, cy)
    for i in range(46, 0, -1):
        k = i / 46
        rw = int(maxd * k * 2.1)
        pygame.draw.ellipse(surf, (0, 0, 0, int(92 * (k ** 2.4))),
                            pygame.Rect(int(cx - rw / 2), int(cy - rw / 2), rw, rw), 0)
    inv = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    inv.fill((0, 0, 0, 92))
    inv.blit(surf, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)
    return inv


def build_glyphs(font):
    """Lazy table of tiny surfaces, one per (character, palette colour)."""
    return [[None] * len(PALETTE) for _ in range(NR)]


def glyph(glyphs, font, ci, pi):
    s = glyphs[ci][pi]
    if s is None:
        s = font.render(RAMP[ci], True, PALETTE[pi])
        glyphs[ci][pi] = s
    return s


# ---------------------------------------------------------------- bouquet ---
STEM_K = 0.6
GX = COLS / 2.0
BASE_Y = 113.0
WRAP_TOP = 97.0
DUR = 16.0
WRAP_T0, WRAP_DUR, STEM_T0, STEM_DUR = 0.8, 2.8, 2.4, 3.6
CI_STAR, CI_O, CI_DOT, CI_PLUS = RAMP.index("*"), RAMP.index("o"), RAMP.index("."), RAMP.index("+")
CI_TICK, CI_EQ = RAMP.index("'"), RAMP.index("=")


def set_k(k):
    global STEM_K
    STEM_K = k


def bez(p0, c, p1, steps):
    pts = []
    for i in range(steps + 1):
        s = i / steps
        m = 1 - s
        pts.append((s, m * m * p0[0] + 2 * m * s * c[0] + s * s * p1[0],
                    m * m * p0[1] + 2 * m * s * c[1] + s * s * p1[1]))
    return pts


def nsteps(p0, p1):
    return int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]) * 1.75) * 2.5) + 30


def tang_at(pts, s):
    i = max(1, min(len(pts) - 1, int(s * (len(pts) - 1))))
    _, x, y = pts[i]
    _, x0, y0 = pts[i - 1]
    return math.atan2((y - y0) * ASPECT, x - x0), x, y


def overlay(dst, src):
    m = src.ch >= 0
    np.copyto(dst.ch, src.ch, where=m)
    np.copyto(dst.pal, src.pal, where=m)


def paint(fr, x0, y0, mask, b, mat):
    h, w = mask.shape
    b = np.clip(b, 0.3, BMAX)
    ci = ((1.0 - b / BMAX) * (NSH - 1)).astype(np.int16)
    lvl = np.clip((b / BMAX * NLEV).astype(np.int16), 0, NLEV - 1)
    pv = (np.asarray(mat).astype(np.int16) * NLEV + lvl).astype(np.int16)
    np.copyto(fr.ch[y0:y0 + h, x0:x0 + w], ci, where=mask)
    np.copyto(fr.pal[y0:y0 + h, x0:x0 + w], pv, where=mask)


def draw_stem_pts(fr, pts, k):
    set_k(k)
    prev = None
    for s_at, x, y in pts:
        if prev is None:
            prev = (x, y)
            continue
        tx, ty = x - prev[0], (y - prev[1]) * ASPECT
        tl = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / tl, tx / tl
        prev = (x, y)
        half = _stem_half(s_at)
        young = max(0.0, (s_at - 0.80) / 0.20)
        hi = int(half)
        for j in range(-hi - 1, hi + 2):
            u = j / (half + 0.35)
            if abs(u) > 1.0:
                continue
            xi = int(round(x + nx * j))
            yi = int(round(y + ny * j / ASPECT))
            curve = math.sqrt(max(0.0, 1.0 - u * u))
            b = 0.36 + 0.95 * curve * (0.72 - 0.42 * u)
            b *= 0.88 + 0.16 * abs(math.sin(u * 7.0 + 0.4))
            b *= 0.95 + 0.08 * math.sin(yi * 0.5 + j * 0.7)
            if -0.58 < u < -0.34:
                b *= 1.30
            b = max(0.26, min(1.45, b))
            if young > 0 and ((xi * 31 + yi * 17) % 7) < young * 7 and abs(u) < 0.85:
                mat = M_SRED
            elif b > 0.95 and abs(u) < 0.5:
                mat = M_GLIGHT
            elif abs(u) < 0.8:
                mat = M_GREEN
            else:
                mat = M_GDARK
            fr.put(xi, yi, ink_i(b * 1.15), mat, b)


def round_leaf(fr, cx, cy, ang, rl, rw, side):
    ca, sa = math.cos(ang), math.sin(ang)
    ext = int(rl + 2)
    ey = int(ext / ASPECT) + 2
    for yy in range(-ey, ey + 1):
        for xx in range(-ext, ext + 1):
            dx, dy = float(xx), yy * ASPECT
            a = dx * ca + dy * sa
            c = -dx * sa + dy * ca
            e = (a - rl * 0.5) / (rl * 0.5)
            if e < -1.0 or e > 1.0:
                continue
            wp = rw * math.sqrt(1.0 - e * e) * (1.0 - 0.12 * e)
            if abs(c) > wp:
                continue
            u = c / max(wp, 0.6)
            curve = math.sqrt(max(0.0, 1.0 - u * u))
            px, py = int(round(cx + xx)), int(round(cy + yy))
            if abs(c) < 0.65:
                fr.put(px, py, CI_EQ, M_EUCAD, 1.05)
                continue
            b = 0.46 + 0.80 * curve * (0.70 - 0.38 * u * side)
            b *= 0.92 + 0.10 * math.sin(a * 0.9)
            b = max(0.3, min(1.35, b))
            fr.put(px, py, ink_i(b * 1.1), M_EUCA if curve > 0.45 else M_EUCAD, b)


def build_foliage(fr):
    ends = [(30, 64), (96, 9), (170, 3), (244, 7), (308, 62)]
    for ex, ey in ends:
        p0 = (GX + (ex - GX) * 0.10, BASE_Y)
        c = (GX + (ex - GX) * 0.30, BASE_Y - (BASE_Y - ey) * 0.80)
        pts = bez(p0, c, (ex, ey), nsteps(p0, (ex, ey)))
        draw_stem_pts(fr, pts, 0.30)
        for i in range(9):
            s = 0.30 + 0.66 * i / 8.0
            ang, x, y = tang_at(pts, s)
            rl, rw = 15.0 - 6.0 * s, 6.8 - 2.4 * s
            for sg in (-1, 1):
                round_leaf(fr, x, y, ang + sg * 0.95, rl, rw, sg)
        ang, x, y = tang_at(pts, 0.999)
        round_leaf(fr, x, y, ang, 10.0, 4.6, 1)


def build_baby(fr, rng):
    dots = []
    ends = [(40, 74), (96, 8), (240, 8), (298, 50), (318, 88)]
    for ex, ey in ends:
        p0 = (GX + (ex - GX) * 0.10, BASE_Y)
        c = (GX + (ex - GX) * 0.42, BASE_Y - (BASE_Y - ey) * 0.70)
        pts = bez(p0, c, (ex, ey), nsteps(p0, (ex, ey)))
        draw_stem_pts(fr, pts, 0.20)
        for _ in range(16):
            s = 0.45 + 0.55 * rng.random()
            ang, x, y = tang_at(pts, s)
            a2 = ang + rng.uniform(-1.1, 1.1)
            ln = rng.uniform(5, 13)
            tx = x + math.cos(a2) * ln
            ty = y + math.sin(a2) * ln / ASPECT
            n = int(ln * 1.2)
            for i in range(n + 1):
                f = i / n
                fr.put(int(round(x + (tx - x) * f)), int(round(y + (ty - y) * f)), ink_i(0.6), M_GDARK, 0.6)
            dots.append((int(round(tx)), int(round(ty)), rng.uniform(0, 6.28)))
    return dots


def paint_loop(fr, cx, cy, A, B, ang):
    x0, x1 = max(0, int(cx - A - 3)), min(COLS, int(cx + A + 4))
    y0, y1 = max(0, int(cy - A / ASPECT - 3)), min(ROWS, int(cy + A / ASPECT + 4))
    X = np.arange(x0, x1, dtype=np.float32)[None, :]
    Y = np.arange(y0, y1, dtype=np.float32)[:, None]
    dx, dy = X - cx, (Y - cy) * ASPECT
    ca, sa = math.cos(ang), math.sin(ang)
    a, c = dx * ca + dy * sa, -dx * sa + dy * ca
    d = np.sqrt((a / A) ** 2 + (c / B) ** 2)
    mask = (d <= 1.0) & (d >= 0.50)
    ph = (d - 0.50) / 0.50
    th = np.arctan2(c, a)
    b = (0.58 + 0.52 * np.sin(ph * np.pi) * (0.8 + 0.2 * np.cos(th - 0.6))
         + 0.55 * np.exp(-((ph - 0.35) / 0.14) ** 2) * (0.5 + 0.5 * np.cos(th - 0.9)))
    paint(fr, x0, y0, mask, b, np.where(b > 1.15, M_RIBHI, M_RIB))


def paint_tail(fr, side):
    for i in range(80):
        t = i / 79.0
        px = GX + side * (2.0 + 16.0 * t + 5.0 * t * t)
        py = 117.0 + 21.0 * t
        half = 2.4 + 2.8 * t
        for j in range(-int(half) - 1, int(half) + 2):
            e = j / half
            if abs(e) > 1.0:
                continue
            if t > 0.86 and abs(e) < (t - 0.86) / 0.14 * 0.55:
                continue
            b = (0.70 + 0.50 * math.cos(e * 1.3) + 0.45 * math.exp(-((e + 0.45) / 0.3) ** 2)) * (0.92 + 0.12 * math.sin(t * 9.0))
            b = max(0.35, min(1.45, b))
            fr.put(int(round(px + j)), int(round(py)), ink_i(b * 1.1), M_RIBHI if b > 1.15 else M_RIB, b)


def build_wrap():
    fr = Frame()
    ys = np.arange(ROWS, dtype=np.float32)[:, None] * np.ones((1, COLS), dtype=np.float32)
    xs = np.arange(COLS, dtype=np.float32)[None, :] * np.ones((ROWS, 1), dtype=np.float32)
    hw = np.maximum(86.0 - (ys - 96.0) * (72.0 / 43.0), 2.0)
    u = (xs - GX) / hw
    au = np.abs(u)
    top_y = WRAP_TOP + 3.0 - 14.0 * au ** 1.5 + 1.4 * np.sin(xs * 0.23) + 0.9 * np.sin(xs * 0.61 + 1.0)
    # soft tissue peeking above the kraft
    tis_top = top_y - 5.5 - 2.2 * np.sin(xs * 0.37 + 2.0)
    tissue = (au <= 1.04) & (ys < top_y) & (ys >= tis_top)
    bt = 0.80 + 0.30 * np.sin(xs * 0.52 + ys * 0.2) + 0.28 * ((ys - tis_top) / 6.0)
    bt = np.clip(bt, 0.3, BMAX)
    np.copyto(fr.ch, ((1.0 - bt / BMAX) * (NSH - 1)).astype(np.int16), where=tissue)
    np.copyto(fr.pal, (M_TISSUE * NLEV + np.clip((bt / BMAX * NLEV).astype(np.int16), 0, NLEV - 1)).astype(np.int16), where=tissue)
    # kraft paper
    inside = (au <= 1.0) & (ys >= top_y)
    fold = np.sin(u * 8.5 + 1.4 * np.sin(ys * 0.055 + u * 2.3))
    b = 0.70 + 0.24 * fold - 0.22 * u + 0.07 * np.sin(ys * 0.17 + xs * 0.07) + 0.09 * np.sin(u * 23.0 + ys * 0.31 + 1.7 * np.sin(xs * 0.11))
    b *= 1.0 - 0.18 * (np.abs(np.sin(u * 5.5 + ys * 0.045)) < 0.05)
    b += 0.36 * np.clip(1.0 - (ys - top_y) / 2.6, 0.0, 1.0)
    b *= 1.0 - 0.38 * np.clip((au - 0.88) / 0.12, 0.0, 1.0)
    b *= 1.0 - 0.30 * np.clip((ys - 120.0) / 19.0, 0.0, 1.0)
    b = np.clip(b * GRAIN, 0.30, BMAX)
    ci = ((1.0 - b / BMAX) * (NSH - 1)).astype(np.int16)
    lvl = np.clip((b / BMAX * NLEV).astype(np.int16), 0, NLEV - 1)
    mat = np.where(b < 0.55, M_KRAFTD, M_KRAFT).astype(np.int16)
    np.copyto(fr.ch, ci, where=inside)
    np.copyto(fr.pal, (mat * NLEV + lvl).astype(np.int16), where=inside)
    # satin ribbon band
    ry = 112.0 + 5.0 * (1.0 - np.minimum(au, 1.0) ** 2)
    v = (ys - ry) / 2.5
    band = inside & (np.abs(v) <= 1.0)
    bb = (0.80 + 0.35 * np.cos(v * 1.2) + 0.55 * np.exp(-((v + 0.40) / 0.30) ** 2)
          - 0.25 * np.clip((au - 0.85) / 0.15, 0.0, 1.0))
    bb = np.clip(bb, 0.35, BMAX)
    np.copyto(fr.ch, ((1.0 - bb / BMAX) * (NSH - 1)).astype(np.int16), where=band)
    np.copyto(fr.pal, (np.where(bb > 1.12, M_RIBHI, M_RIB) * NLEV
                       + np.clip((bb / BMAX * NLEV).astype(np.int16), 0, NLEV - 1)).astype(np.int16), where=band)
    # bow: tails, loops, knot
    paint_tail(fr, -1)
    paint_tail(fr, 1)
    paint_loop(fr, GX - 19.0, 112.5, 21.0, 9.0, 0.38)
    paint_loop(fr, GX + 19.0, 112.5, 21.0, 9.0, -0.38)
    x0, x1, y0, y1 = int(GX - 9), int(GX + 10), 108, 123
    X = np.arange(x0, x1, dtype=np.float32)[None, :]
    Y = np.arange(y0, y1, dtype=np.float32)[:, None]
    d = np.sqrt(((X - GX) / 5.5) ** 2 + (((Y - 115.5) * ASPECT) / 5.2) ** 2)
    kb = 0.78 + 0.60 * (1.0 - d) + 0.4 * np.exp(-((X - GX + 1.5) ** 2 + ((Y - 114.5) * ASPECT) ** 2) / 6.0)
    paint(fr, x0, y0, d <= 1.0, kb, np.where(kb > 1.15, M_RIBHI, M_RIB))
    return fr


def make_petals(full):
    out, i = [], 0
    if full:
        spec = [(0, 16), (1, 14), (2, 13), (3, 12), (4, 10), (5, 9), (6, 8), (7, 7), (8, 6), (9, 5)]
    else:
        spec = [(0, 14), (2, 12), (3, 11), (5, 9), (7, 7), (8, 6), (9, 5)]
    for seq, (oi, count) in enumerate(spec):
        _, length, width = LAYERS[oi]
        for k in range(count):
            phi = i * GOLDEN + oi * 0.41 + k * (math.tau / count) * 0.12
            p = Petal(oi, i, phi, (length + random.uniform(-1.1, 1.1)) * S, width)
            p.delay = (seq / len(spec)) * 0.74 + random.uniform(0.0, 0.05)
            p.ao = (1.0 - 0.06 * (seq / (len(spec) - 1.0))) * random.uniform(0.82, 1.08)
            out.append(p)
            i += 1
    return out


def smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def clip(X0, Y0, w, h):
    sx0, sy0 = max(0, -X0), max(0, -Y0)
    sx1, sy1 = min(w, COLS - X0), min(h, ROWS - Y0)
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    return (slice(sy0, sy1), slice(sx0, sx1)), (slice(Y0 + sy0, Y0 + sy1), slice(X0 + sx0, X0 + sx1))


class Flower:
    def __init__(self, x, y, scale, color, delay, idx):
        self.x, self.y, self.scale = float(x), float(y), scale
        self.mf, self.mb = ROSE_MATS[color]
        self.delay = delay
        self.ph = random.uniform(0, math.tau)
        self.full = scale >= 0.5
        self.petals = make_petals(self.full)
        self.cache = None
        self.last = -100 + idx
        R = LAYERS[0][1] * S * scale * 1.32
        self.rx, self.ry = int(R) + 3, int(R / ASPECT) + 3
        self.raw = 0.0

    def bloom_at(self, t):
        raw = max(0.0, min(1.0, (t - self.delay) / DUR))
        e = raw * raw * raw * (raw * (6 * raw - 15) + 10)
        b = 0.09 + 0.91 * e
        if raw >= 1.0:
            b += 0.022 * math.sin(t * 0.8 + self.ph)
        self.raw = raw
        return b

    def paint(self, sc, b, t, x0, x1, y0, y1):
        draw_sepals(sc, b, t, self.x, self.y, 0.0, self.scale)
        rc = LAYERS[3][1] * S * self.scale * 0.62 * min(1.0, b * 1.15)
        if rc > 1.0:
            X = np.arange(x0, x1, dtype=np.float32)[None, :]
            Y = np.arange(y0, y1, dtype=np.float32)[:, None]
            dd = np.hypot(X - self.x, (Y - self.y) * ASPECT) / rc
            paint(sc, x0, y0, dd <= 1.0, 0.50 + 0.30 * (1.0 - dd), self.mf)
        for p in self.petals:
            rasterize_petal(sc, p, b, t, self.x, self.y, self.scale, 0.0, False, self.mf, self.mb)

    def refresh(self, sc, t, fno):
        b = self.bloom_at(t)
        if self.cache is not None and fno - self.last < (3 if self.raw < 1.0 else 14):
            return
        self.last = fno
        x0, x1 = max(0, int(self.x) - self.rx), min(COLS, int(self.x) + self.rx + 1)
        y0, y1 = max(0, int(self.y) - self.ry), min(ROWS, int(self.y) + self.ry + 1)
        sc.ch[y0:y1, x0:x1] = -1
        self.paint(sc, b, t, x0, x1, y0, y1)
        ch = sc.ch[y0:y1, x0:x1].copy()
        pal = sc.pal[y0:y1, x0:x1].copy()
        m = ch >= 0
        d = m.copy()
        d[:, 1:] |= m[:, :-1]
        d[:, :-1] |= m[:, 1:]
        d[:, 2:] |= m[:, :-2]
        d[:, :-2] |= m[:, 2:]
        d[1:, :] |= m[:-1, :]
        d[:-1, :] |= m[1:, :]
        self.cache = (x0, y0, ch, pal, d & ~m)

    def blit(self, fr, t):
        x0, y0, ch, pal, sh = self.cache
        dx = int(round(1.6 * math.sin(t * 0.8 + self.ph)))
        dy = int(round(0.6 * math.sin(t * 0.6 + self.ph * 1.3)))
        h, w = ch.shape
        r = clip(x0 + dx + 1, y0 + dy + 1, w, h)
        if r:
            ss, ds = r
            tc, tp = fr.ch[ds], fr.pal[ds]
            m = sh[ss] & (tc >= 0)
            np.copyto(tp, (tp - np.minimum(tp % NLEV, 5)).astype(np.int16), where=m)
        r = clip(x0 + dx, y0 + dy, w, h)
        if r:
            ss, ds = r
            c = ch[ss]
            m = c >= 0
            np.copyto(fr.ch[ds], c, where=m)
            np.copyto(fr.pal[ds], pal[ss], where=m)


class Daisy(Flower):
    def __init__(self, x, y, scale, color, delay, idx):
        Flower.__init__(self, x, y, scale, "cream", delay, idx)
        self.petals = []
        self.rot = random.uniform(0, math.tau)
        R = 30.0 * scale
        self.rx, self.ry = int(R) + 4, int(R / ASPECT) + 4

    def paint(self, sc, b, t, x0, x1, y0, y1):
        o = max(0.0, min(1.0, (b - 0.09) / 0.8))
        R = 30.0 * self.scale * (0.25 + 0.75 * o)
        X = np.arange(x0, x1, dtype=np.float32)[None, :]
        Y = np.arange(y0, y1, dtype=np.float32)[:, None]
        dx, dy = X - self.x, (Y - self.y) * ASPECT
        d = np.hypot(dx, dy)
        a = np.arctan2(dy, dx) + self.rot + 0.15 * math.sin(t * 0.4 + self.ph)
        N = 13.0
        pr = R * (0.62 + 0.38 * np.abs(np.cos(a * N / 2.0)) ** 0.5)
        pm = d <= pr
        f = np.clip(d / np.maximum(pr, 1.0), 0.0, 1.0)
        dn = np.maximum(d, 1e-3)
        lit = (dx / dn) * LIGHT[0] + (dy / dn) * LIGHT[1]
        pb = 0.70 + 0.42 * f + 0.22 * lit
        pb *= np.where((np.abs(np.cos(a * N / 2.0)) < 0.10) & (f > 0.30), 0.78, 1.0)
        pb *= 0.93 + 0.14 * np.sin(d * 1.4)
        pb *= GRAIN[y0:y1, x0:x1]
        paint(sc, x0, y0, pm, pb, M_BABY)
        cm = d <= R * 0.40
        ring = (d > R * 0.28) & cm
        cb = 0.85 + 0.45 * np.sin(dx * 2.1 + dy * 1.3 + t * 0.5) * (d < R * 0.28) - 0.30 * ring + 0.20 * lit
        paint(sc, x0, y0, cm, cb, np.where(ring, M_THORN, M_STAMEN))
        spec = cm & (d < R * 0.28) & (((X.astype(np.int32) * 7 + Y.astype(np.int32) * 13) % 5) == 0)
        paint(sc, x0, y0, spec, np.full(d.shape, 1.25, dtype=np.float32), M_THORN)


class FallerB:
    def __init__(self, fl):
        self.p = random.choice(fl.petals[:20])
        self.mf, self.mb = fl.mf, fl.mb
        self.x = fl.x + random.uniform(-10, 10) * fl.scale * 2
        self.y = fl.y + random.uniform(-2, 8) * fl.scale * 2
        self.vy = random.uniform(0.16, 0.26) * S
        self.spin = random.uniform(-0.9, 0.9)
        self.rot = random.uniform(0, math.tau)
        self.ph = random.uniform(0, math.tau)
        self.scale = fl.scale * random.uniform(0.55, 0.80)

    def step(self, dt, t):
        self.y += self.vy
        self.x += math.sin(t * 1.3 + self.ph) * 0.42 * S
        self.rot += self.spin * dt
        return self.y < ROWS + 6

    def place(self, fr, t):
        rasterize_petal(fr, self.p, 1.0, t, self.x, self.y, self.scale, self.rot, True, self.mf, self.mb)


ROSES = [
    (152, 14, .44, "cream"), (190, 14, .44, "magenta"),
    (76, 42, .46, "coral"), (122, 36, .54, "pink"), (168, 38, .62, "red"), (216, 36, .54, "burgundy"), (260, 42, .46, "magenta"),
    (92, 64, .50, "red"), (140, 60, .52, "cream"), (196, 60, .52, "coral"), (244, 64, .50, "pink"),
    (168, 82, .48, "pink"),
]
DAISIES = [(60, 62, .55), (276, 64, .55)]


def build_flowers(rng):
    def dly(x, y):
        d = min(1.0, math.hypot((x - 168) / 150.0, (y - 45) / 55.0))
        return 5.0 + 9.0 * d + rng.uniform(0, 1.0)
    fl, idx = [], 0
    for (x, y, sc_, col) in ROSES:
        fl.append(Flower(x, y, sc_ * 0.9, col, dly(x, y), idx)); idx += 1
    for (x, y, sc_) in DAISIES:
        fl.append(Daisy(x, y, sc_ * 0.9, "cream", dly(x, y) + 1.0, idx)); idx += 1
    return fl


def build_stems(fr, flowers, rng):
    leaves = []
    for i, fl in enumerate(flowers):
        k = 0.30 + 0.30 * min(1.0, fl.scale / 0.64)
        p0 = (GX + (fl.x - GX) * 0.10, BASE_Y)
        c = (GX + (fl.x - GX) * 0.20, BASE_Y - (BASE_Y - fl.y) * 0.66)
        p1 = (fl.x, fl.y + 2)
        pts = bez(p0, c, p1, nsteps(p0, p1))
        draw_stem_pts(fr, pts, k)
        set_k(k)
        for s in (0.30, 0.45, 0.60, 0.75):
            prickle(fr, pts, s, 1 if rng.random() < 0.5 else -1, rng.uniform(2.2, 3.4) * S * 0.7)
        side = -1 if fl.x < GX - 20 else (1 if fl.x > GX + 20 else (1 if i % 2 else -1))
        for s_at, sd, size in ((0.42, side, 8.5 * S), (0.62, -side, 7.0 * S)):
            ph = rng.uniform(0, 6.28)
            if abs(fl.x - GX) > 70:
                ay = pts[int(s_at * (len(pts) - 1))][2]
                leaves.append((pts, s_at, sd, size, ph, k, ay))
            else:
                compound_leaf(fr, pts, s_at, sd, size, 0.0, ph, 1.0)
    return leaves


def overlay_from(dst, src, y0):
    y0 = int(max(0, min(ROWS, y0)))
    if y0 >= ROWS:
        return
    m = src.ch[y0:] >= 0
    np.copyto(dst.ch[y0:], src.ch[y0:], where=m)
    np.copyto(dst.pal[y0:], src.pal[y0:], where=m)


def main():
    test = bool(os.environ.get("BQ_TEST"))
    if test:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Bouquet - letter animation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("menlo,dejavusansmono,consolas,monospace", FONT_PX, bold=True)
    glyphs = build_glyphs(font)
    vignette = make_vignette()

    random.seed(13)
    rng = random.Random(21)
    flowers = build_flowers(rng)
    roses = [f for f in flowers if not isinstance(f, Daisy)]
    back = Frame()
    build_foliage(back)
    baby = build_baby(back, rng)
    leaves = build_stems(back, flowers, rng)
    wrap = build_wrap()
    scratch = Frame()
    fr = Frame()
    fallers = []
    next_fall = 27.0
    haze = [(random.randrange(COLS), random.randrange(ROWS), random.uniform(0, math.tau)) for _ in range(700)]
    sparks = []
    for _ in range(50):
        fl = random.choice(flowers)
        a, r = random.uniform(0, math.tau), random.uniform(0.1, 0.85) * LAYERS[0][1] * S * fl.scale
        sparks.append((int(fl.x + math.cos(a) * r), int(fl.y + math.sin(a) * r / ASPECT),
                       random.uniform(0, math.tau), random.uniform(0.8, 1.6)))
    dews = []
    for fl in roses:
        if fl.full:
            for _ in range(3):
                dews.append((fl, random.uniform(0, math.tau), random.uniform(0.15, 0.6) * LAYERS[0][1] * S * fl.scale, random.uniform(0, 6.28)))
    dust = [(random.uniform(0, math.tau), random.uniform(90, 175), random.uniform(0, 2.4), random.uniform(2.6, 3.6),
             random.uniform(1.0, 2.5)) for _ in range(90)]
    px = [x * CELL_W for x in range(COLS)]
    py = [y * CELL_H for y in range(ROWS)]
    CY = 72.0

    def step(t, dt, fno):
        nonlocal next_fall
        drift_light(t)
        fr.clear()
        for hxp, hyp, hp in haze:
            k = 0.5 + 0.5 * math.sin(t * 0.5 + hp)
            fr.put(hxp, hyp, ink_i(0.25 + 0.3 * k), M_HAZE, 0.5 + 0.9 * k)
        # intro: stardust spiralling in, then a shockwave
        if t < 5.0:
            for a0, R0, t0, du, spin in dust:
                ts = (t - t0) / du
                if 0.0 <= ts < 1.0:
                    for tr, (dd, ci, mt) in enumerate(((0.0, CI_STAR, M_STAMEN), (0.05, CI_PLUS, M_GLOW), (0.10, CI_DOT, M_GLOW))):
                        q = max(0.0, ts - dd)
                        e = q * q * (3 - 2 * q)
                        r = R0 * (1 - e) ** 1.2
                        a = a0 + spin * e
                        fr.put(int(GX + math.cos(a) * r), int(CY + math.sin(a) * r / ASPECT), ci, mt,
                               (0.5 + 0.9 * e) * (1.0 - 0.3 * tr))
            if False:
                kk = (t - 3.0) / 1.6
                for n in range(140):
                    a = n * math.tau / 140
                    fr.put(int(GX + math.cos(a) * kk * 170), int(CY + math.sin(a) * kk * 170 / ASPECT),
                           CI_DOT, M_GLOW, 0.9 * (1 - kk))
        wy = 141 - 63 * smooth((t - WRAP_T0) / WRAP_DUR)
        rev = 120 - 130 * smooth((t - STEM_T0) / STEM_DUR)
        overlay_from(fr, back, rev)
        for pts, s_at, side, size, ph, k, ay in leaves:
            if ay >= rev:
                set_k(k)
                compound_leaf(fr, pts, s_at, side, size, t, ph, smooth((ay - rev) / 25.0))
        overlay_from(fr, wrap, wy)
        for bx, by, ph in baby:
            if by < rev:
                continue
            tw = 0.6 + 0.4 * math.sin(t * 1.3 + ph)
            fr.put(bx, by, CI_STAR if tw > 0.75 else CI_O, M_BABY, 0.7 + 0.5 * tw)
            fr.put(bx - 1, by, CI_DOT, M_BABY, 0.55 * tw + 0.2)
            fr.put(bx + 1, by, CI_DOT, M_BABY, 0.55 * tw + 0.2)
            fr.put(bx, by - 1, CI_TICK, M_BABY, 0.5 * tw + 0.2)
        for fl in flowers:
            if rev > fl.y + 2:
                continue
            fl.refresh(scratch, t, fno)
            fl.blit(fr, t)
        for fl, a, r, ph in dews:
            if fl.raw < 0.85:
                continue
            x, y = int(round(fl.x + math.cos(a) * r)), int(round(fl.y + math.sin(a) * r / ASPECT))
            if not (0 <= x < COLS and 0 <= y < ROWS) or fr.ch[y, x] < 0:
                continue
            if int(fr.pal[y, x]) // NLEV not in (fl.mf, fl.mb):
                continue
            tw = 0.6 + 0.4 * math.sin(t * 2.3 + ph)
            for ox in range(-1, 2):
                for oy in range(-1, 2):
                    dd = abs(ox) + abs(oy)
                    fr.put(x + ox, y + oy, ink_i(0.9 + 0.4 * tw), M_DEW, (0.95 + 0.35 * tw) * (1.0 - 0.18 * dd))
        if t > next_fall:
            fallers.append(FallerB(random.choice(roses)))
            next_fall = t + random.uniform(1.5, 3.5)
        for f_ in fallers[:]:
            if f_.step(dt, t):
                f_.place(fr, t)
            else:
                fallers.remove(f_)
        if False:
            for sx, sy, ph, sp in sparks:
                k = math.sin(t * sp + ph)
                if k > 0.86:
                    a = (k - 0.86) / 0.14
                    fr.put(sx, sy, CI_STAR, M_DEW, 0.7 + 0.8 * a)
                    for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0)):
                        fr.put(sx + ox, sy + oy, CI_PLUS, M_DEW, 0.5 * a + 0.15)

    def present():
        ys, xs = np.nonzero(fr.ch >= 0)
        cv = fr.ch[ys, xs].tolist()
        pvv = fr.pal[ys, xs].tolist()
        seq = [(glyph(glyphs, font, c, p), (px[x], py[y]))
               for c, p, x, y in zip(cv, pvv, xs.tolist(), ys.tolist())]
        screen.fill(BG)
        screen.blits(seq, doreturn=False)
        screen.blit(vignette, (0, 0))
        small = pygame.transform.smoothscale(screen, (WIDTH // 7, HEIGHT // 7))
        small = pygame.transform.smoothscale(small, (WIDTH // 14, HEIGHT // 14))
        halo = pygame.transform.smoothscale(small, (WIDTH, HEIGHT))
        halo.set_alpha(70)
        screen.blit(halo, (0, 0), special_flags=pygame.BLEND_ADD)
        pygame.display.flip()

    if test:
        out = os.environ.get("BQ_OUT", ".")
        targets = [float(v) for v in os.environ.get("BQ_T", "3,9,30").split(",")]
        n = int((max(targets) + 1) * FPS)
        tot = 0.0
        for fno in range(n):
            t = fno / FPS
            t0 = time.time()
            step(t, 1.0 / FPS, fno)
            tot += time.time() - t0
            for tg in targets:
                if abs(t - tg) < 0.5 / FPS:
                    present()
                    pygame.image.save(screen, os.path.join(out, "bq_%02d.png" % int(tg)))
        print("avg step ms", round(tot / n * 1000, 1))
        pygame.quit()
        return

    t = 0.0
    fno = 0
    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        t += dt
        fno += 1
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q):
                running = False
        step(t, dt, fno)
        present()
    pygame.quit()


if __name__ == "__main__":
    main()
