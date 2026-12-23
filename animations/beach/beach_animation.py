"""Beach at golden hour - letter animation (pygame + numpy, text characters only).

Night fades to a golden sunset: stars melt away, the sun rises, waves roll in.
Esc or Q quits.
"""

import math
import os
import random
import time

import numpy as np
import pygame

COLS, ROWS = 224, 88
CW, CH = 6, 11
WIDTH, HEIGHT = COLS * CW, ROWS * CH
FPS = 30
ASP = CH / CW
HOR = 36            # horizon row
SH = 62             # shoreline base row
SUNX = 118.0
BG = (6, 7, 12)
BASE = " .'`,:;-~=+*xo#%@"
NR = len(BASE)
RAMP = BASE + "/\\|Ov^"
CI = {c: RAMP.index(c) for c in RAMP}

TOP_N, HOR_N = np.array((5, 8, 24), np.float32), np.array((26, 34, 64), np.float32)
TOP_G, MID_G, HOR_G = (np.array(c, np.float32) for c in ((40, 48, 108), (150, 86, 132), (255, 178, 110)))
DEEP_N, DEEP_G = np.array((8, 22, 44), np.float32), np.array((12, 66, 96), np.float32)
SHAL_N, SHAL_G = np.array((18, 50, 70), np.float32), np.array((52, 160, 158), np.float32)
SAND_N, SAND_G = np.array((56, 58, 84), np.float32), np.array((236, 198, 144), np.float32)
SUNC = np.array((255, 246, 214), np.float32)
WARM = np.array((255, 150, 70), np.float32)

X = np.tile(np.arange(COLS, dtype=np.float32), (ROWS, 1))
Y = np.tile(np.arange(ROWS, dtype=np.float32)[:, None], (1, COLS))
rng = np.random.default_rng(11)
DITH = rng.random((ROWS, COLS)).astype(np.float32)


def lerp(a, b, t):
    return a + (b - a) * t


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def S3(a):
    return a[..., None]


def box(a, r):
    k = 2 * r + 1
    for ax in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[ax] = (r, r)
        c = np.cumsum(np.pad(a, pad, mode="wrap"), axis=ax, dtype=np.float32)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis=ax)), c], axis=ax)
        n = a.shape[ax]
        a = (np.take(c, np.arange(k, k + n), axis=ax) - np.take(c, np.arange(0, n), axis=ax)) / k
    return a


def fbm(h, w, seed, sizes=(28, 14, 7, 3)):
    g = np.random.default_rng(seed)
    out, tot = np.zeros((h, w), np.float32), 0.0
    for i, s in enumerate(sizes):
        amp = 0.55 ** i
        a = box(g.random((h, w)).astype(np.float32), s)
        a = (a - a.mean()) / (a.std() + 1e-6)
        out += a * amp
        tot += amp
    out = out / tot
    return np.clip(0.5 + 0.28 * out, 0, 1)


CLOUD = fbm(HOR, COLS * 3, 3)
SANDT = fbm(ROWS, COLS, 5, (6, 3, 2, 1))
FOAMN = fbm(ROWS, COLS * 2, 9, (3, 2, 1))
STAR = np.zeros((ROWS, COLS), np.float32)
for _ in range(140):
    STAR[rng.integers(0, HOR - 4), rng.integers(0, COLS)] = rng.uniform(0.5, 1.0)
STARPH = (rng.random((ROWS, COLS)) * 6.28).astype(np.float32)
ANG = np.arctan2((Y - 0) * ASP, X - SUNX)

SHELLS = [(150, 80, "o", (246, 226, 206)), (96, 83, "o", (236, 206, 190)), (182, 77, "*", (238, 120, 92)),
          (60, 79, ".", (230, 214, 196)), (130, 85, "o", (244, 220, 200)), (204, 82, ".", (226, 208, 190))]


PALM_DEFS = [((22, 87, 16, 52, 50, 22, 12, 36), ((26, 87, 6, 6), (36, 87, 5, 5))),
             ((208, 87, 214, 62, 194, 40, 10, 26), ((203, 87, 6, 6), (190, 87, 5, 4))),
             ((182, 87, 176, 70, 170, 54, 8, 20), ((112, 87, 4, 4),))]
PALM_SW = (2.5, 2.0, 1.6)


class Ov:
    def __init__(self):
        self.ch = np.full((ROWS, COLS), -1, np.int16)
        self.col = np.zeros((ROWS, COLS, 3), np.uint8)

    def clear(self):
        self.ch.fill(-1)

    def put(self, x, y, c, rgb):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < COLS and 0 <= y < ROWS:
            self.ch[y, x] = CI[c]
            self.col[y, x] = rgb


def dirchar(dx, dy):
    if abs(dy) < 0.4 * abs(dx):
        return "-"
    if abs(dx) < 0.4 * abs(dy):
        return "|"
    return "/" if dx * dy < 0 else "\\"


def u8(c):
    return np.clip(c, 0, 255).astype(np.uint8)


def trunk(ov, x0, y0, cx, cy, x1, y1, w0, w1, sway, ps):
    k = 0.40 + 0.60 * ps
    rim = np.array((240, 156, 92), np.float32) * k
    n = 190
    for i in range(n + 1):
        s = i / n
        m = 1 - s
        x = m * m * x0 + 2 * m * s * cx + s * s * (x1 + sway * s * s)
        y = m * m * y0 + 2 * m * s * cy + s * s * y1
        hw = w0 + (w1 - w0) * s
        for j in range(-int(hw) - 1, int(hw) + 2):
            u = j / (hw + 0.5)
            if abs(u) > 1:
                continue
            ring = 0.62 if int(y * 1.2) % 3 == 0 else 1.0
            shade = 0.55 + 0.45 * (u * 0.5 + 0.5)
            base = np.array((150, 108, 74), np.float32) * ring * shade * k
            col = lerp(base, rim, max(0.0, (u - 0.35) / 0.65) * 0.9)
            ov.put(x + j, y, "#" if u > 0.2 else "%", u8(col))


def frond(ov, cx, cy, ang, L, droop, t, ph, ps):
    k = 0.40 + 0.60 * ps
    n = int(L * 1.7)
    shadow = (18 * k, 72 * k, 50 * k)
    mid = (52 * k, 140 * k, 66 * k)
    lit_c = (176 * k, 214 * k, 96 * k)
    midd = tuple(int(c * 0.8) for c in mid)
    for i in range(n + 1):
        s = i / n
        a = ang + 0.05 * math.sin(t * 0.9 + ph) * (0.3 + s)
        x = cx + math.cos(a) * L * s
        y = cy + (math.sin(a) * L * s + droop * L * s * s) / ASP
        ov.put(x, y, "=", midd)
        if i < 3:
            continue
        ll = 8.5 * (1 - 0.5 * s) * (0.5 + 0.5 * math.sin(s * 3.14))
        tx, ty = math.cos(a), math.sin(a) + 2 * droop * s
        tl = math.hypot(tx, ty) or 1.0
        tx, ty = tx / tl, ty / tl
        nx, ny = -ty, tx
        for side in (-1, 1):
            for kk in range(1, int(ll) + 1):
                dx = (nx * side * 0.75 + tx * 0.45)
                dy = (ny * side * 0.75 + ty * 0.45) + kk * 0.07
                lx = x + dx * kk
                ly = y + (dy * kk) / ASP
                hsh = ((i * 31 + kk * 17 + side * 7) % 11) / 11.0
                lit = min(1.0, max(0.0, 0.30 + 0.9 * max(0.0, dx) + 0.07 * (1 - dy) + 0.25 * hsh))
                f1 = min(1.0, lit * 1.6)
                f2 = min(1.0, max(0.0, lit - 0.55) * 1.8)
                col = tuple(int((shadow[q] + (mid[q] - shadow[q]) * f1) * (1 - f2) + lit_c[q] * f2) for q in range(3))
                ov.put(lx, ly, dirchar(dx, dy), col)


def palm(ov, bx, by, cx_, cy_, topx, topy, nf, L, t, ps, sw):
    sway = sw * math.sin(t * 0.7)
    trunk(ov, bx, by, cx_, cy_, topx, topy, 2.8 * L / 34, 1.3 * L / 34, sway, ps)
    hx, hy = topx + sway, topy
    k = 0.40 + 0.60 * ps
    for q in range(4):                                   # old drooping fronds
        a = math.pi * (0.62 + 0.25 * q) if q < 2 else math.pi * (0.38 - 0.25 * (q - 2))
        frond(ov, hx, hy + 0.6, a, L * 0.62, 1.6, t, q * 1.3, ps)
    for q in range(nf):
        ang = -math.pi * 0.99 + q * (math.pi * 0.98) / (nf - 1)
        ang += 0.10 * math.sin(q * 2.1)
        droop = 0.50 + 0.38 * abs(math.cos(ang))
        frond(ov, hx, hy, ang, L * (0.78 + 0.22 * math.sin(q * 1.7 + 1.0)), droop, t, q * 0.9, ps)
    for q in range(6):                                   # coconut cluster
        ov.put(hx - 2 + (q % 3) * 1.6, hy + 1.0 + (q // 3) * 0.9, "O", u8(np.array((120, 84, 46), np.float32) * k))


def tuft(ov, x, y, n, h, t, ps):
    k = 0.40 + 0.60 * ps
    for q in range(n):
        a = -math.pi / 2 + (q - n / 2) * 0.28 + 0.06 * math.sin(t * 1.2 + q)
        for i in range(int(h)):
            s = i / h
            xx = x + math.cos(a) * i * 0.9 + s * s * (q - n / 2) * 0.5
            yy = y + math.sin(a) * i / ASP * 1.0
            col = lerp(np.array((34, 104, 54), np.float32), np.array((170, 210, 96), np.float32), s * 0.8) * k
            ov.put(xx, yy, "|" if s < 0.6 else "/", u8(col))


def boat(ov, t, ps):
    bx = 168 + 24 * math.sin(t * 0.05)
    by = HOR + 3 + 0.5 * math.sin(t * 1.1)
    for k in range(-4, 5):
        ov.put(bx + k, by, "=", (34, 24, 28))
    ov.put(bx - 5, by - 1, "\\", (34, 24, 28))
    ov.put(bx + 5, by - 1, "/", (34, 24, 28))
    sail = lerp(np.array((120, 110, 140), np.float32), np.array((252, 216, 182), np.float32), ps).astype(np.uint8)
    for k in range(8):
        for j in range(0, int(k * 0.55) + 1):
            ov.put(bx + 1 + j, by - 8 + k, ":", sail)
        ov.put(bx, by - 8 + k, "|", (40, 30, 34))
    for k in range(4):
        ov.put(bx - 1 - k * 0.3, by - 5 + k, ":", (230, 190, 170) if ps > 0.3 else (90, 90, 120))


def gulls(ov, t, p):
    if p < 0.5:
        return
    for i in range(4):
        x = ((t - 6.0) * (2.4 + 0.5 * i) + i * 53) % (COLS + 40) - 20
        y = 8 + i * 4.5 + 3.5 * math.sin(t * 0.5 + i * 1.7)
        up = math.sin(t * 6.5 + i * 2.0) > 0.0
        for dx, c in ((-1, "\\" if up else "/"), (0, "v" if up else "^"), (1, "/" if up else "\\")):
            ov.put(x + dx, y + (0.0 if up else 0.6), c, (34, 26, 40))


def meteor(ov, t):
    s = (t - 2.2) / 0.9
    if 0 <= s <= 1:
        for k in range(14):
            q = s - k * 0.025
            if q >= 0:
                ov.put(40 + q * 90, 4 + q * 20, "." if k else "*", (int(255 * (1 - k / 14)),) * 3)


def make_vignette():
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    cx, cy = WIDTH / 2, HEIGHT * 0.45
    maxd = math.hypot(cx, cy)
    for i in range(46, 0, -1):
        k = i / 46
        rw = int(maxd * k * 2.1)
        pygame.draw.ellipse(surf, (0, 0, 0, int(96 * (k ** 2.4))),
                            pygame.Rect(int(cx - rw / 2), int(cy - rw / 2), rw, rw), 0)
    inv = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    inv.fill((0, 0, 0, 96))
    inv.blit(surf, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)
    return inv


PALM_LAYERS = []


def render(t, ov):
    if not PALM_LAYERS:
        PALM_LAYERS.extend([[Ov(), -1] for _ in PALM_DEFS])
    p = float(sm((t - 0.3) / 9.0))
    ps = float(sm((t - 1.2) / 8.0))
    # ---- sky
    top, hor = lerp(TOP_N, TOP_G, p), lerp(HOR_N, HOR_G, p)
    g = np.clip(Y / HOR, 0, 1)
    sky = top + (hor - top) * S3(g ** 1.6)
    mw = np.exp(-((g - 0.64) / 0.2) ** 2) * p
    sky = sky * (1 - 0.5 * S3(mw)) + MID_G * 0.5 * S3(mw)
    sy = HOR + 12 - 22 * ps
    d = np.hypot(X - SUNX, (Y - sy) * ASP)
    ray = 0.5 + 0.5 * np.sin(np.arctan2((Y - sy) * ASP, X - SUNX) * 12 + t * 0.12)
    glow = np.exp(-d / 17) * 0.9 + np.exp(-d / 60) * 0.36 + np.exp(-d / 38) * ray * 0.08
    sky = sky + S3(glow * ps) * WARM * 0.72
    sky = lerp(sky, SUNC, S3(sm((8.5 - d) / 1.2) * (Y < HOR) * ps))
    # ---- clouds
    sh = int(t * 2.4) % COLS
    cl = np.full((ROWS, COLS), 0.4, np.float32)
    cl[:HOR] = CLOUD[:, sh:sh + COLS]
    cm_full = sm((cl - 0.52) / 0.20) * (0.55 + 0.45 * g) * (0.25 + 0.75 * p) * (Y < HOR)
    lit = np.clip(np.exp(-d / 85) * ps + 0.2, 0, 1)
    ccol = lerp(np.array((96, 76, 126), np.float32), np.array((255, 176, 122), np.float32), S3(lit)) * S3(0.75 + 0.5 * (1 - cl))
    sky = lerp(sky, ccol, S3(cm_full * 0.88))
    # ---- stars, island
    tw = 0.6 + 0.4 * np.sin(t * 2.0 + STARPH)
    sky = sky + S3(STAR * tw * (1 - p) * (Y < HOR - 1)) * 230
    isl = (Y < HOR) & (Y >= HOR - 3.2 * np.exp(-((X - 36) / 15) ** 2) - 1.6 * np.exp(-((X - 62) / 9) ** 2))
    sky = np.where(S3(isl & (np.exp(-((X - 36) / 15) ** 2) > 0.05)), lerp(np.array((52, 60, 92), np.float32), np.array((70, 56, 90), np.float32), p) * 0.8, sky)
    rgb = sky
    ch = np.zeros((ROWS, COLS), np.int16) - 1
    # ---- sea
    s_ = 0.5 + 0.5 * math.sin(t * 0.55)
    s_ = s_ * s_ * (3 - 2 * s_)
    ys = SH + 4.0 * s_ + 1.1 * np.sin(X * 0.06 + t * 0.35) + 0.7 * np.sin(X * 0.17 - t * 0.6)
    sea = (Y >= HOR) & (Y < ys)
    dd = np.clip((Y - HOR) / (SH - HOR), 0, 1.2)
    u = 1.0 / (dd * 0.9 + 0.07)
    FN = FOAMN[:, :COLS]
    FN2 = np.roll(FOAMN, COLS // 2 + int(t * 3), axis=1)[:, :COLS]
    p1 = u * 3.0 - t * 0.85 + 0.8 * np.sin(X * 0.02 + u * 0.4) + 1.6 * (SANDT - 0.5)
    p2 = u * 6.4 - t * 1.55 + X * 0.012 + 3.0 * (FN - 0.5)
    p3 = u * 13.0 - t * 2.9 + X * 0.06 + 6.0 * (FN2 - 0.5)
    damp = 0.35 + 0.65 * dd
    h = 0.55 * np.sin(p1) + 0.30 * np.sin(p2) + 0.15 * dd * np.sin(p3)
    crest = sm((h - 0.30) / 0.5)
    trough = sm((-h - 0.10) / 0.6)
    deep, shal = lerp(DEEP_N, DEEP_G, p), lerp(SHAL_N, SHAL_G, p)
    wcol = deep + (shal - deep) * S3(sm(dd * 1.1) ** 1.2)
    wcol = wcol * S3(0.86 + 0.28 * FN2)                                   # wind patches
    wcol = wcol * S3(1 + 0.55 * np.clip(h, -1, 1) * damp - 0.28 * trough)   # swell shading
    turq = lerp(np.array((30, 120, 130), np.float32), np.array((96, 224, 190), np.float32), 0.4 + 0.6 * p)
    wcol = lerp(wcol, turq, S3(crest * 0.6 * sm((dd - 0.15) / 0.4)))        # light through the crests
    horc = hor + S3(np.exp(-((X - SUNX) / 40) ** 2) * ps) * WARM * 0.6
    fres = np.exp(-dd * 3.2)
    wcol = wcol * S3(1 - 0.65 * fres) + horc * S3(0.62 * fres)
    wcol = wcol + S3(0.45 * crest * ps * np.exp(-((X - SUNX) / (40 + dd * 90)) ** 2)) * np.array((255, 200, 140), np.float32)
    env = np.exp(-((X - SUNX) / (5 + 60 * dd)) ** 2) * (1 - np.exp(-dd * 6))
    rs = ps * env
    wcol = wcol + S3(0.5 * rs * (0.3 + 0.7 * sm(h * 0.9 + 0.4))) * WARM
    rnd = np.random.random((ROWS, COLS)).astype(np.float32)
    spk = (rnd < rs * 0.62 * (0.4 + crest)) & sea
    wcol = np.where(S3(spk), np.array((255, 232, 176), np.float32), wcol)
    ccap = sea & (dd > 0.2) & (((h > 0.62) & (FN > 0.55)) | ((crest > 0.5) & (FN2 > 0.74) & (dd > 0.3)))
    wcol = np.where(S3(ccap), lerp(wcol, np.array((250, 238, 228), np.float32), 0.7), wcol)
    rgb = np.where(S3(sea), wcol, rgb)
    ch = np.where(sea & (crest > 0.45), CI["~"], ch)
    ch = np.where(sea & (trough > 0.5), CI["-"], ch)
    ch = np.where(ccap, np.where(DITH > 0.5, CI["x"], CI["o"]), ch)
    ch = np.where(spk, np.where(rnd < rs * 0.12, CI["*"], CI["+"]), ch)
    # ---- sand
    land = Y >= ys
    dry = lerp(SAND_N, SAND_G, p) * S3(0.94 + 0.34 * (SANDT - 0.5) + 0.05 * np.sin(X * 0.35 + Y * 0.9 + SANDT * 6)
                                       + 0.05 * np.sin(X * 0.04 + Y * 0.3) + 0.04 * np.sin(X * 1.3 + Y * 2.1 + SANDT * 12))
    dry = dry + S3(np.exp(-((X - SUNX) / 70) ** 2) * 0.12 * ps) * WARM
    wedge = SH + 9 + 1.3 * np.sin(X * 0.05)
    wet = sm((wedge - Y) / 5.0)
    wetc = dry * 0.5 + np.array((30, 20, 24), np.float32)
    scol = lerp(dry, wetc, S3(wet * 0.85))
    refl = np.exp(-((X - SUNX) / (18 + np.clip(Y - SH, 0, 30) * 6)) ** 2) * wet * ps
    scol = scol + S3(0.55 * refl * (0.5 + 0.5 * FOAMN[:, :COLS])) * np.array((255, 170, 110), np.float32)
    film = np.exp(-((Y - (ys + 1.6)) / 2.4) ** 2) * 0.55
    scol = scol * S3(1 - film * 0.5)
    rgb = np.where(S3(land), scol, rgb)
    # ---- foam
    fn = np.roll(FOAMN, int(t * 7), axis=1)[:, :COLS]
    f0 = np.exp(-((Y - ys) / 1.2) ** 2)
    f1 = np.exp(-((Y - (ys - 5 - 1.6 * np.sin(X * 0.09 + t * 0.4))) / 0.9) ** 2) * 0.75
    f2 = np.exp(-((Y - (ys - 10 - 2.0 * np.sin(X * 0.07 - t * 0.3))) / 0.8) ** 2) * 0.5
    foam = np.clip((f0 + f1 + f2) * (0.55 + 0.9 * fn) - 0.28, 0, 1) * (Y > HOR + 4)
    sf = sm(foam * 1.8)
    fcol = lerp(np.array((70, 80, 112), np.float32), np.array((255, 244, 232), np.float32), 0.35 + 0.65 * p)
    rgb = lerp(rgb, fcol, S3(sf))
    ch = np.where(sf > 0.55, np.where(DITH > 0.5, CI["o"], CI["*"]), np.where(sf > 0.25, CI[":"], ch))
    # ---- characters from luminance
    rgb = rgb + S3(np.exp(-np.abs(Y - HOR + 0.5) / 2.0) * 0.22 * ps) * np.array((255, 200, 150), np.float32)
    rgb = np.clip(rgb * 1.10 + 6, 0, 255)
    lum = np.clip((rgb @ np.array((0.3, 0.59, 0.11), np.float32)) / 255.0, 0, 1)
    idx = np.clip(7 + np.floor(lum * 7.0 + DITH * 1.6), 7, NR - 1).astype(np.int16)
    idx = np.where(ch >= 0, ch, idx)
    # ---- overlays
    ov.clear()
    if t < 4:
        meteor(ov, t)
    fno = int(t * FPS)
    for i, (args, tufts) in enumerate(PALM_DEFS):
        lay = PALM_LAYERS[i]
        if lay[1] < 0 or (fno + i) % 4 == 0:
            lay[0].clear()
            palm(lay[0], *args, t, ps, PALM_SW[i])
            for gx, gy, gn, gh in tufts:
                tuft(lay[0], gx, gy, gn, gh, t, ps)
            lay[1] = fno
        m = lay[0].ch >= 0
        np.copyto(ov.ch, lay[0].ch, where=m)
        np.copyto(ov.col, lay[0].col, where=S3(m))
    boat(ov, t, ps)
    gulls(ov, t, p)
    for sx, sy_, c, col in SHELLS:
        ov.put(sx, sy_, c, col)
    idx = np.where(ov.ch >= 0, ov.ch, idx)
    col = np.where(S3(ov.ch >= 0), ov.col, np.clip(rgb + S3(DITH - 0.5) * 14, 0, 255)).astype(np.uint8)
    return idx, col


def main():
    test = bool(os.environ.get("BQ_TEST"))
    if test:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Beach - letter animation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("menlo,dejavusansmono,consolas,monospace", 12, bold=True)
    vignette = make_vignette()
    ov = Ov()
    glyphs = {}
    px = np.arange(COLS) * CW
    py = np.arange(ROWS) * CH
    PX = np.tile(px, (ROWS, 1))
    PY = np.tile(py[:, None], (1, COLS))

    def present(idx, col):
        key = (idx.astype(np.int32) << 12) | ((col[..., 0] >> 4).astype(np.int32) << 8) \
            | ((col[..., 1] >> 4).astype(np.int32) << 4) | (col[..., 2] >> 4).astype(np.int32)
        for k in np.unique(key).tolist():
            if k not in glyphs:
                c = k >> 12
                rgb = (((k >> 8) & 15) * 17, ((k >> 4) & 15) * 17, (k & 15) * 17)
                glyphs[k] = font.render(RAMP[c], True, rgb)
        kk = key.ravel().tolist()
        pos = list(zip(PX.ravel().tolist(), PY.ravel().tolist()))
        screen.fill(BG)
        screen.blits([(glyphs[a], b) for a, b in zip(kk, pos)], doreturn=False)
        screen.blit(vignette, (0, 0))
        small = pygame.transform.smoothscale(screen, (WIDTH // 7, HEIGHT // 7))
        small = pygame.transform.smoothscale(small, (WIDTH // 14, HEIGHT // 14))
        halo = pygame.transform.smoothscale(small, (WIDTH, HEIGHT))
        halo.set_alpha(80)
        screen.blit(halo, (0, 0), special_flags=pygame.BLEND_ADD)
        pygame.display.flip()

    if test:
        out = os.environ.get("BQ_OUT", ".")
        for tg in [float(v) for v in os.environ.get("BQ_T", "2,6,14").split(",")]:
            t0 = time.time()
            idx, col = render(tg, ov)
            t1 = time.time()
            present(idx, col)
            print("t", tg, "render ms", round((t1 - t0) * 1000), "present ms", round((time.time() - t1) * 1000))
            pygame.image.save(screen, os.path.join(out, "beach_%02d.png" % int(tg)))
        pygame.quit()
        return

    t = 0.0
    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        t += dt
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q):
                running = False
        idx, col = render(t, ov)
        present(idx, col)
    pygame.quit()


if __name__ == "__main__":
    main()
