"""Christmas Eve - ultra-fine letter animation (pygame + numpy, text characters only).

The scene assembles itself out of characters. R replays, Esc or Q quits.
"""

import math
import random

import numpy as np
import pygame

COLS, ROWS = 336, 130
CW, CH = 4, 7
W, H = COLS * CW, ROWS * CH
FPS = 30

CHARS = "@MWNQBR#DHKA8&%$0GOPUZXS47269315oaewcnuv*+=?<>;:~-,.'`^/\\|!()[]{}"
IDX = {c: i for i, c in enumerate(CHARS)}
DENSE = np.array([IDX[c] for c in "@MWNQBR#DHKA8&%$0"])
MID = np.array([IDX[c] for c in "GOPUZXS47269315oaewcnuv"])
LIGHT = np.array([IDX[c] for c in "*+=?<>;:~"])
FAINT = np.array([IDX[c] for c in "-,.'`:"])

rng = np.random.default_rng(12)
random.seed(12)
YY, XX = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
YA = YY * CH / CW                       # aspect-true vertical coordinate


def noise(sx, sy):
    g = rng.random((int(ROWS / sy) + 3, int(COLS / sx) + 3))
    x, y = XX / sx, YY / sy
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    a = g[y0, x0] * (1 - fx) + g[y0, x0 + 1] * fx
    b = g[y0 + 1, x0] * (1 - fx) + g[y0 + 1, x0 + 1] * fx
    return (a * (1 - fy) + b * fy).astype(np.float32)


rgb = np.zeros((ROWS, COLS, 3), np.float32)
char = np.zeros((ROWS, COLS), np.int16)
born = np.zeros((ROWS, COLS), np.float32)


def pick(pool, n):
    return pool[rng.integers(0, len(pool), n)]


def paint(mask, color, shade=1.0, pool=MID, t0=0.0, span=1.0, rise=True):
    """Fill a mask with characters; t0/span set when it appears on screen."""
    n = int(mask.sum())
    if not n:
        return
    s = np.broadcast_to(shade, mask.shape)[mask] if np.ndim(shade) else shade
    jitter = 0.93 + 0.14 * rng.random(n)
    rgb[mask] = np.clip(np.array(color, np.float32)[None, :] * (s * jitter)[:, None], 0, 255)
    char[mask] = pick(pool, n)
    ys = np.nonzero(mask)[0]
    k = (ys.max() - ys) / max(1, ys.max() - ys.min()) if rise else rng.random(n)
    born[mask] = t0 + span * (0.75 * k + 0.25 * rng.random(n))


def tri(cx, top, bottom, half, rough):
    k = (YY - top) / max(1, bottom - top)
    edge = half * k + (rough - 0.5) * 6 * np.clip(k * 3, 0, 1)
    return (k >= 0) & (k <= 1) & (np.abs(XX - cx) <= edge)


# ---------------- static scene ----------------
everywhere = np.ones((ROWS, COLS), bool)
g = (YY / ROWS)[..., None]
sky = np.array((8, 12, 38)) * (1 - g) + np.array((40, 62, 112)) * g
paint(everywhere, (1, 1, 1), 1.0, FAINT, 0.0, 2.0, False)
rgb[:] = sky * (0.75 + 0.7 * noise(9, 6))[..., None]

MX, MY = 52, 24
md = np.hypot(XX - MX, YA - MY * CH / CW)
halo = (md < 46) & (md >= 25)
rgb[halo] += (np.clip((46 - md[halo]) / 21, 0, 1) ** 2)[:, None] * np.array((70, 70, 80))
moon = md < 25
surf = 1.02 - 0.55 * np.clip(noise(11, 7) - 0.42, 0, 1) - 0.25 * np.clip(noise(5, 3) - 0.5, 0, 1) + 0.12 * (noise(2, 1) - 0.5)
for cx, cy, r in ((44, 18, 4.5), (60, 30, 6), (57, 15, 2.6), (40, 31, 3), (66, 22, 2.2), (50, 36, 2)):
    d = np.hypot(XX - cx, (YY - cy) * CH / CW)
    surf += np.where(d < r, -0.2, 0) + np.where((d >= r) & (d < r + 1.4) & (XX + YY < cx + cy), 0.22, 0)
limb = np.sqrt(np.clip(1 - (md / 26) ** 2, 0, 1))
for cx, cy, rx, ry, k in ((43, 19, 10, 6, .42), (56, 17, 7, 5, .36), (60, 28, 8, 6, .34), (47, 30, 6, 4, .3)):
    d = np.hypot((XX - cx) / rx, (YY - cy) / ry) + 0.7 * (noise(3, 2) - 0.5)
    surf -= k * np.clip((1.1 - d) * 2.5, 0, 1)
paint(moon, (236, 228, 204), np.clip(surf * (0.45 + 0.55 * limb), 0.2, 1.05), DENSE, 1.2, 1.6, False)


def fbm(seed):
    g = np.random.default_rng(seed)
    out = np.zeros(COLS, np.float32)
    for step, amp in ((84, 1.0), (37, 0.5), (15, 0.22), (6, 0.09), (2, 0.035)):
        pts = g.random(COLS // step + 3)
        out += amp * np.interp(np.arange(COLS) / step, np.arange(len(pts)), pts)
    return (out - out.min()) / (out.max() - out.min())


for base, amp, rock, snowc, t0, seed in ((84, 48, (58, 76, 122), (188, 204, 238), 1.6, 8),
                                         (93, 34, (30, 44, 84), (128, 152, 204), 2.3, 21)):
    ridge = base - amp * fbm(seed) ** 1.35
    slope = np.gradient(np.convolve(ridge, np.ones(5) / 5, "same"))
    depth = YY - ridge[None, :]
    m = depth >= 0
    # gullies run diagonally down from the ridge and catch the moonlight on one side
    u = XX + depth * np.where(slope[None, :] > 0, -0.9, 0.9) + 5 * noise(9, 6)
    gully = np.sin(u / 3.4) + 0.8 * np.sin(u / 8.1 + seed)
    face = np.clip(0.5 - slope[None, :] * 0.9 + gully * 0.22, 0, 1)
    fade = np.clip(depth / 55, 0, 1)
    paint(m, rock, 0.72 + 0.55 * face - 0.22 * fade, MID, t0, 1.4)
    cap = m & (depth < 6 + 17 * noise(4, 6) * (0.4 + face) + 7 * gully)
    paint(cap, snowc, 0.55 + 0.6 * face - 0.2 * fade + 0.1 * noise(2, 2), LIGHT, t0 + 0.8, 0.8)

for row, (bottom0, hmin, hmax, green, frost, n) in enumerate((
        (93, 9, 17, (26, 56, 82), (104, 134, 180), 95), (101, 17, 34, (12, 46, 50), (150, 180, 222), 46))):
    for i in range(n):
        cx = (i + random.random()) * COLS / n
        bottom = bottom0 + random.uniform(-2, 3)
        ht = random.uniform(hmin, hmax)
        t0 = 3.0 + row * 0.6 + i / n * 0.6
        k = 0.0
        while k < 1:
            top = bottom - ht + k * ht * 0.82
            m = tri(cx, top, top + ht * 0.2, ht * (0.07 + 0.19 * k), noise(1.3, 1.5))
            paint(m, green, 0.7 + 0.6 * noise(1.5, 1.5) - 0.02 * (XX - cx), MID, t0, 0.8)
            paint(m & (noise(2, 1.2) > 0.55) & (XX < cx) & (YY < top + ht * 0.14), frost, 0.9, LIGHT, t0 + 0.5, 0.5)
            k += 0.13

ground = 98 + 3 * np.sin(XX / 37) + 2 * np.sin(XX / 17 + 2)
m = YY >= ground
drift = np.sin((YY - ground) / 4.2 + 2.2 * np.sin(XX / 29) + 3 * noise(30, 9))
snowlit = 0.93 + 0.11 * drift + 0.12 * (noise(12, 4) - 0.5) - np.clip((YY - ground) / 85, 0, 0.36)
paint(m, (166, 188, 232), snowlit, LIGHT, 4.2, 1.2)
paint(m & (YY < ground + 1.5), (222, 234, 255), 1.0, DENSE, 4.6, 0.6)


def shadow_on(cx, cy, rx, ry, k=0.5):
    d = np.hypot((XX - cx) / rx, (YY - cy) / ry)
    rgb[:] = rgb * (1 - (k * np.clip(1.4 - d, 0, 1) * (YY >= ground))[..., None])


shadow_on(78, 110, 62, 7)
shadow_on(152, 119, 30, 6)
shadow_on(252, 119, 80, 9, 0.6)

# shovelled path of footprints to the door
for i in range(14):
    px0, py0 = 65 + i * 3.4 + (i % 2) * 4, 110 + i * 1.5
    d = np.hypot((XX - px0) / (1.6 + i * 0.12), (YY - py0) / (0.8 + i * 0.05))
    paint((d < 1) & (YY >= ground), (86, 108, 160), 1.0, FAINT, 6.0 + i * 0.1, 0.2)

# backdrop shown until the foreground arrives over it
bg_rgb, bg_char, bg_born = rgb.copy(), char.copy(), born.copy()

# cabin
CX0, CX1, CY0, CY1 = 26, 104, 79, 108
walls = (XX >= CX0) & (XX <= CX1) & (YY >= CY0) & (YY <= CY1)
log = 0.35 + 0.85 * np.abs(np.sin(YY * math.pi / 4)) ** 0.6 + 0.3 * (noise(9, 1) - 0.5) - 0.28 * np.clip((86 - YY) / 7, 0, 1)
paint(walls, (150, 88, 48), log, DENSE, 5.0, 1.2)
chim = (XX >= 82) & (XX <= 91) & (YY >= 54) & (YY <= 72)
paint(chim, (150, 70, 62), 0.7 + 0.5 * ((XX.astype(int) + 3 * (YY.astype(int) // 3)) % 5 > 0), DENSE, 5.8, 0.6)
roof = tri((CX0 + CX1) / 2, 58, CY0 + 1, 49, noise(3, 3) * 0 + 0.5)
paint(roof, (96, 42, 40), 0.55 + 0.6 * ((YY % 3) / 3) + 0.3 * (((XX.astype(int) + 2 * (YY.astype(int) // 3)) % 5) > 0), MID, 5.9, 0.9)
snowroof = roof & (np.abs(XX - 65) >= 49 * (YY - 58) / 22 - 8 - 7 * noise(5, 3))
paint(snowroof, (232, 241, 255), 1.08 - 0.28 * np.clip((XX - 40) / 70, 0, 1) + 0.12 * noise(3, 2), DENSE, 6.5, 0.8)
paint((XX >= 80) & (XX <= 93) & (YY >= 52) & (YY <= 54), (235, 242, 255), 1.0, DENSE, 6.8, 0.3)
ice = (YY > CY0) & (YY < CY0 + 1 + 6 * noise(1.2, 30)) & (XX >= CX0 - 3) & (XX <= CX1 + 3)
paint(ice, (175, 215, 255), 1.0, FAINT, 7.0, 0.5)
for ex in (CX0, CX1):
    for ey in range(CY0 + 3, CY1, 4):
        d = np.hypot(XX - ex, (YY - ey) * CH / CW)
        paint(d < 3.6, (196, 134, 78), 1.15 - d / 6, DENSE, 6.0, 0.6)
windows = np.zeros_like(walls)
for x0 in (34, 80):
    frame = (XX >= x0 - 2) & (XX <= x0 + 17) & (YY >= 85) & (YY <= 99)
    paint(frame, (70, 36, 24), 1.0, DENSE, 6.6, 0.5)
    win = (XX >= x0) & (XX <= x0 + 15) & (YY >= 86) & (YY <= 98)
    win &= ~((np.abs(XX - x0 - 7.5) < 1) | (np.abs(YY - 92) < 1))
    paint(win, (255, 190, 80), 1.15 - np.hypot(XX - x0 - 8, (YY - 93) * 1.6) / 34, DENSE, 7.2, 0.5)
    windows |= win
door = (XX >= 58) & (XX <= 72) & (YY >= 87) & (YY <= CY1)
paint(door, (120, 40, 34), 0.75 + 0.45 * (XX.astype(int) % 5 > 0), DENSE, 6.8, 0.6)
wd = np.hypot(XX - 65, (YY - 93) * CH / CW)
paint((wd < 7) & (wd > 3.5), (50, 160, 80), 0.8 + 0.7 * noise(1, 1), DENSE, 7.6, 0.4)
paint((np.abs(XX - 65) < 3) & (np.abs(YY - 97) < 2), (240, 40, 50), 1.0, DENSE, 7.9, 0.3)

side = (XX > CX1) & (XX <= CX1 + 20) & (YY >= CY0 - (XX - CX1) * 0.25) & (YY <= CY1 - (XX - CX1) * 0.35)
log2 = 0.2 + 0.5 * np.abs(np.sin((YY + (XX - CX1) * 0.3) * math.pi / 4)) ** 0.6
paint(side, (130, 76, 44), log2, DENSE, 5.3, 1.0)
sw = (XX >= 110) & (XX <= 119) & (YY >= 84 - (XX - 110) * 0.3) & (YY <= 95 - (XX - 110) * 0.3)
paint(sw, (240, 160, 60), 0.9, DENSE, 7.3, 0.4)
paint(sw & ((np.abs(XX - 114.5) < 0.8) | (np.abs(YY - 88 + (XX - 110) * 0.3) < 0.8)), (60, 30, 20), 1.0, DENSE, 7.5, 0.3)
slope_top = 58 + (XX - 65) * 0.02
rx_ = XX - (YY - 58) * 49 / 22
rside = (rx_ > 65) & (rx_ <= 87) & (YY >= 58) & (YY <= 80) & (XX > 65)
paint(rside, (206, 220, 248), 0.95 - 0.35 * (rx_ - 65) / 22 + 0.18 * noise(4, 2) - 0.2 * ((YY % 5) < 1), DENSE, 6.4, 0.9)

# snowman
for cx, cy, r, t0 in ((140, 111, 17, 7.0), (140, 100, 12, 7.3), (140, 92, 9, 7.6)):
    d = np.hypot(XX - cx, (YY - cy) * CH / CW)
    lit = 1.22 - np.hypot(XX - cx + r * 0.4, (YY - cy) * CH / CW + r * 0.4) / (r * 2.3)
    paint(d < r + 1.6, (30, 46, 96), 1.0, DENSE, t0, 0.5)
    paint(d < r, (248, 250, 255), 1.0, DENSE, t0, 0.5)
    nx, ny = (XX - cx) / r, (YY - cy) * CH / CW / r
    lam = np.clip(-0.6 * nx - 0.5 * ny + 0.62 * np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1)), 0, 1)
    ball = np.array((70, 96, 160)) + np.array((170, 150, 92)) * lam[d < r][:, None]
    rgb[d < r] = ball * (0.95 + 0.1 * noise(1.5, 1.5)[d < r])[:, None]
paint((np.abs(XX - 140) <= 9) & (np.abs(YY - 96) <= 1), (225, 45, 50), 1.0, DENSE, 8.0, 0.2)
paint((XX >= 144) & (XX <= 148) & (YY >= 96) & (YY <= 104), (225, 45, 50), 0.9, DENSE, 8.1, 0.3)
paint((np.abs(XX - 140) <= 10) & (np.abs(YY - 86) <= 1), (78, 78, 104), 1.4, DENSE, 8.1, 0.2)
paint((np.abs(XX - 140) <= 6) & (YY >= 78) & (YY < 86), (72, 72, 100), 1.3, DENSE, 8.2, 0.3)
for ex in (137, 143):
    paint((np.abs(XX - ex) < 1.2) & (np.abs(YY - 90) < 1), (20, 20, 30), 1.0, DENSE, 8.4, 0.1)
paint((XX >= 140) & (XX <= 148) & (np.abs(YY - 93 - (XX - 140) * 0.1) < 0.9), (255, 140, 30), 1.0, DENSE, 8.5, 0.2)
for dirn in (-1, 1):
    u = (XX - 140) * dirn
    paint((u > 10) & (u < 27) & (np.abs(YY - 100 + (u - 10) * 0.45) < 0.8), (130, 90, 60), 1.0, MID, 8.3, 0.4)

# the big tree
TX, TOP, BOT = 236, 22, 110
trunk = (np.abs(XX - TX) <= 8) & (YY >= BOT - 4) & (YY <= 118)
paint(trunk, (118, 74, 42), 0.6 + 0.8 * noise(1.5, 8), DENSE, 5.0, 0.6)
tree = np.zeros_like(trunk)
core = tri(TX, TOP + 4, BOT - 3, 46, noise(3, 3))
paint(core, (8, 42, 32), 0.7 + 0.6 * noise(2, 2), DENSE, 5.4, 2.6)
tree |= core
boughs = []
y = TOP + 3.0
while y < BOT - 1:
    k = (y - TOP) / (BOT - TOP)
    reach = 4 + 70 * k ** 0.95
    for side in (-1, 1):
        for frac in (1.0, 0.62, 0.3):
            boughs.append((y + random.uniform(-2, 2) + (1 - frac) * 3, side,
                           reach * frac * random.uniform(0.82, 1.12)))
    boughs.append((y + 2, random.choice((-1, 1)), reach * 0.12))
    y += 4.3
boughs.sort()
for y, side, length in boughs:
    u = (XX - TX) * side / max(1.0, length)
    spine = y - 2 + u * length * 0.16 + 7 * u ** 2 * min(1, length / 30) - 6 * np.clip(u - 0.72, 0, 1) ** 1.2 * min(1, length / 30)
    thick = (1.2 + 4.2 * np.clip(1 - u, 0, 1) ** 0.6) * min(1.0, 0.45 + length / 40)
    rag = 2.6 * (noise(1.2, 1.5) - 0.5)
    d = YY - spine
    m = (u >= -0.05) & (u <= 1) & (YY <= BOT + 1) & (d >= -thick * 0.55 + rag) & (d <= thick + rag * 2)
    lit = np.clip(0.55 - d / (thick * 1.7), 0, 1)
    side_light = 1.12 if side < 0 else 0.86
    shade = (0.34 + 0.95 * lit + 0.55 * (noise(1.6, 1.0) - 0.5) + 0.2 * np.clip(u, 0, 1)) * side_light
    t0 = 5.6 + (BOT - y) / (BOT - TOP) * 0.4 + (BOT - y) / 40
    paint(m, (30, 128, 72), shade, MID, 5.6 + (BOT - y) / (BOT - TOP) * 2.6, 0.7)
    paint(m & (lit > 0.62) & (noise(1.4, 1) > 0.58), (112, 196, 130), side_light, LIGHT, t0, 0.5)
    paint(m & (d < -thick * 0.22 + rag) & (u > 0.35) & (noise(5, 2) > 0.45), (214, 230, 255),
          side_light * 0.95, DENSE, 8.0 + (BOT - y) / 90, 0.6)
    tree |= m

# garlands and ornaments
for i in range(6):
    yc = 41 + i * 12
    wave = yc + (XX - TX) * 0.16 + 3 * np.sin((XX - TX) / 11 + i)
    paint(tree & (np.abs(YY - wave) < 1.0), (255, 208, 90), 0.75 + 0.5 * (np.sin(XX * 1.4) > 0), LIGHT,
          9.0 + i * 0.15, 0.7, False)

COLORS = [(232, 40, 56), (255, 196, 56), (60, 140, 255), (200, 80, 235), (230, 236, 250)]
placed = []
for _ in range(900):
    x, y = random.randrange(150, 320), random.randrange(34, 107)
    if tree[y, x] and tree[y, max(0, x - 4)] and tree[y, min(COLS - 1, x + 4)] \
            and all(math.hypot(x - a, (y - b) * 1.75) > 14 for a, b in placed):
        placed.append((x, y))
for i, (x, y) in enumerate(placed):
    d = np.hypot(XX - x, (YY - y) * CH / CW)
    shine = np.hypot(XX - x + 1.5, (YY - y) * CH / CW + 1.5)
    paint(np.hypot(XX - x - 1, (YY - y - 1) * CH / CW) < 5, (6, 30, 24), 1.0, DENSE, 9.6 + i / len(placed) * 1.6, 0.3)
    paint(d < 4.3, COLORS[i % 5], 1.3 - shine / 9, DENSE, 9.6 + i / len(placed) * 1.6, 0.3)
    paint(shine < 1.3, (255, 255, 255), 1.0, LIGHT, 10.0 + i / len(placed) * 1.6, 0.2)

lights = []
while len(lights) < 190:
    x, y = random.randrange(150, 320), random.randrange(28, 108)
    if tree[y, x]:
        lights.append((x, y, random.random() * 6.28, random.choice(COLORS[:4] + [(255, 240, 180)])))

# presents
for x0, w, h, col, rib in ((168, 26, 14, (205, 36, 52), (255, 214, 90)), (196, 18, 9, (40, 110, 220), (235, 240, 255)),
                          (250, 30, 12, (40, 150, 80), (240, 60, 60)), (283, 20, 17, (150, 70, 200), (255, 214, 90)),
                          (306, 17, 10, (232, 150, 40), (240, 50, 60))):
    y1 = 122
    y0 = y1 - h
    box = (XX >= x0) & (XX < x0 + w) & (YY >= y0) & (YY <= y1)
    paint(box, col, 1.2 - 0.6 * (XX - x0) / w, DENSE, 11.0 + x0 / 900, 0.6)
    paint((XX >= x0 - 1) & (XX <= x0 + w) & (YY >= y0) & (YY <= y0 + 2), col, 1.35, DENSE, 11.5 + x0 / 900, 0.2)
    lift = y0 - YY
    top = (lift > 0) & (lift <= 5) & (XX >= x0 + lift) & (XX < x0 + w + lift)
    paint(top, col, 1.3, DENSE, 11.3 + x0 / 900, 0.3)
    over = XX - (x0 + w) + 1
    flank = (over > 0) & (over <= 5) & (YY >= y0 - over) & (YY <= y1 - over)
    paint(flank, col, 0.42, DENSE, 11.3 + x0 / 900, 0.5)
    mid = x0 + w // 2
    paint(top & (np.abs(XX - mid - lift) <= 1.5), rib, 1.1, DENSE, 11.8 + x0 / 900, 0.2)
    paint(box & (np.abs(XX - mid) <= 1.5), rib, 1.0, DENSE, 11.7 + x0 / 900, 0.3)
    for s in (-1, 1):
        d = np.hypot(XX - mid - s * 4, (YY - y0 + 2) * CH / CW)
        paint((d < 4.5) & (d > 1.8), rib, 1.0, DENSE, 12.0 + x0 / 900, 0.3)

# title
pygame.init()
tf = pygame.font.SysFont("georgia,timesnewroman", 80, bold=True)
txt = tf.render("Merry Christmas", True, (255, 255, 255))
txt = pygame.transform.smoothscale(txt, (184, int(184 * txt.get_height() / txt.get_width() * CW / CH)))
a = pygame.surfarray.array_alpha(txt).T > 110
title = np.zeros((ROWS, COLS), bool)
y0, x0 = 1, 76
title[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
shadow = np.roll(title, (1, 2), (0, 1)) & ~title
paint(shadow, (90, 14, 30), 1.0, DENSE, 12.5, 1.2, False)
paint(title, (255, 214, 120), 1.3 - (YY - 5) / 34, DENSE, 12.5, 1.5, False)
born[title | shadow] = 12.5 + (XX[title | shadow] - x0) / 184 * 2.0

# glow from lights onto the snow
for gx, gy, rad, col in ((42, 112, 34, (110, 70, 10)), (88, 112, 34, (110, 70, 10)), (236, 116, 90, (50, 38, 12))):
    k = np.clip(1 - np.hypot((XX - gx), (YY - gy) * 3) / rad, 0, 1) * (YY >= ground)
    rgb = np.clip(rgb + k[..., None] * np.array(col, np.float32), 0, 255)

# ---------------- animation ----------------
SPEED = 0.45                             # smaller = the scene builds faster
born *= SPEED
bg_born *= SPEED
def make_sleigh(frame):
    K = 16                                      # supersample: drawing units are cells wide
    w, h = 130, 46
    s = pygame.Surface((w * K, h * K), pygame.SRCALPHA)

    def P(pts):
        return [(x * K, y * K) for x, y in pts]

    def poly(c, pts):
        pygame.draw.polygon(s, c, P(pts))

    def line(c, pts, wd):
        pygame.draw.lines(s, c, False, P(pts), int(wd * K))
        for x, y in P(pts):
            pygame.draw.circle(s, c, (x, y), int(wd * K / 2))

    def oval(c, x, y, rx, ry):
        pygame.draw.ellipse(s, c, ((x - rx) * K, (y - ry) * K, 2 * rx * K, 2 * ry * K))

    gold, red, dred, white = (255, 196, 70), (214, 30, 40), (140, 16, 30), (245, 248, 255)
    oval((126, 88, 50), 9, 19, 7.5, 9)          # sack
    oval((150, 108, 64), 8, 17, 4.5, 5)
    line((90, 62, 36), [(7, 11), (10, 9), (12, 12)], 1.6)
    poly(red, [(3, 22), (6, 27), (9, 34), (31, 34), (37, 29), (40, 21), (36, 18), (32, 26), (15, 26), (10, 20)])
    poly(dred, [(9, 31), (10, 34), (31, 34), (35, 31)])
    line(gold, [(3, 22), (10, 20), (15, 26), (32, 26), (36, 18), (40, 21)], 1.1)
    line(gold, [(5, 40), (34, 40), (40, 37), (41, 32), (38, 31)], 1.3)
    for x in (12, 27):
        line(gold, [(x, 34), (x + 1, 40)], 1.0)
    oval(red, 23, 20, 6.5, 8)                   # santa
    line(red, [(24, 17), (31, 20), (36, 17)], 3.2)
    oval((40, 30, 30), 36.5, 16.5, 2, 2)
    line((40, 30, 30), [(18, 24), (29, 24)], 1.4)
    oval((240, 190, 160), 25, 10, 3.6, 3.8)
    oval(white, 26, 14, 4.2, 4.6)
    poly(red, [(21, 8), (29, 8), (17, 1)])
    line(white, [(21, 8), (29, 8)], 1.8)
    oval(white, 17, 1.8, 1.8, 1.8)

    for n, ox in enumerate((52, 78, 104)):
        ph = frame * math.pi / 3 + n * 1.7
        bob = math.sin(ph) * 2
        y = 22 + bob
        brown, dark, tan = (168, 108, 62), (100, 62, 38), (224, 190, 146)
        for hipx, off, c in ((ox + 4, 0.0, dark), (ox + 16, 2.6, dark), (ox + 6, 0.9, brown), (ox + 18, 3.5, brown)):
            a = math.sin(ph + off) * 0.85
            knee = (hipx + math.sin(a) * 8, y + 3 + math.cos(a) * 7)
            bend = a - 0.7 if hipx < ox + 10 else a + 0.6
            foot = (knee[0] + math.sin(bend) * 7, knee[1] + math.cos(bend) * 7)
            line(c, [(hipx, y + 3), knee], 2.2)
            line(c, [knee, foot], 1.4)
            oval((60, 44, 36), foot[0], foot[1], 1.1, 1.1)
        oval(brown, ox + 11, y, 10.5, 6)
        oval(tan, ox + 11, y + 3, 7, 2.6)
        oval(tan, ox + 1.5, y - 1, 2.4, 3.4)
        poly(brown, [(ox + 15, y - 4), (ox + 20, y + 1), (ox + 25, y - 9), (ox + 21, y - 11)])
        oval(brown, ox + 23.5, y - 11, 3.6, 3.2)
        poly(brown, [(ox + 24, y - 13), (ox + 30, y - 9.5), (ox + 25, y - 8)])
        oval((235, 40, 40) if n == 2 else dark, ox + 29.5, y - 9.6, 1.4, 1.4)
        oval((20, 14, 12), ox + 24.5, y - 11.8, 0.8, 0.9)
        for dx, c in ((-2, (196, 160, 112)), (2, (240, 212, 160))):
            line(c, [(ox + 22 + dx, y - 13), (ox + 19 + dx, y - 19), (ox + 20 + dx, y - 22)], 1.0)
            line(c, [(ox + 19.6 + dx, y - 18), (ox + 23 + dx, y - 21)], 0.9)
            line(c, [(ox + 20.5 + dx, y - 15.5), (ox + 16.5 + dx, y - 17.5)], 0.9)
        line((200, 40, 40), [(ox + 17, y - 3), (ox + 21, y + 1)], 1.2)
        pygame.draw.circle(s, gold, (int((ox + 20) * K), int((y + 1) * K)), int(1.2 * K))
    line((190, 140, 80), [(39, 24), (62, 25), (88, 25), (114, 24), (128, 13)], 0.7)
    small = pygame.transform.smoothscale(s, (w, int(h * CW / CH * 1.15)))
    c = pygame.surfarray.array3d(small).swapaxes(0, 1)
    al = pygame.surfarray.array_alpha(small).T
    ys_, xs_ = np.nonzero(al > 80)
    pool = np.where(rng.random(len(ys_)) > 0.5, pick(DENSE, len(ys_)), pick(MID, len(ys_)))
    return ys_, xs_, c[ys_, xs_].astype(np.float32), pool


flakes = 520
fx = rng.random(flakes) * COLS
fy = rng.random(flakes) * ROWS
depth = rng.random(flakes)
phase = rng.random(flakes) * 6.28
stars = [(random.randrange(COLS), random.randrange(70), random.random() * 6.28) for _ in range(260)]
stars = [s for s in stars if not (moon[s[1], s[0]] or born[s[1], s[0]] > 2.0 * SPEED)]

screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("Christmas Eve - letter animation")
SLEIGHS = [make_sleigh(i) for i in range(6)]
font = pygame.font.SysFont("menlo,dejavusansmono,consolas,monospace", 7, bold=True)
cache = {}


def glyph(ci, key):
    s = cache.get((ci, key))
    if s is None:
        color = ((key >> 10) * 8 + 4, (key >> 5 & 31) * 8 + 4, (key & 31) * 8 + 4)
        s = cache[(ci, key)] = font.render(CHARS[ci], True, color)
    return s


def draw(t):
    col = rgb * 0.92
    ch = char.copy()
    show = born <= t
    behind = ~show & (bg_born <= t)
    col[behind] = bg_rgb[behind] * 0.92
    ch[behind] = bg_char[behind]
    show |= behind

    ay = 30 + 9 * np.sin(XX / 33 + t * 0.35) + 5 * np.sin(XX / 13 - t * 0.6)
    rays = 0.6 + 0.25 * np.sin(XX / 2.3 + 3 * np.sin(XX / 19 + t * 0.5)) + 0.15 * np.sin(XX / 1.1 - t)
    k = np.exp(-((YY - ay) / np.where(YY < ay, 13.0, 3.5)) ** 2) * rays * 0.6
    k *= (born < 2.1 * SPEED) & (md > 30)
    col += np.clip(k, 0, 1)[..., None] * np.array((20, 110, 90), np.float32)

    flick = 1.0 + 0.09 * math.sin(t * 9) + 0.06 * math.sin(t * 23)
    col[windows] *= flick

    def dot(x, y, c, color):
        if 0 <= x < COLS and 0 <= y < ROWS:
            col[y, x] = color
            ch[y, x] = IDX[c]
            show[y, x] = True

    if t > 0.7:
        for x, y, p in stars:
            b = 150 + 105 * math.sin(t * 2.2 + p)
            dot(x, y, "*" if b > 225 else "+" if b > 160 else ".", (b, b, min(255, b + 25)))

    for x, y, p, c in lights:
        if t > (10.0 + (110 - y) / 60) * SPEED:
            b = 0.7 + 0.45 * math.sin(t * 3.2 + p)
            v = tuple(min(255, n * b) for n in c)
            dot(x, y, "@", tuple(min(255, n + 80) for n in v))
            for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                dot(x + ox, y + oy, "*", v)

    if t > 5.0:
        pulse = 0.5 + 0.5 * math.sin(t * 3)
        cy = TOP - 3
        for i in range(10):
            a = i * math.pi / 5 + t * 0.25
            length = int(10 + 7 * pulse) if i % 2 else int(15 + 6 * pulse)
            for r in range(5, length):
                dot(round(TX + math.cos(a) * r), round(cy + math.sin(a) * r * CW / CH),
                    "+" if r < 10 else ".", (255, 225 - r * 3, 120))
        for dy in range(-6, 7):
            for dx in range(-11, 12):
                ang = math.atan2(dy * 1.75, dx) + math.pi / 2
                edge = 4.2 + 5.5 * max(0.0, math.cos(ang * 5)) ** 3
                r = math.hypot(dx, dy * 1.75)
                if r <= edge:
                    dot(TX + dx, cy + dy, "@" if r < 4 else "#", (255, 250 - r * 8, 190 - r * 12))

    if t > 3.2:
        for i in range(46):
            age = (t * 0.16 + i / 46) % 1
            sx = 86 + age * 34 + 5 * math.sin(age * 9 + t + i)
            sy = 51 - age * 32
            v = 190 * (1 - age) + 50
            for ox in range(int(1 + age * 4)):
                dot(int(sx) + ox, int(sy) + (ox * i) % 3 - 1, "@" if age < 0.3 else "o" if age < 0.6 else ".",
                    (v, v, v + 20))

    if t > 6.3:
        sx = int((t - 6.3) * 45) % (COLS + 230) - 140
        sy = int(22 + 5 * math.sin(t * 0.7))
        for i in range(160):
            u = random.random()
            dot(sx - int(u * 80) + 6, sy + 22 + int(random.gauss(0, 1 + u * 4)), random.choice("*+.'"),
                (255, 235 - u * 120, 150 - u * 60))
        ys_, xs_, c_, g_ = SLEIGHS[int(t * 10) % 6]
        px_, py_ = xs_ + sx, ys_ + sy
        ok = (px_ >= 0) & (px_ < COLS) & (py_ >= 0) & (py_ < ROWS)
        col[py_[ok], px_[ok]] = c_[ok]
        ch[py_[ok], px_[ok]] = g_[ok]
        show[py_[ok], px_[ok]] = True

    if t > 0.3:
        xs = ((fx + 3 * np.sin(t * 0.9 + phase)) % COLS).astype(int)
        ys = ((fy + t * (5 + 14 * depth)) % ROWS).astype(int)
        v = 80 + 160 * depth
        col[ys, xs] = np.stack((v, v, np.minimum(255, v + 20)), 1)
        ch[ys, xs] = np.where(depth > 0.85, IDX["*"], np.where(depth > 0.5, IDX["+"], IDX["."]))
        show[ys, xs] = True

    # arriving characters: scramble, glow, and drop into place
    age = t - born
    fresh = (age > -0.5) & (age < 0.45)
    ys, xs = np.nonzero(fresh & (born > 2.0 * SPEED))
    if len(ys):
        a = age[ys, xs]
        fall = (np.clip(-a, 0, 0.5) * 46).astype(int)
        ty = np.clip(ys - fall, 0, ROWS - 1)
        spark = np.clip(1 - np.abs(a) / 0.45, 0, 1)[:, None]
        col[ty, xs] = rgb[ys, xs] * (1 - spark) + np.array((200, 235, 255)) * spark
        ch[ty, xs] = np.random.randint(0, len(CHARS), len(ys))
        show[ty, xs] = True

    ys, xs = np.nonzero(show)
    q = (np.clip(col[ys, xs], 0, 255).astype(np.int32)) >> 3
    keys = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    back = np.zeros((ROWS, COLS, 3), np.uint8)
    back[ys, xs] = np.clip(col[ys, xs] * 0.26, 0, 255)
    screen.blit(pygame.transform.smoothscale(pygame.surfarray.make_surface(back.swapaxes(0, 1)), (W, H)), (0, 0))
    screen.blits([(glyph(c, k), (x * CW, y * CH)) for c, k, x, y in
                  zip(ch[ys, xs].tolist(), keys.tolist(), xs.tolist(), ys.tolist())], doreturn=False)
    small = pygame.transform.smoothscale(screen, (W // 6, H // 6))
    halo = pygame.transform.smoothscale(small, (W, H))
    halo.set_alpha(34)
    screen.blit(halo, (0, 0), special_flags=pygame.BLEND_ADD)


def main():
    clock = pygame.time.Clock()
    t = 0.0
    while True:
        t += min(0.25, clock.tick(FPS) / 1000)
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                t = 0.0
        draw(t)
        pygame.display.flip()


if __name__ == "__main__":
    main()
