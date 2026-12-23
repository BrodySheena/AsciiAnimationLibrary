"""Miyamoto Musashi - black and white close-up letter animation.

An old swordsman on a plain black background, drawn like a brush painting out of text
characters, all in black, white and gray.

Run:   python3 musashi_closeup.py      (needs: pip install pygame numpy)
Keys:  SPACE pause, R restart, ESC / Q quit
"""
import math
import os

import numpy as np
import pygame

CW, CH = 4, 7
COLS, ROWS = 300, 112
WIDTH, HEIGHT = COLS * CW, ROWS * CH
FPS = 30
LOOP = 16.0
TAU = 2 * math.pi
RAMP = " .`:-;~+=*ixcoaeO0#%@"
CHARS = RAMP + "-\\|/"
BG = (4, 4, 5)
RNG = np.random.default_rng(1645)


def wave(t, cycles, phase=0.0):
    """A wobble that always lines up again at the end of the loop."""
    return math.sin(TAU * cycles * t / LOOP + phase)


def smooth(a, b, x):
    k = min(1.0, max(0.0, (x - a) / (b - a)))
    return k * k * (3 - 2 * k)


def track(keys, t):
    """Ease between (time, value) marks."""
    t %= LOOP
    for (a, u), (b, v) in zip(keys, keys[1:]):
        if t <= b:
            return u + (v - u) * smooth(a, b, t)
    return keys[-1][1]


# ---------------------------------------------------------------- the performance
NOD = [(0, 0), (3.4, .42), (6.6, -.16), (10.2, .55), (13.4, -.12), (16, 0)]
BLINKS = ((1.6, .20), (4.9, .20), (5.5, .18), (8.9, .55), (12.2, .20), (14.8, .22))   # when, how slow


HEAD = dict(on=False, neck=False, turn=0.0, nod=0.0, tilt=0.0, bob=0.0)


def gust(t):
    t %= LOOP
    return sum(p * math.exp(-((t - c) / w) ** 2) for c, w, p in ((4.0, 1.4, .35), (11.0, 1.6, .5)))


def set_head(t, on, neck=False):
    HEAD.update(on=on, neck=neck, turn=0.0, nod=track(NOD, t), tilt=0.0, bob=0.0)


ZOOM = 0.87


def move(p):
    """Head movement, then the camera: pulled back so the topknot fits."""
    x, y = follow(p)
    return 594 + (x - 600) * ZOOM, HEIGHT + 4 + (y - HEIGHT) * ZOOM


def follow(p):
    """Carry a point with the head: nearer features slide further as it turns."""
    if not HEAD["on"]:
        return p
    x, y = p
    hold = 1 - smooth(500, 690, y) if HEAD["neck"] else 1.0
    near = max(0.0, 1 - ((x - 600) / 150) ** 2) * max(0.0, 1 - ((y - 360) / 290) ** 2)
    x += HEAD["turn"] * (6 + 25 * near)
    y += HEAD["nod"] * (12 + 22 * near)
    c, s = math.cos(HEAD["tilt"]), math.sin(HEAD["tilt"])
    dx, dy = x - 604, y - 600
    mx, my = 604 + dx * c - dy * s - HEAD["bob"], 600 + dx * s + dy * c
    return p[0] + (mx - p[0]) * hold, p[1] + (my - p[1]) * hold


def curve(pts, closed=False, n=7):
    """Smooth curve through the points."""
    p = [pts[-1]] + list(pts) + [pts[0], pts[1]] if closed else [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1], p[i], p[i + 1], p[i + 2]
        for j in range(n):
            k = j / n
            out.append(tuple(0.5 * (2 * b[q] + (c[q] - a[q]) * k
                                    + (2 * a[q] - 5 * b[q] + 4 * c[q] - d[q]) * k * k
                                    + (3 * b[q] - a[q] - 3 * c[q] + d[q]) * k ** 3) for q in (0, 1)))
    if not closed:
        out.append(tuple(pts[-1]))
    return out


def gray(v):
    return v if isinstance(v, tuple) else (v, v, v)


def shape(surf, pts, col, dx=0, dy=0):
    pygame.draw.polygon(surf, gray(col), [move((x + dx, y + dy)) for x, y in curve(pts, True)])


def brush(surf, pts, width, col, dx=0, dy=0, head=0.25):
    """One brush stroke: swells quickly, then thins to a point."""
    c = [move((x + dx, y + dy)) for x, y in curve(pts, n=3)]
    left, right = [], []
    for i, (x, y) in enumerate(c):
        a, b = c[max(i - 1, 0)], c[min(i + 1, len(c) - 1)]
        d = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
        k = i / (len(c) - 1)
        w = width / 2 * (min(1, 0.35 + k / head) if k < head else ((1 - k) / (1 - head)) ** 0.7) + 0.5
        nx, ny = -(b[1] - a[1]) / d * w, (b[0] - a[0]) / d * w
        left.append((x + nx, y + ny))
        right.append((x - nx, y - ny))
    pygame.draw.polygon(surf, gray(col), left + right[::-1])


def soften(surf, amount):
    small = pygame.transform.smoothscale(surf, (WIDTH // amount, HEIGHT // amount))
    return pygame.transform.smoothscale(small, (WIDTH, HEIGHT))


# ---------------------------------------------------------------- hair
def make_hair():
    locks = []
    for i in range(74):                           # swept back off the skull, blown left
        k = i / 73
        ang = math.radians(-62 - 150 * k)
        x = 596 + 152 * math.cos(ang)
        y = 268 + 168 * math.sin(ang)
        locks.append((x, y, 200 + RNG.uniform(-26, 20) - 24 * k, RNG.uniform(170, 390) * (0.65 + 0.5 * k),
                      RNG.uniform(13, 30), RNG.uniform(0, 6.28),
                      int(RNG.choice([10, 44, 70, 100, 140, 190], p=[.22, .2, .2, .16, .13, .09]))))
    for i in range(30):                           # long side hair behind the jaw
        locks.append((474 + RNG.uniform(-10, 26), 300 + i * 7.5, 168 + RNG.uniform(-18, 18),
                      RNG.uniform(150, 330), RNG.uniform(12, 26), RNG.uniform(0, 6.28),
                      int(RNG.choice([12, 48, 84, 130], p=[.3, .3, .25, .15]))))
    return locks


HAIR = make_hair()
TEMPLE = [(float(RNG.uniform(474, 490)) + max(0, i - 24) * 1.6, 246 + i * 7.0, 176 - i * 0.5 + float(RNG.uniform(-12, 12)),
           float(RNG.uniform(90, 190)), float(RNG.uniform(9, 17)), float(RNG.uniform(0, 6.28)),
           int(RNG.choice([20, 46, 74, 108, 150], p=[.24, .26, .24, .16, .1]))) for i in range(40)]
CROWN = [(float(k), float(RNG.uniform(-7, 9)), float(RNG.uniform(5, 9)),
          int(RNG.choice([26, 50, 76, 104, 136, 164], p=[.2, .22, .22, .18, .12, .06])))
         for k in RNG.permutation(np.linspace(0, 1, 150))]
KNOT = [(float(RNG.uniform(582, 618)), float(RNG.uniform(70, 84)), float(RNG.uniform(196, 262)), float(RNG.uniform(110, 230)),
         float(RNG.uniform(12, 24)), float(RNG.uniform(0, 6.28)), int(RNG.choice([26, 56, 92, 140, 190]))) for _ in range(26)]
FARSIDE = [(float(RNG.uniform(704, 742)), float(RNG.uniform(190, 330)), float(RNG.uniform(78, 98)), float(RNG.uniform(170, 290)),
            float(RNG.uniform(10, 18)), float(RNG.uniform(0, 6.28)), int(RNG.choice([24, 50, 84, 120, 168]))) for _ in range(34)]
FRINGE = [(548, 200, 122, 120, 7, 0.4), (522, 210, 116, 190, 9, 1.3),
          (520, 200, 122, 250, 9, 3.0), (694, 210, 74, 150, 7, 4.1)]


def lock(surf, t, x, y, ang, length, width, ph, col, flap=1.0, dy=0.0):
    g = gust(t)
    pts, a, n = [(x, y + dy)], math.radians(ang), 6
    length *= 1 + 0.16 * g
    for i in range(1, n + 1):
        k = i / n
        a += flap * k * ((0.24 + 0.10 * g) * wave(t, 9, ph - i * 0.8) + (0.10 + 0.22 * g) * wave(t, 23, ph * 2 - i))
        x, y = x + math.cos(a) * length / n, y + math.sin(a) * length / n
        pts.append((x, y + dy))
    brush(surf, pts, width, col, head=0.15)


# ---------------------------------------------------------------- portrait
BEARD = [(float(RNG.random()), float(RNG.uniform(0, 34)), float(RNG.uniform(90, 190)), float(RNG.uniform(5, 9)),
          int(RNG.choice([10, 28, 58, 96, 140, 190], p=[.24, .22, .2, .16, .12, .06]))) for _ in range(150)]
FACE = [(476, 250), (486, 196), (540, 160), (612, 152), (680, 170), (718, 212), (726, 268), (722, 330),
        (712, 392), (694, 450), (662, 506), (622, 530), (580, 522), (536, 482), (500, 420), (482, 350)]


def eye(surf, cx, cy, w, flip, lid, dy, look):
    """A narrow, hooded eye. lid: 0 open, 1 shut."""
    f = -1 if flip else 1
    h = 1 - lid

    def q(x, y):
        return cx + x * f * w, cy + y + dy
    if h > 0.12:
        shape(surf, [q(-1, 4), q(-0.45, 4 - 14 * h), q(0.3, 4 - 15 * h), q(1, 0), q(0.4, 4 + 8 * h),
                     q(-0.4, 4 + 9 * h)], 214)
        old = surf.get_clip()
        ex, ey = move((cx, cy + dy))
        surf.set_clip(pygame.Rect(ex - w * ZOOM, ey + (4 - 13 * h) * ZOOM, 2 * w * ZOOM, 23 * h * ZOOM))
        pygame.draw.circle(surf, (14, 14, 16), (int(ex + 3 + 15 * look), int(ey + 1)), 10)
        pygame.draw.circle(surf, (250, 250, 250), (int(ex + 8 + 15 * look), int(ey - 3)), 4)
        surf.set_clip(old)
    top = 4 - 17 * h + 5 * lid
    brush(surf, [q(-1.12, 7), q(-0.45, top), q(0.3, top - 1), q(1.05, -1), q(1.4, 5)], 11, 6, head=0.4)
    brush(surf, [q(-0.8, 9 + 2 * h), q(0, 9 + 6 * h), q(0.9, 5 + 3 * h)], 4, 60)
    brush(surf, [q(-0.9, -12), q(0, -21 + 5 * lid), q(1.1, -12)], 4, 70)
    brush(surf, [q(-0.7, 22), q(0.1, 29), q(1.0, 21)], 5, 105)
    for a, b in ((-4, -13), (3, 2), (9, 17)) if flip else ():     # crow's feet
        brush(surf, [q(1.35, a), q(1.75, (a + b) / 2), q(2.0, b)], 4, 92)


def portrait(surf, t):
    b = 5.0 * wave(t, 4)                          # breathing
    set_head(t, True)
    shape(surf, [(520, 150), (446, 176), (404, 260), (404, 380), (430, 480), (500, 560), (560, 540), (560, 300)], 40, 0, b)
    for i, (x, y, a, ln, w, ph, col) in enumerate(HAIR):
        lock(surf, t, x, y, a, ln, w, ph, col, dy=b)
    # hair falling behind the far side of the face
    shape(surf, [(690, 150), (738, 190), (752, 280), (758, 380), (748, 470), (716, 540), (684, 520), (690, 300)], 34, 0, b)
    for x, y, a, ln, w, ph, col in FARSIDE:
        lock(surf, t, x, y, a, ln, w, ph, col, 0.32, b)
    shape(surf, [(462, 290), (448, 200), (500, 124), (596, 94), (690, 116), (738, 184), (736, 262), (600, 200)], 30, 0, b)

    # shoulders and robe
    set_head(t, False)
    s = b * 1.2
    g = gust(t)
    set_head(t, True, True)
    shape(surf, [(508, 440), (694, 440), (692, 540), (712, 640), (700, 720), (600, 800), (490, 720), (494, 620),
                 (514, 530)], 74, 0, s)
    shape(surf, [(600, 480), (684, 480), (678, 560), (690, 660), (610, 760), (606, 600)], 104, 0, s)
    shape(surf, [(508, 440), (694, 440), (684, 520), (616, 580), (530, 520)], 26, 0, s)
    for x0, x1 in ((548, 592), (668, 624)):       # neck tendons
        brush(surf, [(x0, 520), ((x0 + x1) / 2, 610), (x1, 700)], 11, 30, 0, s)
        brush(surf, [(x0 + 9, 540), ((x0 + x1) / 2 + 9, 616), (x1 + 6, 690)], 6, 140, 0, s)
    set_head(t, False)
    shape(surf, [(190, 800), (232, 700), (350, 640), (494, 582), (560, 690), (626, 830), (400, 860)], 22, 0, s)
    shape(surf, [(1030, 800), (980, 690), (850, 630), (708, 578), (668, 680), (590, 830), (820, 860)], 34, 0, s)
    brush(surf, [(494, 584), (350, 640), (232, 700), (186, 800)], 9, 130, 0, s, 0.5)
    brush(surf, [(708, 580), (850, 630), (980, 690), (1034, 800)], 9, 170, 0, s, 0.5)
    for i in range(7):
        k = i / 6
        brush(surf, [(300 + 170 * k, 668 - 52 * k), (330 + 170 * k + (6 + 12 * g) * wave(t, 12, i), 730 - 20 * k), (330 + 200 * k + (9 + 18 * g) * wave(t, 12, i - 1), 800)],
              6 + i % 3 * 4, 74 if i % 2 else 4, 0, s)
        brush(surf, [(920 - 180 * k, 668 - 52 * k), (890 - 180 * k + (6 + 12 * g) * wave(t, 12, i + 2), 730 - 20 * k), (880 - 220 * k + (9 + 18 * g) * wave(t, 12, i + 1), 800)],
              6 + i % 3 * 4, 104 if i % 2 else 8, 0, s)
    brush(surf, [(496, 566), (540, 660), (612, 800)], 30, 188, 0, s, 0.5)
    brush(surf, [(712, 562), (680, 660), (600, 800)], 30, 220, 0, s, 0.5)
    set_head(t, True)
    # beard falls in front of the neck, behind the chin
    shape(surf, [(516, 420), (704, 420), (690, 520), (650, 590), (616, 640), (580, 590), (532, 520)], 12, 0, b)

    # ear, face
    shape(surf, [(474, 300), (456, 290), (452, 330), (468, 380), (488, 390)], 120, 0, b)
    brush(surf, [(470, 306), (462, 334), (476, 370)], 5, 30, 0, b)
    shape(surf, FACE, 232, 0, b)

    # soft washes of shadow
    sh = pygame.Surface((WIDTH, HEIGHT))
    sh.fill((255, 255, 255))
    shape(sh, [(440, 150), (540, 150), (548, 250), (520, 330), (556, 420), (580, 560), (440, 560)], 92, 0, b)
    shape(sh, [(520, 272), (560, 262), (612, 280), (606, 318), (560, 322), (520, 312)], 104, 0, b)
    shape(sh, [(640, 280), (690, 262), (722, 274), (716, 314), (680, 322), (644, 314)], 128, 0, b)
    shape(sh, [(604, 280), (622, 300), (612, 390), (592, 400), (600, 330)], 128, 0, b)
    shape(sh, [(516, 380), (560, 410), (580, 470), (540, 470)], 92, 0, b)
    shape(sh, [(716, 376), (684, 410), (668, 470), (700, 460)], 124, 0, b)
    shape(sh, [(470, 150), (730, 150), (726, 196), (600, 180), (476, 206)], 104, 0, b)
    shape(sh, [(548, 440), (600, 470), (690, 440), (670, 520), (620, 540), (560, 520)], 150, 0, b)
    shape(sh, [(470, 170), (736, 170), (734, 236), (612, 212), (476, 244)], 96, 0, b)
    shape(sh, [(700, 230), (740, 230), (736, 420), (690, 480), (706, 380)], 120, 0, b)
    sh = soften(sh, 20)
    surf.blit(sh, (0, 0), special_flags=pygame.BLEND_MULT)

    # brows, eyes
    u, glare, look = t % LOOP, 0.0, 0.0
    lid = max(1 - smooth(w * .25, w, abs(u - c)) for c, w in BLINKS)
    lid = 0.12 + 0.88 * lid
    eye(surf, 562, 304, 37, True, lid, b, look)
    eye(surf, 680, 304, 34, False, lid, b, look)
    d = b + 3 * lid + 7 * glare
    for i in range(6):
        brush(surf, [(604 - i * 3, 282 - i * 3), (560, 262 - i * 2.5), (510 - i * 3, 266 - i * 5)], 13, 10 if i % 3 else 96, 0, d, 0.3)
        brush(surf, [(642 + i * 3, 282 - i * 3), (684, 262 - i * 2.5), (708 + i, 268 - i * 4)], 13, 10 if i % 3 else 110, 0, d, 0.3)
    for x, k in ((616, -1), (632, 1)):            # frown
        brush(surf, [(x, 284), (x + k * 2, 262), (x - k * 3, 240)], 5, 56, 0, b)
    for i in range(3):                            # forehead
        brush(surf, [(548 + i * 8, 236 - i * 13), (622, 228 - i * 14), (694 - i * 8, 237 - i * 13)], 4, 112, 0, b, 0.5)

    # nose
    brush(surf, [(610, 296), (603, 340), (594, 378), (590, 396)], 7, 50, 0, b, 0.6)
    brush(surf, [(588, 392), (582, 404), (594, 412), (606, 408)], 8, 24, 0, b, 0.4)
    brush(surf, [(606, 410), (624, 418), (642, 409)], 8, 14, 0, b, 0.5)
    brush(surf, [(660, 392), (665, 404), (654, 411), (642, 408)], 7, 40, 0, b, 0.4)
    brush(surf, [(630, 300), (634, 350), (630, 388)], 9, 250, 0, b, 0.6)
    # cheek lines
    brush(surf, [(574, 400), (552, 426), (544, 462)], 7, 38, 0, b)
    brush(surf, [(674, 400), (692, 426), (694, 456)], 6, 60, 0, b)
    brush(surf, [(534, 356), (548, 384), (546, 412)], 5, 90, 0, b)
    brush(surf, [(710, 350), (700, 380), (702, 404)], 5, 110, 0, b)

    # moustache, mouth, beard
    for i in range(9):
        c = (8, 30, 170)[i % 3]
        brush(surf, [(618 - i, 424 + i), (588 - i * 2, 432 + i * 2), (560 - i * 2, 456 + i * 4), (548 - i, 486 + i * 5)], 9, c, 0, b)
        brush(surf, [(630 + i, 424 + i), (658 + i * 2, 432 + i * 2), (684 + i, 456 + i * 4), (692, 484 + i * 5)], 9, c, 0, b)
    brush(surf, [(584, 452), (606, 449), (626, 454), (646, 449), (668, 453)], 8, 4, 0, b, 0.5)
    brush(surf, [(604, 468), (626, 473), (648, 467)], 7, 150, 0, b, 0.5)
    for k, late, ln, w, col in BEARD:
        x = 520 + 180 * k
        top = 424 + 58 * math.sin(math.pi * k) + late
        ln *= 0.5 + 0.75 * math.sin(math.pi * k)
        sway = (11 + 12 * g) * wave(t, 9, k * 3 + late * 0.05) - 10 - 30 * g
        brush(surf, [(x, top), (x + (612 - x) * 0.18 + sway * 0.2, top + ln * 0.45),
                     (x + (612 - x) * 0.5 + sway, top + ln)], w, col, 0, b)

    # the hair grows from the skull: cap, roots and temple lie over the face edge
    shape(surf, [(462, 268), (450, 200), (500, 128), (596, 98), (688, 118), (736, 184), (738, 226), (690, 204),
                 (612, 196), (540, 204), (500, 232), (486, 300), (478, 360), (468, 330)], 46, 0, b)
    for i, (x, y, a, ln, w, ph, col) in enumerate(HAIR[34:74]):
        k0 = .62 + .18 * i / 40
        q = [(604 + (x - 604) * k, 262 + (y - 262) * k) for k in (k0, (k0 + 1) / 2, .97)]
        q.append((q[-1][0] + 60 * math.cos(math.radians(a)), q[-1][1] + 60 * math.sin(math.radians(a))))
        brush(surf, q, 8 + w * 0.3, int(col * 0.75) + 14, 0, b, 0.4)
    for k, up, w, col in CROWN:                   # combed back over the skull to the knot
        x = 476 + 260 * k
        y = 250 - 58 * math.sin(math.pi * k) ** 0.55 - up
        brush(surf, [(x, y), (604 + (x - 604) * 1.0, y - 42), (602 + (x - 604) * 0.74, 122 + 26 * abs(2 * k - 1)),
                     (598 + (x - 604) * 0.22, 92)], w, col, 0, b, 0.3)
    # the topknot: a tail of hair bound with cord, blowing loose
    for x, y, a, ln, w, ph, col in KNOT:
        lock(surf, t, x, y, a, ln, w, ph, col, 0.55, b)
    shape(surf, [(572, 98), (570, 74), (600, 66), (630, 74), (628, 98), (600, 106)], 30, 0, b)
    for i in range(3):
        brush(surf, [(568, 94 - i * 10), (600, 101 - i * 10), (632, 93 - i * 10)], 7, (214, 150, 190)[i], 0, b, 0.5)
    for x, y, a, ln, w, ph, col in TEMPLE:
        lock(surf, t, x, y, a, ln, w, ph, col, 0.6, b)
    for i in range(12):                           # far temple and sideburn
        brush(surf, [(706 + i * 2, 222 + i * 5), (722 + i * .8, 250 + i * 8), (727, 290 + i * 11)], 8,
              (22, 84, 46, 130)[i % 4], 0, b)

    # loose hair across the brow
    for i, (x, y, a, ln, w, ph) in enumerate(FRINGE):
        lock(surf, t, x, y, a, ln, w, ph, 6 if i % 3 else 40, 0.8, b)


# ---------------------------------------------------------------- compose
def render(t):
    layer = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    portrait(layer, t)
    small = pygame.transform.smoothscale(layer, (COLS, ROWS))
    rgb = pygame.surfarray.array3d(small).transpose(1, 0, 2).astype(float)
    alpha = pygame.surfarray.array_alpha(small).T[..., None] / 255.0
    img = rgb * alpha

    lum = img @ np.array([0.34, 0.5, 0.16]) / 255.0
    n = len(RAMP) - 1
    idx = np.clip((np.clip(img.max(axis=2) / 255, 0, 1) ** 0.85 * n).round(), 0, n).astype(int)
    gy, gx = np.gradient(lum)
    gy = gy * CW / CH
    strong = (np.hypot(gx, gy) > 0.11) & (lum > 0.07) & (lum < 0.62)
    way = np.round((np.degrees(np.arctan2(gy, gx)) + 90) / 45).astype(int) % 4
    idx = np.where(strong, len(RAMP) + way, idx)
    peak = img.max(axis=2, keepdims=True) + 1e-6
    img = img / peak * 255 * np.clip(peak / 255, 0, 1) ** 0.7
    return idx, np.clip(img, 0, 255).astype(np.uint8)


def main():
    frames = os.environ.get("MUSASHI_FRAMES")
    if frames:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Miyamoto Musashi - letter animation")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("menlo,dejavusansmono,consolas,monospace", 8, bold=True)
    glyphs = {}
    pos = [(c * CW, r * CH) for r in range(ROWS) for c in range(COLS)]

    def present(idx, col):
        q = (col >> 4).astype(np.int32)
        key = (idx.astype(np.int32) << 12) | (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
        for k in np.unique(key).tolist():
            if k not in glyphs:
                rgb = (((k >> 8) & 15) * 17, ((k >> 4) & 15) * 17, (k & 15) * 17)
                glyphs[k] = font.render(CHARS[k >> 12], True, rgb).convert_alpha()
        screen.fill(BG)
        screen.blits([(glyphs[k], p) for k, p in zip(key.ravel().tolist(), pos) if k >> 12], doreturn=False)
        tiny = pygame.transform.smoothscale(screen, (WIDTH // 12, HEIGHT // 12))
        halo = pygame.transform.smoothscale(tiny, (WIDTH, HEIGHT))
        halo.set_alpha(70)
        screen.blit(halo, (0, 0), special_flags=pygame.BLEND_ADD)
        pygame.display.flip()

    if frames:
        for f in frames.split(","):
            present(*render(float(f)))
            pygame.image.save(screen, "musashi_%s.png" % f)
        pygame.quit()
        return

    t, paused, running = 0.0, False, True
    while running:
        dt = min(clock.tick(FPS) / 1000.0, 0.1)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t = 0.0
        if not paused:
            t += dt
        present(*render(t % LOOP))
    pygame.quit()


if __name__ == "__main__":
    main()
