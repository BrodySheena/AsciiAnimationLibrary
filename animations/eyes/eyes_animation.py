"""Sharingan + Rinnegan eyes as an ASCII animation (Pygame + NumPy).

Eye shapes, lids, colours, shading and glow are read straight from reference.gif
so the picture matches it exactly; the irises, blinks and glow are animated on top.
Keep reference.gif in the same folder as this file.   Esc quits.
"""
import math
import os
import random

import numpy as np
import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1280, 720
CELL = 5
COLS, ROWS = W // CELL, H // CELL
FPS = 30
RAMP = list(" .:-=+*#%@")
BG = (4, 2, 4)

# ---- layout, measured from reference.gif (pixel coordinates inside that image) ----
MID_X, MID_Y = 124.5, 247.5        # centre of the pair of eyes -> centre of the window
S = 0.733                          # reference pixels covered by one character cell
L_C, L_R = (78.0, 246.0), 13.5     # sharingan: iris centre, iris radius
R_C, R_R = (171.7, 247.4), 14.0    # rinnegan:  iris centre, iris radius
SPLIT_X = 124.0                    # dividing line between the two eyes
L_BOX = (44, 108, 230, 266)        # x0, x1, y0, y1 search boxes around each eye
R_BOX = (138, 206, 230, 266)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("Eyes - ASCII")
font = pygame.font.SysFont("menlo,consolas,couriernew,monospace", CELL + 4, bold=True)
clock = pygame.time.Clock()
_glyphs = {}


def glyph(ch, color):
    g = _glyphs.get((ch, color))
    if g is None:
        g = _glyphs[(ch, color)] = font.render(ch, True, color)
    return g


# ---------------------------------------------------------------- reference image
def load_reference():
    surf = pygame.image.load(os.path.join(HERE, "reference.gif"))
    return pygame.surfarray.array3d(surf).transpose(1, 0, 2).astype(np.float32)


REF = load_reference()
RH, RW, _ = REF.shape


def sharpen(img, amount):
    """Unsharp mask so the thin rings and blade edges survive the jump to characters."""
    p = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    blur = sum(p[dy:dy + RH, dx:dx + RW] for dy in range(3) for dx in range(3)) / 9
    return np.clip(img + amount * (img - blur), 0, 255)


REF = sharpen(REF, 0.6)


def convex_hull(pts):
    pts = sorted(set(pts))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def eye_mask(box):
    """Filled almond outline of one eye (hull of its bright pixels), shape (H, W, 1)."""
    x0, x1, y0, y1 = box
    ys, xs = np.nonzero(REF[y0:y1, x0:x1].max(-1) > 70)
    pts = [(int(x) + x0, int(y) + y0) for x, y in zip(xs, ys)]
    surf = pygame.Surface((RW, RH))
    pygame.draw.polygon(surf, (255, 255, 255), convex_hull(pts))
    return (pygame.surfarray.array3d(surf)[..., 0].T.astype(np.float32) / 255)[..., None]


ML, MR = eye_mask(L_BOX), eye_mask(R_BOX)
EMASK = np.maximum(ML, MR)
REF_L, REF_R = REF * ML, REF * MR          # iris textures: nothing outside the eyelids

# screen cell -> reference-image coordinates
RX0, RY0 = np.meshgrid((np.arange(COLS) + 0.5 - COLS / 2) * S + MID_X,
                       (np.arange(ROWS) + 0.5 - ROWS / 2) * S + MID_Y)


def bilin(img, x, y):
    x = np.clip(x, 0, RW - 1.001)
    y = np.clip(y, 0, RH - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    a, b = img[y0, x0], img[y0, x0 + 1]
    c, d = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def sm(x, a, b):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


# ---------------------------------------------------------------- one frame
def render(t, open_amt):
    sx = RX0
    sy = MID_Y + (RY0 - MID_Y) / max(open_amt, 0.03)      # blink = squash lids shut
    out = bilin(REF, sx, sy)
    em = bilin(EMASK, sx, sy)[..., 0]

    # sharingan: the iris from the picture spins slowly
    dx, dy = sx - L_C[0], sy - L_C[1]
    r = np.hypot(dx, dy)
    th = t * 0.5
    c, s = math.cos(th), math.sin(th)
    qx, qy = L_C[0] + c * dx + s * dy, L_C[1] - s * dx + c * dy
    tex = bilin(REF_L, qx, qy) + out * (1 - bilin(ML, qx, qy))
    w = (sm(r, L_R, L_R - 2.0) * em)[..., None]
    out = out * (1 - w) + tex * w

    # rinnegan: the rings breathe and ripple outward
    dx, dy = sx - R_C[0], sy - R_C[1]
    r = np.hypot(dx, dy)
    k = 1 + 0.05 * math.sin(t * 1.3)
    qx, qy = R_C[0] + dx * k, R_C[1] + dy * k
    tex = bilin(REF_R, qx, qy) + out * (1 - bilin(MR, qx, qy))
    w = (sm(r, R_R, R_R - 2.0) * em)[..., None]
    out = out * (1 - w) + tex * w
    out = out * (1 + 0.08 * np.sin(r * 0.8 - t * 2.5)[..., None] * w)

    # glow around the eyes pulses (strong on the purple eye, faint on the white one)
    pulse = np.where(sx > SPLIT_X, 1 + 0.30 * math.sin(t * 2.2), 1 + 0.10 * math.sin(t * 2.2 + 1.0))
    out = out * (em + (1 - em) * pulse)[..., None]
    return np.clip(out, 0, 255)


def draw(col, fade):
    col = np.clip(255 * (col / 255) ** 0.9 * fade * 1.25, 0, 255)
    lum = (col.max(-1) / 255) ** 0.8
    idx = np.clip((lum * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)
    idx[col.max(-1) < 14] = 0
    cq = (col.astype(int) // 12) * 12
    screen.fill(BG)
    ys, xs = np.nonzero(idx > 0)
    for y, x in zip(ys.tolist(), xs.tolist()):
        k = cq[y, x]
        screen.blit(glyph(RAMP[idx[y, x]], (int(k[0]), int(k[1]), int(k[2]))), (x * CELL, y * CELL))


def main():
    t, blink_t, next_blink = 0.0, -10.0, 2.5
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
        t += clock.tick(FPS) / 1000
        if t > next_blink:
            blink_t, next_blink = t, t + random.uniform(3, 6)
        bp = (t - blink_t) / 0.28
        open_amt = 1 - 0.97 * math.sin(bp * math.pi) if 0 <= bp <= 1 else 1.0
        draw(render(t, open_amt), min(1.0, t / 2.5))
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    main()
