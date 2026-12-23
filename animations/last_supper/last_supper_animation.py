"""The Last Supper - letter animation (pygame + numpy, text characters only).

Every cell is a tiny character whose colour and density come from the painting.
Edges are traced with directional strokes, the way hand-made ASCII art is drawn.
The scene resolves outward from the central figure once, then holds still.
Esc or Q quits.
"""

import os

import numpy as np
import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "last_supper.png")

COLS, ROWS = 440, 165
CELL_W, CELL_H = 3, 6
FONT_PX = 6
WIDTH, HEIGHT = COLS * CELL_W, ROWS * CELL_H
FPS = 30
ASPECT = CELL_H / CELL_W

# tone ramp, dark -> bright (black background: more ink reads brighter)
RAMP = " `'.,:;~-=+*<>ivcnuwoeaSZXUPOG$%&8AKHD#RBQNWM@"
NR = len(RAMP)
# directional strokes for edges: horizontal, rising, vertical, falling
STROKES = "-/|\\"
ALL = RAMP + STROKES

BG = (6, 5, 8)
FLASH = np.array([1.00, 0.95, 0.86], dtype=np.float32)
JX, JY = 0.500, 0.265          # reveal starts at the central figure's head


def box_blur(a, r):
    out = a.copy()
    for axis in (0, 1):
        acc = np.zeros_like(out)
        for d in range(-r, r + 1):
            acc += np.roll(out, d, axis=axis)
        out = acc / (2 * r + 1)
    return out


def build_scene():
    """Final character index and colour for every cell (computed once)."""
    img = pygame.image.load(IMG).convert()
    small = pygame.transform.smoothscale(img, (COLS, ROWS))
    rgb = pygame.surfarray.array3d(small).swapaxes(0, 1).astype(np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    # local contrast + fine sharpening so faces, hands and folds stay readable
    wide = box_blur(lum, 9)
    tone = np.clip(wide + (lum - wide) * 1.30, 0.0, 1.0)
    tone = np.clip(tone + 0.4 * (tone - box_blur(tone, 1)), 0.0, 1.0)
    lo, hi = np.percentile(tone, 1.0), np.percentile(tone, 99.9)
    tone = np.clip((tone - lo) / max(1e-3, hi - lo), 0.0, 1.0) ** 0.86

    idx = (tone * (NR - 1)).astype(np.int16)

    # edge strokes from the image gradient (Sobel), aspect-corrected
    gx = (np.roll(lum, -1, 1) - np.roll(lum, 1, 1)) * 2 \
        + (np.roll(np.roll(lum, -1, 1), 1, 0) - np.roll(np.roll(lum, 1, 1), 1, 0)) \
        + (np.roll(np.roll(lum, -1, 1), -1, 0) - np.roll(np.roll(lum, 1, 1), -1, 0))
    gy = (np.roll(lum, -1, 0) - np.roll(lum, 1, 0)) * 2 \
        + (np.roll(np.roll(lum, -1, 0), 1, 1) - np.roll(np.roll(lum, 1, 0), 1, 1)) \
        + (np.roll(np.roll(lum, -1, 0), -1, 1) - np.roll(np.roll(lum, 1, 0), -1, 1))
    gy = gy / ASPECT
    mag = np.hypot(gx, gy)
    thresh = np.percentile(mag, 95.5)
    edge = (mag > thresh) & (tone > 0.10)
    # stroke runs perpendicular to the gradient
    ang = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0
    sid = np.select([(ang < 22.5) | (ang >= 157.5), ang < 67.5, ang < 112.5],
                    [0, 3, 2], default=1)
    idx = np.where(edge, NR + sid, idx).astype(np.int16)

    gray = lum[..., None]
    col = np.clip(gray + (rgb - gray) * 1.22, 0.0, 1.0)
    col = np.clip(col * 1.34 + 0.02, 0.0, 1.0)                  # glyphs are thin: lift
    return idx, col


def build_glyphs():
    """Render each character large, crop to the ink band, shrink to fill a whole cell.

    Plain small text leaves empty rows above and below each letter, which shows up
    as horizontal scan lines across the picture; filling the cell removes them.
    """
    big = pygame.font.SysFont("menlo,dejavusansmono,consolas,monospace", 30, bold=True)
    surfs = [big.render(c, True, (255, 255, 255)) for c in ALL]
    top, bottom = 10 ** 6, -1
    for c, sf in zip(ALL, surfs):
        if c.strip():
            r = sf.get_bounding_rect()
            top, bottom = min(top, r.top), max(bottom, r.bottom)
    w = max(sf.get_width() for sf in surfs)
    out = []
    for sf in surfs:
        band = pygame.Surface((w, bottom - top), pygame.SRCALPHA)
        band.blit(sf, (0, -top))
        out.append(pygame.transform.smoothscale(band, (CELL_W, CELL_H)))
    return out


def compose(screen, glyph_layer, glyphs, idx, col, posx, posy):
    ys, xs = np.nonzero(idx > 0)
    seq = [(glyphs[g], (posx[x], posy[y]))
           for g, x, y in zip(idx[ys, xs].tolist(), xs.tolist(), ys.tolist())]
    glyph_layer.fill((0, 0, 0))
    glyph_layer.blits(seq, doreturn=False)
    c = np.clip(col * 255.0, 0, 255).astype(np.uint8)
    color_surf = pygame.transform.scale(pygame.surfarray.make_surface(c.swapaxes(0, 1)),
                                        (WIDTH, HEIGHT))
    glyph_layer.blit(color_surf, (0, 0), special_flags=pygame.BLEND_MULT)
    screen.fill(BG)
    screen.blit(glyph_layer, (0, 0), special_flags=pygame.BLEND_ADD)
    small = pygame.transform.smoothscale(screen, (WIDTH // 8, HEIGHT // 8))
    small = pygame.transform.smoothscale(small, (WIDTH // 16, HEIGHT // 16))
    glow = pygame.transform.smoothscale(small, (WIDTH, HEIGHT))
    glow.set_alpha(70)
    screen.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("The Last Supper - letter animation")
    clock = pygame.time.Clock()
    glyphs = build_glyphs()

    final_idx, final_col = build_scene()

    YY, XX = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    rng = np.random.default_rng(3)
    dist = np.hypot(XX - JX * COLS, (YY - JY * ROWS) * ASPECT) / (COLS * 0.62)
    reveal_t = 0.4 + dist * 6.0 + rng.random((ROWS, COLS), dtype=np.float32) * 0.9
    scramble = rng.integers(NR - 12, NR, (ROWS, COLS)).astype(np.int16)  # fixed, no flicker
    done_at = float(reveal_t.max()) + 0.4

    posx = [x * CELL_W for x in range(COLS)]
    posy = [y * CELL_H for y in range(ROWS)]
    glyph_layer = pygame.Surface((WIDTH, HEIGHT))
    still = None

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

        if still is None:
            age = t - reveal_t
            fresh = (age >= 0.0) & (age < 0.35)
            idx = np.where(fresh, scramble, final_idx)
            idx = np.where(age < 0.0, 0, idx).astype(np.int16)
            k = np.where(fresh, 1.0 - age / 0.35, 0.0)[..., None]
            col = final_col * (1.0 - k) + FLASH * k
            compose(screen, glyph_layer, glyphs, idx, col, posx, posy)
            if t >= done_at:
                compose(screen, glyph_layer, glyphs, final_idx, final_col, posx, posy)
                still = screen.copy()          # finished picture: hold it exactly
        else:
            screen.blit(still, (0, 0))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
