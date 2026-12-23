"""
gods_hand.py -- ASCII "Creation of Adam".

The two hands from the fresco slide in out of the dark, hold with a spark
flickering in the gap, lunge the last few inches, touch, dissolve into
dust, and the screen types genesis().

    python3 gods_hand.py            # run it
    python3 gods_hand.py --record   # also dump PNG frames to frames_hand/

Needs hands.png (the cut-out fresco hands) next to this file.
"""

import math
import os
import sys
import random
import subprocess

print("renderer from art hands...")
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"


def _ensure(module, pip_name):
    try:
        __import__(module)
    except ImportError:
        print("installing %s..." % pip_name)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", pip_name])
        # a fresh --user install isn't on sys.path until we add it
        import site, importlib
        site.addsitedir(site.getusersitepackages())
        importlib.invalidate_caches()


_ensure("numpy", "numpy")
# pygame-ce ships prebuilt wheels for new Python versions (3.14); classic pygame does not
_ensure("pygame", "pygame-ce")

import numpy as np
import pygame

# ----------------------------------------------------------------------
# tuning
# ----------------------------------------------------------------------
W, H = 1280, 720
FONT_SIZE = 7
LINE_H = 8               # row pitch in pixels -- gives the faint scanline look
FPS_RECORD = 30
TYPED = "genesis()"
RAMP = " .:-*+=%#@"      # sorted by how much ink each glyph puts down
GLITCH = "01x><[]{}!#$%&/\\|"
SPARKS = "*+x#%@="
BG = (0, 0, 0)

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = os.path.join(HERE, "hands.png")

# timeline (seconds) -- measured off the reference video
SLIDE = 3.0              # hands take 3 s to slide into position
GLITCH_END = SLIDE + 0.4         # characters stop boiling
SPARK_IN = SLIDE           # spark starts flickering in the gap
# from arrival, 5 s to reach, touch and fully dissolve (done at SLIDE + 5)
LUNGE = SLIDE + 3.0      # hands start the final reach
TOUCH = LUNGE + 0.4      # fingertips meet the spark
DISSOLVE = TOUCH + 0.35  # hands begin to turn to dust
DUST_END = SLIDE + 5.0   # dust has faded out
TYPE_START = DUST_END + 0.5  # genesis() starts typing
TYPE_RATE = 0.055        # seconds per character
SCRAMBLE = TYPE_START + 0.75  # text glitches apart
GONE = SCRAMBLE + 0.45
DURATION = GONE + 0.6

# layout, as fractions of the window -- measured off the reference video
HOLD_SHIFT = 0.049       # each hand pushed this far out from the fresco pose while holding
TOUCH_SHIFT = 0.019      # ...and this far at the moment of contact
BAND_CY = 0.46           # vertical centre of the pair of hands

# one warm skin hue; brightness carries the shading (dark umber -> pale highlight)
SKIN_STOPS = [
    (0.00, (42, 26, 18)),
    (0.30, (108, 78, 62)),
    (0.60, (172, 142, 124)),
    (0.85, (232, 205, 188)),
    (1.00, (255, 238, 222)),
]
HOT = (255, 250, 240)
LEVELS = 32
BLOOM = 0.55             # strength of the soft glow around everything

RECORD = "--record" in sys.argv
OUT_DIR = os.path.join(HERE, "frames_hand")
if RECORD:
    os.makedirs(OUT_DIR, exist_ok=True)


def ease_out(t):
    t = min(max(t, 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def skin_color(t):
    t = max(0.0, min(1.0, t))
    for i in range(len(SKIN_STOPS) - 1):
        a, ca = SKIN_STOPS[i]
        b, cb = SKIN_STOPS[i + 1]
        if t <= b:
            f = (t - a) / max(b - a, 1e-6)
            return tuple(int(ca[k] + (cb[k] - ca[k]) * f) for k in range(3))
    return SKIN_STOPS[-1][1]


# ----------------------------------------------------------------------
# the fresco hands -> point cloud (in window pixels)
# ----------------------------------------------------------------------
def load_hands(step=2.0):
    surf = pygame.image.load(IMAGE).convert_alpha()
    iw, ih = surf.get_size()
    scale = W / iw                       # fresco width == window width
    sw = int(W / step)
    sh = max(1, int(ih * scale / step))
    small = pygame.transform.smoothscale(surf, (sw, sh))
    rgb = pygame.surfarray.array3d(small).transpose(1, 0, 2).astype(np.float32)
    alpha = pygame.surfarray.array_alpha(small).T.astype(np.float32) / 255.0
    mask = alpha > 0.35

    # split the hands at the emptiest column near the middle
    lo, hi = int(sw * 0.40), int(sw * 0.60)
    split = lo + int(np.argmin(mask[:, lo:hi].sum(axis=0)))

    lum = rgb @ np.array([0.30, 0.55, 0.15], dtype=np.float32)
    v = lum[mask]
    a, b = np.percentile(v, 1.5), np.percentile(v, 99.5)
    shade = np.clip((lum - a) / max(b - a, 1e-3), 0.0, 1.0)
    shade = 0.08 + 0.92 * shade ** 1.35

    ys, xs = np.nonzero(mask)
    bright = shade[ys, xs] * np.clip(alpha[ys, xs] * 1.5 - 0.2, 0.0, 1.0)
    X = xs * step - W * 0.5              # fresco pose, centred on the window
    Y = ys * step
    side = np.where(xs < split, -1.0, 1.0).astype(np.float32)

    left = side < 0
    li = np.argmax(np.where(left, X, -1e9))
    ri = np.argmin(np.where(~left, X, 1e9))
    tip_l = np.array([X[li], Y[li]], dtype=np.float32)
    tip_r = np.array([X[ri], Y[ri]], dtype=np.float32)

    # vertical placement: centre the pair of hands on BAND_CY
    y_off = H * BAND_CY - (Y.min() + Y.max()) * 0.5
    Y = Y + y_off
    tip_l[1] += y_off
    tip_r[1] += y_off
    X = X + W * 0.5
    tip_l[0] += W * 0.5
    tip_r[0] += W * 0.5

    pts = np.stack([X, Y], axis=1).astype(np.float32)
    return pts, bright.astype(np.float32), side, tip_l, tip_r


# ----------------------------------------------------------------------
# glyph atlas: atlas[char, level] -> (ch, cw, 3)
# ----------------------------------------------------------------------
def build_atlas(font, cw, ch, chars):
    atlas = np.zeros((len(chars), LEVELS + 1, ch, cw, 3), dtype=np.uint8)
    for li in range(LEVELS + 1):
        col = HOT if li == LEVELS else skin_color(li / (LEVELS - 1))
        for ci, c in enumerate(chars):
            s = pygame.Surface((cw, ch))
            s.fill(BG)
            if c != " ":
                s.blit(font.render(c, False, col), (0, 0))   # crisp, full-brightness glyphs
            atlas[ci, li] = pygame.surfarray.array3d(s).transpose(1, 0, 2)
    return atlas


def main():
    pygame.init()
    pygame.display.set_caption("gods_hand.py")
    screen = pygame.display.set_mode((W, H))
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("consolas,menlo,dejavusansmono,couriernew", FONT_SIZE + 1, bold=True)
    cw = max(font.size("M")[0], 3)
    ch = LINE_H
    cols, rows = W // cw, H // ch

    chars = RAMP + GLITCH + SPARKS
    g0 = len(RAMP)
    s0 = len(RAMP) + len(GLITCH)
    atlas = build_atlas(font, cw, ch, chars)

    pts, bright, side, tip_l, tip_r = load_hands()
    N = len(pts)
    rng = np.random.default_rng(11)

    # dust: each mote gets its own drift, and the hands crumble from the fingertips outward
    vel = np.stack([
        side * rng.uniform(60, 480, N) + rng.normal(0, 70, N),
        rng.normal(-70, 120, N),
    ], axis=1).astype(np.float32)
    dist = np.abs(pts[:, 0] - W * 0.5) / (W * 0.5)
    crumble = (DISSOLVE + dist * 0.4 + rng.uniform(0, 0.15, N)).astype(np.float32)
    jitter = rng.uniform(0, 1, N).astype(np.float32)

    frame = 0
    t = 0.0
    running = True
    while running and t < DURATION:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False

        # ------------------------------------------------ hand positions
        if t < LUNGE:
            shift = HOLD_SHIFT
        else:
            shift = HOLD_SHIFT + (TOUCH_SHIFT - HOLD_SHIFT) * ease_in_out((t - LUNGE) / (TOUCH - LUNGE))
        slide = (1.0 - ease_out(t / SLIDE)) * 0.62      # start mostly off-screen
        # hands stay perfectly still while they hold
        dx = side * W * (shift + slide)
        P = pts.copy()
        P[:, 0] += dx

        b = bright.copy()
        alive = np.ones(N, dtype=bool)

        # ------------------------------------------------ dust
        if t > DISSOLVE:
            age = np.clip(t - crumble, 0.0, None)
            moving = age > 0
            P[moving] += vel[moving] * (age[moving, None] ** 1.2)
            fade = np.clip(1.0 - age / 0.7, 0.0, 1.0)
            b = b * np.where(moving, fade * (0.6 + 0.4 * jitter), 1.0)
            alive = b > 0.03
            # loose motes thin out
            alive &= ~(moving & (jitter < age * 0.9))

        # ------------------------------------------------ splat into the character grid
        cx = (P[:, 0] / cw).astype(np.int32)
        cy = (P[:, 1] / ch).astype(np.int32)
        ok = alive & (cx >= 0) & (cx < cols) & (cy >= 0) & (cy < rows)
        idx = cy[ok] * cols + cx[ok]
        tot = np.bincount(idx, weights=b[ok], minlength=rows * cols)
        cnt = np.bincount(idx, minlength=rows * cols)
        cell = np.zeros(rows * cols, dtype=np.float32)
        hit = cnt > 0
        cell[hit] = tot[hit] / cnt[hit]
        cell = cell.reshape(rows, cols)

        lvl = (np.clip(cell, 0, 1) * (LEVELS - 1)).astype(np.int32)
        # every bit of skin gets a solid glyph; brightness picks how dense it is
        ci = (3 + np.clip(cell, 0, 1) * (len(RAMP) - 4) + 0.5).astype(np.int32)
        ci = np.clip(ci, 3, len(RAMP) - 1)
        ci[cell <= 0.02] = 0

        # arrival: characters boil and burn white while the image resolves
        if t < GLITCH_END:
            k = 1.0 - t / GLITCH_END
            gm = (np.random.random((rows, cols)) < 0.65 * k) & (cell > 0.02)
            ci[gm] = g0 + np.random.randint(0, len(GLITCH), int(gm.sum()))
            wm = (np.random.random((rows, cols)) < 0.45 * k) & (cell > 0.02)
            lvl[wm] = np.minimum(LEVELS - 1, lvl[wm] + int(LEVELS * 0.5))
        # dust sparkles as it lifts off
        if DISSOLVE < t < DUST_END:
            gm = (np.random.random((rows, cols)) < 0.25) & (cell > 0.02)
            ci[gm] = s0 + np.random.randint(0, len(SPARKS), int(gm.sum()))

        # ------------------------------------------------ the spark
        hot = np.zeros((rows, cols), dtype=bool)
        hotc = np.zeros((rows, cols), dtype=np.int32)
        tl = tip_l + np.array([-W * (shift + slide), 0.0])
        tr = tip_r + np.array([W * (shift + slide), 0.0])
        mx, my = (tl[0] + tr[0]) * 0.5, (tl[1] + tr[1]) * 0.5 + 1.0
        half_gap = max((tr[0] - tl[0]) * 0.5, 1.0)
        if SPARK_IN < t < DISSOLVE + 0.5:
            grow = min((t - SPARK_IN) / (LUNGE - SPARK_IN), 1.0)
            if t < LUNGE:
                rx = 8.0 + 10.0 * grow
                n = int(30 + 50 * grow)
            else:
                # reaches out until it touches both fingertips evenly
                k = ease_in_out((t - LUNGE) / (TOUCH - LUNGE))
                rx = 18.0 + (half_gap + 6.0 - 18.0) * k
                n = int(80 + 120 * k)
            if t > TOUCH:
                # contact: a burst of light streams along both fingers
                k = min((t - TOUCH) / 0.45, 1.0)
                rx = half_gap + 6.0 + 120.0 * k
                n = int(200 + 300 * k)
                if t > DISSOLVE:
                    n = int(n * max(0.0, 1.0 - (t - DISSOLVE) / 0.5))
            ry = 4.0 + rx * 0.22
            a = np.random.uniform(0, math.tau, n)
            r = np.random.uniform(0, 1, n) ** 0.7
            sx = mx + np.cos(a) * r * rx
            sy = my + np.sin(a) * r * ry
            scx = (sx / cw).astype(np.int32)
            scy = (sy / ch).astype(np.int32)
            m = (scx >= 0) & (scx < cols) & (scy >= 0) & (scy < rows)
            hot[scy[m], scx[m]] = True
            hotc[scy[m], scx[m]] = s0 + np.random.randint(0, len(SPARKS), int(m.sum()))

        ci[hot] = hotc[hot]
        lvl[hot] = LEVELS

        # ------------------------------------------------ compose
        img = atlas[ci, lvl].transpose(0, 2, 1, 3, 4).reshape(rows * ch, cols * cw, 3)
        frame_rgb = np.zeros((H, W, 3), dtype=np.uint8)
        frame_rgb[: rows * ch, : cols * cw] = img

        screen.fill(BG)
        pygame.surfarray.blit_array(screen, frame_rgb.transpose(1, 0, 2))

        # genesis() goes on with the real font so the letters read cleanly
        if TYPE_START < t < GONE:
            n_typed = min(len(TYPED), int((t - TYPE_START) / TYPE_RATE) + 1)
            text = TYPED[:n_typed]
            if t < SCRAMBLE and (int(t * 3.0) % 2 == 0 or n_typed < len(TYPED)):
                text += "_"
            if t > SCRAMBLE:
                k = (t - SCRAMBLE) / (GONE - SCRAMBLE)
                text = "".join(
                    " " if random.random() < k else (random.choice(GLITCH) if random.random() < 0.6 else c)
                    for c in text
                )
            surf = font.render(text, True, HOT)
            screen.blit(surf, (int(W * 0.49 - font.size(TYPED)[0] * 0.5), int(H * 0.5)))

        # soft glow: pooled copy of the frame, blown back up and added on top
        rgb = pygame.surfarray.array3d(screen).transpose(1, 0, 2).astype(np.float32)
        f = 8
        pooled = rgb[: H // f * f, : W // f * f].reshape(H // f, f, W // f, f, 3).mean(axis=(1, 3))
        pooled = np.clip(pooled * BLOOM * 1.6, 0, 255).astype(np.uint8)
        glow = pygame.surfarray.make_surface(pooled.transpose(1, 0, 2))
        glow = pygame.transform.smoothscale(glow, (W // 2, H // 2))
        glow = pygame.transform.smoothscale(glow, (W, H))
        screen.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)

        pygame.display.flip()

        if RECORD:
            pygame.image.save(screen, os.path.join(OUT_DIR, "f%05d.png" % frame))
            t += 1.0 / FPS_RECORD
        else:
            t += clock.tick(60) / 1000.0
        frame += 1

    pygame.quit()


if __name__ == "__main__":
    main()
