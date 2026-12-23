"""
christmas_animation.py

A small animated Christmas short made with Pygame, drawn entirely in
colored text characters.
Three snowballs fall from the sky one at a time, bounce, and stack into a
snowman, who then comes to life with coal eyes, a carrot nose, a smile,
buttons, stick arms, a scarf and a Santa hat.

Run:   python christmas_animation.py
Quit:  close the window or press Esc
"""

import math
import os
import random
import subprocess
import sys


def _ensure(module, pip_name):
    """Install a missing package the first time the script runs."""
    try:
        __import__(module)
        return
    except ImportError:
        pass
    print("Installing %s (one time only)..." % pip_name)
    cmd = [sys.executable, "-m", "pip", "install", pip_name]
    try:
        subprocess.check_call(cmd + ["--user"])
    except subprocess.CalledProcessError:
        subprocess.check_call(cmd)  # e.g. inside a virtual environment
    import importlib
    import site
    site.addsitedir(site.getusersitepackages())
    importlib.invalidate_caches()


_ensure("pygame", "pygame-ce")
_ensure("numpy", "numpy")

import numpy as np  # noqa: E402
import pygame  # noqa: E402
import pygame.gfxdraw  # noqa: E402


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
W, H = 1280, 720
FPS = 60
CENTER_X = W // 2
GROUND_Y = 622                      # where the snowman stands
MOON_POS = (1135, 112)

SKY_TOP = (5, 9, 28)
SKY_BOTTOM = (34, 48, 94)
LIGHT_COLORS = [
    (255, 70, 70),     # red
    (255, 196, 70),    # gold
    (90, 240, 120),    # green
    (90, 160, 255),    # blue
    (255, 236, 200),   # warm white
]


# ---------------------------------------------------------------------------
# Math helpers and easing
# ---------------------------------------------------------------------------
def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_color(c1, c2, t):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


def progress(t, start, duration):
    return clamp((t - start) / duration)


def ease_in_quad(t):
    return t * t


def ease_out_cubic(t):
    return 1 - (1 - t) ** 3


def ease_in_out_sine(t):
    return -(math.cos(math.pi * t) - 1) / 2


def ease_out_back(t, s=1.70158):
    t -= 1
    return t * t * ((s + 1) * t + s) + 1


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def aa_circle(surf, color, center, radius):
    x, y, r = int(round(center[0])), int(round(center[1])), int(round(radius))
    if r < 1:
        return
    pygame.gfxdraw.filled_circle(surf, x, y, r, color)
    pygame.gfxdraw.aacircle(surf, x, y, r, color)


def aa_polygon(surf, color, points):
    if len(points) < 3:
        return
    pts = [(int(round(x)), int(round(y))) for x, y in points]
    pygame.gfxdraw.filled_polygon(surf, pts, color)
    pygame.gfxdraw.aapolygon(surf, pts, color)


def make_glow(radius, color, strength=1.0, power=2.0):
    """Additive radial glow (black background, blit with BLEND_RGB_ADD)."""
    surf = pygame.Surface((radius * 2, radius * 2))
    surf.fill((0, 0, 0))
    step = max(1, radius // 90)
    for r in range(radius, 0, -step):
        f = ((1 - r / radius) ** power) * strength
        col = tuple(min(255, int(c * f)) for c in color)
        pygame.draw.circle(surf, col, (radius, radius), r)
    return surf


class GlowBank:
    """Caches additive glow sprites at a number of brightness levels."""
    LEVELS = 16

    def __init__(self):
        self.cache = {}

    def get(self, radius, color, intensity, power=2.0):
        level = int(clamp(intensity) * (self.LEVELS - 1) + 0.5)
        key = (radius, color, power, level)
        surf = self.cache.get(key)
        if surf is None:
            surf = make_glow(radius, color, level / (self.LEVELS - 1), power)
            self.cache[key] = surf
        return surf

    def warm(self, radius, color, power=2.0):
        for lvl in range(self.LEVELS):
            self.get(radius, color, lvl / (self.LEVELS - 1), power)

    def draw(self, target, pos, radius, color, intensity, power=2.0):
        if intensity <= 0.02:
            return
        surf = self.get(radius, color, intensity, power)
        target.blit(surf, (pos[0] - radius, pos[1] - radius),
                    special_flags=pygame.BLEND_RGB_ADD)


_dot_cache = {}


def soft_dot(radius, color=(255, 255, 255), alpha=255):
    """Small anti-aliased soft dot used for snow, particles and sparkles."""
    key = (radius, color, alpha)
    surf = _dot_cache.get(key)
    if surf is None:
        scale = 4
        size = (radius * 2 + 2) * scale
        big = pygame.Surface((size, size), pygame.SRCALPHA)
        c = size / 2
        rr = radius * scale
        for r in range(int(rr), 0, -1):
            f = r / rr
            a = int(alpha * (1.0 if f < 0.55 else (1 - (f - 0.55) / 0.45) ** 1.5))
            pygame.draw.circle(big, (*color, a), (c, c), r)
        surf = pygame.transform.smoothscale(big, (size // scale, size // scale))
        _dot_cache[key] = surf
    return surf


def blit_dot(target, radius, pos, alpha, color=(255, 255, 255)):
    dot = soft_dot(radius, color)
    dot.set_alpha(int(clamp(alpha / 255.0) * 255))
    target.blit(dot, (pos[0] - dot.get_width() / 2, pos[1] - dot.get_height() / 2))


def gradient_fill_polygon(target, points, top_col, bottom_col, y0, y1):
    """Fill a polygon with a vertical gradient."""
    grad = pygame.Surface((W, H), pygame.SRCALPHA)
    for y in range(H):
        t = clamp((y - y0) / max(1, (y1 - y0)))
        pygame.draw.line(grad, (*lerp_color(top_col, bottom_col, t), 255), (0, y), (W, y))
    mask = pygame.Surface((W, H), pygame.SRCALPHA)
    pygame.draw.polygon(mask, (255, 255, 255, 255), points)
    grad.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    target.blit(grad, (0, 0))


def load_font(candidates, size, bold=False):
    """Use the first installed font from the list, else Pygame's default."""
    for name in candidates:
        try:
            path = pygame.font.match_font(name, bold=bold)
        except Exception:
            path = None
        if path:
            try:
                return pygame.font.Font(path, size)
            except Exception:
                continue
    return pygame.font.Font(None, int(size * 1.3))


# ---------------------------------------------------------------------------
# Background scenery (drawn once, then reused every frame)
# ---------------------------------------------------------------------------
def draw_pine(surf, x, base_y, height, width, light, dark, snow, trunk_col,
              tiers=5, bulbs=None, rng=None, snow_amount=1.0):
    """Layered snow-covered pine. Optionally records light-bulb positions."""
    trunk_h = height * 0.09
    trunk_w = max(3, width * 0.12)
    pygame.draw.rect(surf, trunk_col,
                     (int(x - trunk_w / 2), int(base_y - trunk_h), int(trunk_w), int(trunk_h + 3)))
    tier_h = (height - trunk_h) / tiers * 1.75
    step = (height - trunk_h - tier_h) / max(1, tiers - 1)
    for i in range(tiers):
        bottom = base_y - trunk_h - i * step
        top = bottom - tier_h
        w = width * (1 - i / (tiers + 0.6))
        n = 8
        jag = max(1.5, 4 * w / width)
        bottom_edge = [(x + w / 2 - w * k / n, bottom + (jag if k % 2 else -jag * 0.4))
                       for k in range(n + 1)]
        body = [(x, top)] + bottom_edge
        pygame.draw.polygon(surf, light, body)
        # shaded side away from the moon
        shade = [(x, top), (x - w * 0.08, bottom + jag)] + [p for p in bottom_edge if p[0] <= x - w * 0.08]
        if len(shade) >= 3:
            pygame.draw.polygon(surf, dark, shade)
        # snow cap
        cap = 0.30 * snow_amount
        cap_pts = [(x, top - 1)]
        cx_r = x + w / 2 * cap
        cy = top + tier_h * cap
        cap_pts.append((cx_r, cy))
        m = 6
        for k in range(m + 1):
            px = cx_r - (2 * w / 2 * cap) * k / m
            py = cy + (3 if k % 2 else -1) * snow_amount
            cap_pts.append((px, py))
        pygame.draw.polygon(surf, snow, cap_pts)
        # snow resting on the lower edge of the tier
        for k in range(n + 1):
            px = x - w / 2 + w * k / n
            sw = w / n * 0.9
            pygame.draw.ellipse(surf, snow, (px - sw / 2, bottom - 4 * snow_amount, sw, 5 * snow_amount + 1))
        # garland with bulbs
        if bulbs is not None:
            f = 0.66
            gy = top + tier_h * f
            half = w / 2 * f
            sag = 6 + w * 0.03
            count = max(3, int(half * 2 / 24))
            prev = None
            for k in range(21):
                u = k / 20
                px = x - half + 2 * half * u
                py = gy + sag * math.sin(math.pi * u)
                if prev:
                    pygame.draw.line(surf, (28, 32, 22), prev, (px, py), 2)
                prev = (px, py)
            for j in range(count):
                u = (j + 0.5) / count
                px = x - half + 2 * half * u
                py = gy + sag * math.sin(math.pi * u) + 3
                bulbs.append([px, py, rng.choice(LIGHT_COLORS), rng.uniform(0, math.tau),
                              rng.uniform(1.5, 3.5)])


def draw_house(surf, glow, x, base, w, h):
    wall = (58, 42, 50)
    roof_h = h * 0.72
    chim = pygame.Rect(int(x + w * 0.14), int(base - h - roof_h * 0.85), 9, int(roof_h * 0.7))
    pygame.draw.rect(surf, (82, 50, 50), chim)
    pygame.draw.rect(surf, (210, 220, 240), (chim.x - 1, chim.y - 3, chim.w + 2, 4), border_radius=2)
    pygame.draw.rect(surf, wall, (int(x - w / 2), int(base - h), int(w), int(h)))
    pygame.draw.rect(surf, (44, 32, 40), (int(x - w / 2), int(base - h), int(w * 0.16), int(h)))
    roof = [(x - w / 2 - 7, base - h + 3), (x, base - h - roof_h), (x + w / 2 + 7, base - h + 3)]
    pygame.draw.polygon(surf, (200, 212, 236), roof)
    pygame.draw.line(surf, (110, 120, 155), (x - w / 2 - 7, base - h + 4), (x + w / 2 + 7, base - h + 4), 2)
    for k in range(7):
        px = x - w / 2 - 4 + (w + 8) * k / 6
        pygame.draw.circle(surf, (200, 212, 236), (px, base - h + 4), 2.5)
    win = max(8, int(w * 0.22))
    wy = int(base - h * 0.66)
    door_w = max(7, int(w * 0.18))
    pygame.draw.rect(surf, (36, 24, 26), (int(x - door_w / 2), int(base - h * 0.55), door_w, int(h * 0.55)))
    for wx in (x - w * 0.3, x + w * 0.3):
        rect = pygame.Rect(int(wx - win / 2), wy, win, win)
        pygame.draw.rect(surf, (255, 206, 110), rect)
        pygame.draw.line(surf, (120, 76, 40), (rect.centerx, rect.top), (rect.centerx, rect.bottom - 1), 1)
        pygame.draw.line(surf, (120, 76, 40), (rect.left, rect.centery), (rect.right - 1, rect.centery), 1)
        glow.draw(surf, rect.center, 34, (110, 80, 28), 0.9)
    pygame.draw.ellipse(surf, (190, 202, 230), (int(x - w / 2 - 10), int(base - 5), int(w + 20), 10))


def draw_moon(surf, glow, pos, radius):
    glow.draw(surf, pos, 260, (60, 54, 34), 1.0, power=2.4)
    glow.draw(surf, pos, 120, (70, 64, 42), 1.0, power=1.6)
    scale = 3
    size = radius * 2 * scale + 8
    big = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size / 2
    R = radius * scale
    for r in range(int(R), 0, -1):
        f = r / R
        col = lerp_color((255, 246, 214), (238, 216, 160), f ** 2)
        pygame.draw.circle(big, (*col, 255), (c - (1 - f) * R * 0.15, c - (1 - f) * R * 0.15), r)
    rng = random.Random(7)
    for _ in range(9):
        a = rng.uniform(0, math.tau)
        d = rng.uniform(0, 0.7) * R
        cr = rng.uniform(0.06, 0.16) * R
        pygame.draw.circle(big, (236, 220, 178, 255), (c + math.cos(a) * d, c + math.sin(a) * d), cr)
    moon = pygame.transform.smoothscale(big, (size // scale, size // scale))
    surf.blit(moon, (pos[0] - moon.get_width() / 2, pos[1] - moon.get_height() / 2))


def hill_line(base, waves):
    return [(x, base + sum(a * math.sin(x * f + p) for a, f, p in waves)) for x in range(0, W + 8, 8)]


def ground_top(x):
    return 574 + 9 * math.sin(x * 0.006 + 1.0) + 5 * math.sin(x * 0.014 + 2.5)


def build_background(rng, glow):
    """Returns the static background surface and the list of tree bulbs."""
    bg = pygame.Surface((W, H)).convert()
    for y in range(H):
        t = clamp(y / 520) ** 1.2
        pygame.draw.line(bg, lerp_color(SKY_TOP, SKY_BOTTOM, t), (0, y), (W, y))

    draw_moon(bg, glow, MOON_POS, 44)

    # far hills with small dark tree silhouettes
    far = hill_line(470, [(18, 0.004, 0.5), (9, 0.011, 2.0)])
    gradient_fill_polygon(bg, far + [(W, H), (0, H)], (66, 80, 122), (52, 64, 104), 440, 560)
    for _ in range(55):
        x = rng.uniform(0, W)
        y = 470 + 18 * math.sin(x * 0.004 + 0.5) + 9 * math.sin(x * 0.011 + 2.0) + 4
        h = rng.uniform(14, 30)
        pygame.draw.polygon(bg, (36, 48, 80), [(x - h * 0.3, y), (x, y - h), (x + h * 0.3, y)])

    # atmospheric haze for depth
    haze = pygame.Surface((W, 120), pygame.SRCALPHA)
    for y in range(120):
        a = int(60 * math.sin(math.pi * y / 120))
        pygame.draw.line(haze, (120, 140, 190, a), (0, y), (W, y))
    bg.blit(haze, (0, 420))

    # middle hills, houses and medium trees
    mid_waves = [(14, 0.0052, 3.1), (7, 0.013, 0.7)]
    mid = hill_line(515, mid_waves)
    gradient_fill_polygon(bg, mid + [(W, H), (0, H)], (112, 128, 172), (92, 108, 152), 490, 580)

    def mid_y(x):
        return 515 + sum(a * math.sin(x * f + p) for a, f, p in mid_waves)

    houses = [(392, 56, 36), (488, 46, 30), (818, 52, 34), (912, 62, 40)]
    for _ in range(16):
        x = rng.uniform(10, W - 10)
        if any(abs(x - hx) < 45 for hx, _, _ in houses):
            continue
        h = rng.uniform(45, 85)
        draw_pine(bg, x, mid_y(x) + 6, h, h * 0.55, (26, 52, 64), (20, 40, 52),
                  (150, 168, 205), (40, 30, 30), tiers=4, snow_amount=0.6)
    for hx, hw, hh in houses:
        draw_house(bg, glow, hx, mid_y(hx) + 4, hw, hh)

    # snowy foreground
    ground = [(x, ground_top(x)) for x in range(0, W + 8, 8)]
    gradient_fill_polygon(bg, ground + [(W, H), (0, H)], (58, 70, 108), (84, 96, 138), 560, H)
    pygame.draw.lines(bg, (120, 134, 178), False, ground, 2)
    shadow = pygame.Surface((W, H), pygame.SRCALPHA)
    for _ in range(14):
        x = rng.uniform(0, W)
        y = rng.uniform(600, H)
        w = rng.uniform(80, 220)
        pygame.draw.ellipse(shadow, (90, 110, 160, 26), (x - w / 2, y - w * 0.06, w, w * 0.12))
    bg.blit(shadow, (0, 0))
    for _ in range(260):
        x, y = rng.uniform(0, W), rng.uniform(590, H)
        v = rng.randint(160, 200)
        bg.set_at((int(x), int(y)), (v, v, 235))

    # foreground trees (some decorated with lights)
    bulbs = []
    fg_trees = [
        (95, 712, 430, 250, True), (255, 672, 300, 175, True),
        (1185, 715, 440, 255, True), (1035, 668, 290, 165, False),
    ]
    for x, base, h, w, lit in fg_trees:
        draw_pine(bg, x, base, h, w, (22, 74, 60), (12, 48, 42), (226, 236, 252),
                  (70, 44, 30), tiers=6, bulbs=bulbs if lit else None, rng=rng)
        pygame.draw.ellipse(bg, (150, 165, 205), (x - w * 0.45, base - 8, w * 0.9, 16))
    return bg, bulbs


def make_vignette():
    sw, sh = 64, 36
    small = pygame.Surface((sw, sh), pygame.SRCALPHA)
    for y in range(sh):
        for x in range(sw):
            dx = (x + 0.5) / sw * 2 - 1
            dy = (y + 0.5) / sh * 2 - 1
            d = math.sqrt(dx * dx * 0.85 + dy * dy)
            a = clamp((d - 0.6) / 0.75) ** 1.5 * 175
            small.set_at((x, y), (0, 2, 14, int(a)))
    return pygame.transform.smoothscale(small, (W, H))


# ---------------------------------------------------------------------------
# Animated background elements
# ---------------------------------------------------------------------------
class StarField:
    def __init__(self, rng, count=220):
        self.stars = []
        while len(self.stars) < count:
            x, y = rng.uniform(0, W), rng.uniform(5, 430) ** 1.0
            if math.hypot(x - MOON_POS[0], y - MOON_POS[1]) < 80:
                continue
            big = rng.random() < 0.07
            self.stars.append((x, y, big, rng.uniform(0, math.tau), rng.uniform(1.0, 3.5),
                               rng.uniform(0.35, 1.0) * (1 - y / 520)))

    def draw(self, surf, t, glow):
        for x, y, big, phase, speed, base in self.stars:
            b = base * (0.55 + 0.45 * math.sin(t * speed + phase))
            v = int(90 + 165 * b)
            col = (v, v, min(255, v + 25))
            if big:
                glow.draw(surf, (x, y), 10, (120, 130, 170), b)
                pygame.draw.circle(surf, col, (x, y), 1.6)
                if b > 0.6:
                    ln = 3 + 5 * (b - 0.6)
                    pygame.draw.line(surf, col, (x - ln, y), (x + ln, y))
                    pygame.draw.line(surf, col, (x, y - ln), (x, y + ln))
            else:
                surf.set_at((int(x), int(y)), col)


class ChristmasLights:
    """Twinkling bulbs on the decorated trees."""

    def __init__(self, bulbs):
        self.bulbs = bulbs

    def draw(self, surf, t, glow):
        for i, (x, y, col, phase, speed) in enumerate(self.bulbs):
            wave = 0.5 + 0.5 * math.sin(t * speed + phase)
            chase = 0.5 + 0.5 * math.sin(t * 2.2 - i * 0.6)
            b = 0.25 + 0.75 * (wave * 0.6 + chase * 0.4) ** 1.5
            glow.draw(surf, (x, y), 16, col, b * 0.85)
            aa_circle(surf, lerp_color((60, 50, 40), col, 0.35 + 0.65 * b), (x, y), 3)
            if b > 0.6:
                pygame.draw.circle(surf, (255, 255, 240), (x - 1, y - 1), 1)


class Snowflake:
    LAYERS = {  # radius range, speed range, alpha, sway
        0: ((1, 1), (18, 38), 150, 8),
        1: ((1, 2), (35, 70), 200, 14),
        2: ((2, 4), (70, 125), 235, 22),
    }

    def __init__(self, rng, layer):
        self.rng = rng
        self.layer = layer
        self.reset(initial=True)

    def reset(self, initial=False):
        rng = self.rng
        (rmin, rmax), (smin, smax), self.alpha, sway = self.LAYERS[self.layer]
        self.radius = rng.randint(rmin, rmax)
        self.speed = rng.uniform(smin, smax)
        self.sway = rng.uniform(sway * 0.4, sway)
        self.freq = rng.uniform(0.6, 1.6)
        self.phase = rng.uniform(0, math.tau)
        self.x = rng.uniform(-20, W + 20)
        self.y = rng.uniform(-20, H) if initial else rng.uniform(-60, -10)
        self.floor = rng.uniform(470, 560) if self.layer == 0 else H + 10

    def update(self, dt, t, wind):
        self.y += self.speed * dt
        self.x += (wind * (0.4 + self.layer * 0.3) + math.cos(t * self.freq + self.phase) * self.sway) * dt
        if self.y > self.floor:
            self.reset()
        if self.x < -30:
            self.x += W + 60
        elif self.x > W + 30:
            self.x -= W + 60

    def draw(self, surf):
        blit_dot(surf, self.radius, (self.x, self.y), self.alpha)


class Particle:
    def __init__(self, x, y, vx, vy, radius, life, gravity=760, drag=1.6, alpha=255):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.radius, self.life, self.max_life = radius, life, life
        self.gravity, self.drag, self.alpha = gravity, drag, alpha

    def update(self, dt):
        self.life -= dt
        self.vy += self.gravity * dt
        k = math.exp(-self.drag * dt)
        self.vx *= k
        self.vy *= k
        self.x += self.vx * dt
        self.y += self.vy * dt
        if self.y > H + 20:
            self.life = 0
        return self.life > 0

    def draw(self, surf):
        f = clamp(self.life / self.max_life)
        blit_dot(surf, self.radius, (self.x, self.y), self.alpha * f ** 0.7)


class Sparkle:
    def __init__(self, x, y, size, life):
        self.x, self.y, self.size, self.life, self.max_life = x, y, size, life, life

    def update(self, dt):
        self.life -= dt
        self.y -= 6 * dt
        return self.life > 0

    def draw(self, surf, glow):
        p = 1 - self.life / self.max_life
        s = math.sin(math.pi * p)
        ln = self.size * s
        if ln < 0.5:
            return
        col = lerp_color((140, 140, 120), (255, 250, 225), s)
        glow.draw(surf, (self.x, self.y), 12, (150, 140, 100), s * 0.8)
        pygame.draw.line(surf, col, (self.x - ln, self.y), (self.x + ln, self.y))
        pygame.draw.line(surf, col, (self.x, self.y - ln), (self.x, self.y + ln))
        d = ln * 0.45
        pygame.draw.line(surf, col, (self.x - d, self.y - d), (self.x + d, self.y + d))
        pygame.draw.line(surf, col, (self.x - d, self.y + d), (self.x + d, self.y - d))


# ---------------------------------------------------------------------------
# Snowballs and the snowman
# ---------------------------------------------------------------------------
def make_snowball_surface(r, rng):
    """Shaded snowball: highlight toward the moon (upper right), blue shadow below."""
    scale = 2
    pad = 3
    size = (r + pad) * 2 * scale
    big = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size / 2
    R = r * scale
    hx, hy = c + R * 0.34, c - R * 0.42
    hi, mid, shadow = (255, 255, 255), (214, 225, 244), (96, 112, 160)
    for i in range(int(R), 0, -1):
        t = i / R
        col = lerp_color(hi, mid, t / 0.7) if t < 0.7 else lerp_color(mid, shadow, (t - 0.7) / 0.3)
        pygame.draw.circle(big, (*col, 255), (lerp(hx, c, t), lerp(hy, c, t)), i)
    for _ in range(int(r * 1.2)):
        a = rng.uniform(0, math.tau)
        d = math.sqrt(rng.random()) * R * 0.88
        px, py = c + math.cos(a) * d, c + math.sin(a) * d
        base = big.get_at((int(px), int(py)))
        tone = rng.choice((-22, -14, 12))
        col = tuple(max(0, min(255, base[k] + tone)) for k in range(3))
        pygame.draw.circle(big, (*col, 255), (px, py), rng.uniform(1.5, 3.5))
    return pygame.transform.smoothscale(big, (size // scale, size // scale)), pad


class Snowball:
    def __init__(self, radius, rest_y, drop_time, rng):
        self.r = radius
        self.x = CENTER_X
        self.rest_y = rest_y
        self.drop_time = drop_time
        self.start_y = -radius - 40
        self.fall_dur = 0.055 * math.sqrt(rest_y - self.start_y)
        self.y = self.start_y
        self.state = "waiting"
        self.land_time = None
        self.offset = 0.0          # bounce height (negative = up)
        self.squash = 0.0
        self.support_shift = 0.0   # follows the ball underneath when it squashes
        self.jolts = []
        self.surf, self.pad = make_snowball_surface(radius, rng)

    def jolt(self, t, amp):
        self.jolts.append((t, amp))

    def update(self, t):
        landed = False
        if self.state == "waiting" and t >= self.drop_time:
            self.state = "falling"
        if self.state == "falling":
            p = progress(t, self.drop_time, self.fall_dur)
            self.y = lerp(self.start_y, self.rest_y, ease_in_quad(p))
            if p >= 1:
                self.state = "bouncing"
                self.land_time = t
                self.y = self.rest_y
                landed = True
        s = 0.0
        if self.land_time is not None:
            bt = t - self.land_time
            if self.state == "bouncing":
                self.offset = -self.r * 0.55 * math.exp(-5.2 * bt) * abs(math.sin(10.5 * bt))
                if bt > 1.4:
                    self.state = "rest"
                    self.offset = 0.0
            s += 0.22 * math.exp(-6.5 * bt) * math.cos(bt * 26)
        self.jolts = [(jt, a) for jt, a in self.jolts if t - jt < 1.2]
        for jt, amp in self.jolts:
            d = t - jt
            s += amp * math.exp(-7 * d) * math.sin(d * 30)
        self.squash = clamp(s, -0.3, 0.3)
        return landed

    @property
    def visible(self):
        return self.state != "waiting"

    def bottom(self):
        return self.y + self.r + self.offset + self.support_shift

    def scale_xy(self):
        return 1 + self.squash, 1 - self.squash

    def top(self):
        return self.bottom() - 2 * self.r * self.scale_xy()[1]

    def center(self):
        sy = self.scale_xy()[1]
        return self.x, self.bottom() - self.r * sy

    def draw(self, surf):
        if not self.visible:
            return
        sx, sy = self.scale_xy()
        img = self.surf
        if abs(self.squash) > 0.003:
            w, h = self.surf.get_size()
            img = pygame.transform.smoothscale(self.surf, (int(w * sx), int(h * sy)))
        surf.blit(img, (self.x - img.get_width() / 2, self.bottom() + self.pad * sy - img.get_height()))


class Snowman:
    def __init__(self, rng):
        self.rng = rng
        r1, r2, r3 = 82, 61, 45
        y1 = GROUND_Y - r1 * 0.92
        y2 = y1 - (r1 + r2) * 0.80
        y3 = y2 - (r2 + r3) * 0.84
        self.balls = [Snowball(r1, y1, 0.8, rng),
                      Snowball(r2, y2, 3.4, rng),
                      Snowball(r3, y3, 5.9, rng)]
        last = self.balls[-1]
        self.L = last.drop_time + last.fall_dur + 1.0       # comes to life
        self.complete_time = self.L + 5.2
        self.shadow = self._make_shadow()
        self.hat_flakes = []
        self.hat_snow = []
        self.next_hat_flake = 0.0
        self.hat = None
        self.hat_landed = False

    @staticmethod
    def _make_shadow():
        w, h = 420, 64
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        for i in range(30, 0, -1):
            f = i / 30
            pygame.draw.ellipse(s, (40, 52, 100, int(9 + 4 * (1 - f))),
                                (w / 2 - w / 2 * f, h / 2 - h / 2 * f, w * f, h * f))
        return s

    # -- timeline helpers ---------------------------------------------------
    def p(self, t, offset, dur):
        return progress(t, self.L + offset, dur)

    # -- update -------------------------------------------------------------
    def update(self, t, dt, on_impact):
        for i, ball in enumerate(self.balls):
            if ball.update(t):
                on_impact(ball, i)
                for lower in self.balls[:i]:
                    lower.jolt(t, 0.07 * (1 + 0.3 * (i - self.balls.index(lower))))
            if i > 0 and ball.state in ("bouncing", "rest"):
                below = self.balls[i - 1]
                ball.support_shift = below.top() - (below.rest_y - below.r)
        self._update_hat(t)
        self._update_hat_flakes(t, dt)

    HAT_START, HAT_FALL = 4.2, 0.75

    def _update_hat(self, t):
        hp = t - (self.L + self.HAT_START)
        if hp <= 0:
            self.hat = None
            return
        hx, hy = self.balls[2].center()
        r3 = self.balls[2].r
        base_rest = hy - r3 * 0.55          # brim line where the head is about as wide as the hat
        fall = clamp(hp / self.HAT_FALL)
        drop = -(base_rest + r3 * 2.5) * (1 - ease_in_quad(fall))   # falls from above the screen
        sx = sy = 1.0
        if fall >= 1:
            bt = hp - self.HAT_FALL
            if not self.hat_landed:
                self.hat_landed = True
                self.balls[2].jolt(t, 0.05)
            sq = 0.2 * math.exp(-6 * bt) * math.cos(bt * 24)
            sx, sy = 1 + sq * 0.6, 1 - sq
        sway = (math.sin(t * 1.6) * 4 + math.sin(t * 2.7) * 1.5) * clamp(hp - self.HAT_FALL)
        base_y = base_rest + drop
        p0 = (hx, base_y)
        p1 = (hx - r3 * 0.05, base_y - r3 * 1.45 * sy)
        p2 = (hx + (r3 * 1.15 + sway) * sx, base_y - (r3 * 0.9 - sway * 0.3) * sy)
        self.hat = {"p0": p0, "p1": p1, "p2": p2, "bw": r3 * 1.72 * sx, "settled": fall >= 1}

    def hat_point(self, s, u, width_scale=1.0):
        h = self.hat
        p0, p1, p2 = h["p0"], h["p1"], h["p2"]
        a, b, c = (1 - s) ** 2, 2 * (1 - s) * s, s * s
        cx = a * p0[0] + b * p1[0] + c * p2[0]
        cy = a * p0[1] + b * p1[1] + c * p2[1]
        dx = 2 * (1 - s) * (p1[0] - p0[0]) + 2 * s * (p2[0] - p1[0])
        dy = 2 * (1 - s) * (p1[1] - p0[1]) + 2 * s * (p2[1] - p1[1])
        ln = math.hypot(dx, dy) or 1
        nx, ny = -dy / ln, dx / ln
        w = (h["bw"] / 2 * (1 - s) ** 0.85 + 3) * width_scale
        return cx + nx * w * u, cy + ny * w * u

    def _update_hat_flakes(self, t, dt):
        if self.hat is None or t < self.L + self.HAT_START + self.HAT_FALL + 0.6:
            return
        rng = self.rng
        if t >= self.next_hat_flake and len(self.hat_snow) + len(self.hat_flakes) < 16:
            self.next_hat_flake = t + rng.uniform(0.7, 1.6)
            s, u = rng.uniform(0.08, 0.6), rng.uniform(-0.75, 0.85)
            tx, ty = self.hat_point(s, u)
            self.hat_flakes.append({"s": s, "u": u, "x0": tx + rng.uniform(-70, 70),
                                    "y": ty - 230, "y0": ty - 230, "phase": rng.uniform(0, 6),
                                    "r": rng.choice((1, 2, 2))})
        keep = []
        for f in self.hat_flakes:
            tx, ty = self.hat_point(f["s"], f["u"])
            f["y"] += 62 * dt
            prog = clamp((f["y"] - f["y0"]) / max(1, ty - f["y0"]))
            f["x"] = lerp(f["x0"], tx, ease_in_out_sine(prog)) + math.sin(t * 2 + f["phase"]) * 5 * (1 - prog)
            if prog >= 1:
                self.hat_snow.append((f["s"], f["u"], f["r"]))
            else:
                keep.append(f)
        self.hat_flakes = keep

    # -- drawing ------------------------------------------------------------
    def draw(self, surf, t, glow):
        b1 = self.balls[0]
        # glow around the finished snowman
        g = self.p(t, 5.0, 1.5)
        if g > 0:
            cx, cy = self.balls[1].center()
            glow.draw(surf, (cx, cy - 10), 260, (52, 60, 98), g * (0.4 + 0.15 * math.sin(t * 1.5)))
        # ground shadow grows as the first snowball falls
        if b1.visible:
            k = clamp((b1.y - b1.start_y) / (b1.rest_y - b1.start_y)) ** 2
            sw = int(self.shadow.get_width() * (0.35 + 0.65 * k))
            sh = int(self.shadow.get_height() * (0.35 + 0.65 * k))
            img = self.shadow if k >= 1 else pygame.transform.smoothscale(self.shadow, (sw, sh))
            img.set_alpha(int(255 * k))
            surf.blit(img, (CENTER_X - sw / 2, GROUND_Y - sh / 2 + 4))
        self._draw_arms(surf, t)
        for ball in self.balls:
            ball.draw(surf)
        self._draw_buttons(surf, t)
        self._draw_face(surf, t)
        self._draw_scarf(surf, t)
        self._draw_hat(surf, t)

    def _draw_arms(self, surf, t):
        grow = ease_out_cubic(self.p(t, 2.4, 0.5))
        if grow <= 0:
            return
        raise_p = self.p(t, 2.9, 0.9)
        idle = self.p(t, 3.8, 1.0)
        cx, cy = self.balls[1].center()
        r2 = self.balls[1].r
        base_angle = lerp(-35, 28, ease_out_back(raise_p)) if raise_p > 0 else -35
        for side in (1, -1):
            wave = math.sin(t * 3.0) * 8 if side == 1 else math.sin(t * 2.1 + 1) * 3
            ang = base_angle + wave * idle
            a = math.radians(ang if side == 1 else 180 - ang)
            root = (cx + side * r2 * 0.78, cy - r2 * 0.28)
            self._stick(surf, root, a, 92 * grow, side)

    @staticmethod
    def _stick(surf, root, a, length, side):
        if length < 2:
            return
        dx, dy = math.cos(a), -math.sin(a)
        end = (root[0] + dx * length, root[1] + dy * length)
        dark, light = (150, 100, 58), (196, 140, 86)
        pygame.draw.line(surf, dark, root, end, 6)
        pygame.draw.circle(surf, dark, end, 3)
        pygame.draw.line(surf, light, (root[0], root[1] - 1), (end[0], end[1] - 1), 2)
        for frac, off, ln in ((0.6, 38, 0.3), (0.82, -32, 0.2), (1.0, 24, 0.13), (1.0, -22, 0.12)):
            bx, by = root[0] + dx * length * frac, root[1] + dy * length * frac
            ba = a + math.radians(off * side)
            ex, ey = bx + math.cos(ba) * length * ln, by - math.sin(ba) * length * ln
            pygame.draw.line(surf, dark, (bx, by), (ex, ey), 3)

    def _draw_face(self, surf, t):
        hx, hy = self.balls[2].center()
        r3 = self.balls[2].r
        ep = self.p(t, 0.0, 0.45)
        if ep > 0:
            s = max(0.0, ease_out_back(ep, 2.2))
            blink = 1.0
            phase = (t - self.L) % 4.3
            if t > self.L + 1.5 and phase < 0.14:
                blink = 0.2
            for side in (-1, 1):
                ex, ey = hx + side * r3 * 0.36, hy - r3 * 0.06
                rad = 5.6 * s
                rect = pygame.Rect(0, 0, int(rad * 2) + 1, max(2, int(rad * 2 * blink)))
                rect.center = (int(ex), int(ey))
                pygame.draw.ellipse(surf, (22, 22, 30), rect)
                if blink > 0.5 and s > 0.5:
                    pygame.draw.circle(surf, (200, 205, 225), (ex + 2, ey - 2), 1.6)
        npg = self.p(t, 0.5, 0.6)
        if npg > 0:
            ln = r3 * 0.95 * max(0.0, ease_out_back(npg, 1.6))
            bx, by = hx + 2, hy + r3 * 0.16
            tip = (bx + ln, by + ln * 0.16)
            aa_polygon(surf, (246, 132, 34), [(bx - 3, by - 7), tip, (bx - 3, by + 7)])
            aa_polygon(surf, (206, 94, 22), [(bx - 3, by + 1), tip, (bx - 3, by + 7)])
            for f in (0.25, 0.45, 0.65):
                px, py = lerp(bx, tip[0], f), lerp(by, tip[1], f)
                hw = 7 * (1 - f)
                pygame.draw.line(surf, (170, 76, 18), (px, py - hw * 0.8), (px + 2, py - hw * 0.2), 1)
        for i in range(6):
            dp = self.p(t, 1.0 + i * 0.12, 0.3)
            if dp <= 0:
                continue
            ang = math.radians(lerp(35, 145, i / 5))
            px = hx - 2 + math.cos(ang) * r3 * 0.44
            py = hy + r3 * 0.14 + math.sin(ang) * r3 * 0.44
            aa_circle(surf, (26, 26, 32), (px, py), 3.2 * max(0.0, ease_out_back(dp, 2.0)))

    def _draw_buttons(self, surf, t):
        cx, cy = self.balls[1].center()
        r2 = self.balls[1].r
        for i, fy in enumerate((-0.36, 0.04, 0.44)):
            bp = self.p(t, 1.7 + i * 0.2, 0.35)
            if bp <= 0:
                continue
            s = max(0.0, ease_out_back(bp, 2.0))
            pos = (cx + 2, cy + r2 * fy)
            aa_circle(surf, (24, 24, 30), pos, 6.5 * s)
            if s > 0.6:
                pygame.draw.circle(surf, (110, 115, 135), (pos[0] + 2, pos[1] - 2), 1.6)

    def _draw_scarf(self, surf, t):
        sp = self.p(t, 3.4, 1.0)
        if sp <= 0:
            return
        hx, hy = self.balls[2].center()
        r3 = self.balls[2].r
        neck = hy + r3 * 0.86
        red, dark, white = (198, 30, 42), (138, 16, 28), (240, 240, 245)
        # hanging tail (drawn first so the band overlaps its top)
        tail_p = ease_out_cubic(clamp((sp - 0.4) / 0.6))
        if tail_p > 0:
            L = 80 * tail_p
            x0, y0 = hx + r3 * 0.42, neck + 2
            n = 12
            center = []
            for k in range(n + 1):
                s = k / n
                wave = math.sin(t * 3.4 - s * 5) * (3 + 9 * s)
                center.append((x0 + s * 18 + wave * s, y0 + s * L))
            left = [(x - 8.5, y) for x, y in center]
            right = [(x + 8.5, y) for x, y in reversed(center)]
            aa_polygon(surf, red, left + right)
            aa_polygon(surf, dark, [(x + 3, y) for x, y in center] + right)
            for s0, s1 in ((0.52, 0.62), (0.72, 0.82)):
                k0, k1 = int(s0 * n), int(s1 * n)
                if k1 <= k0:
                    continue
                band = [(center[k][0] - 8.5, center[k][1]) for k in range(k0, k1 + 1)]
                band += [(center[k][0] + 8.5, center[k][1]) for k in range(k1, k0 - 1, -1)]
                aa_polygon(surf, white, band)
            ex, ey = center[-1]
            for j in range(5):
                fx = ex - 7 + j * 3.5
                pygame.draw.line(surf, red, (fx, ey), (fx + math.sin(t * 5 + j) * 2, ey + 7), 2)
        # band around the neck, wrapping from left to right
        bw = r3 * 2.05
        band_p = ease_out_cubic(clamp(sp * 1.6))
        m = 16
        top, bottom = [], []
        for k in range(m + 1):
            u = band_p * k / m
            px = hx - bw / 2 + bw * u
            cyy = neck + 6 * math.sin(math.pi * u) + math.sin(t * 4 + u * 6) * 1.0
            top.append((px, cyy - 9))
            bottom.append((px, cyy + 9))
        if band_p > 0.02:
            aa_polygon(surf, red, top + list(reversed(bottom)))
            aa_polygon(surf, dark, [(x, y - 5) for x, y in bottom] + list(reversed(bottom)))
            for k in range(1, m, 2):
                x, y = top[k]
                pygame.draw.line(surf, (170, 22, 34), (x, y + 2), (x, y + 13), 1)

    def _draw_hat(self, surf, t):
        if self.hat is None:
            return
        h = self.hat
        steps = 14
        left = [self.hat_point(i / steps, -1) for i in range(steps + 1)]
        right = [self.hat_point(i / steps, 1) for i in range(steps, -1, -1)]
        aa_polygon(surf, (150, 18, 30), left + right)
        hl_l = [self.hat_point(i / steps, -0.15) for i in range(steps + 1)]
        hl_r = [self.hat_point(i / steps, 0.85) for i in range(steps, -1, -1)]
        aa_polygon(surf, (214, 38, 50), hl_l + hl_r)
        for s, u, r in self.hat_snow:
            x, y = self.hat_point(s, u)
            aa_circle(surf, (245, 248, 255), (x, y), r)
        # white fluffy trim
        bx, by = h["p0"]
        half = h["bw"] / 2 + 4
        for shade, off in (((200, 208, 228), 2), ((248, 250, 255), 0)):
            for k in range(11):
                u = k / 10
                px = bx - half + 2 * half * u
                py = by + 1 + 4 * math.sin(math.pi * u)      # brim wraps around the round head
                aa_circle(surf, shade, (px + off * 0.5, py + off), 7.5 + (k % 2))
        # pom-pom
        px, py = h["p2"]
        aa_circle(surf, (200, 208, 228), (px + 1, py + 2), 12)
        aa_circle(surf, (250, 250, 255), (px, py), 11)
        for k in range(6):
            a = k * math.tau / 6 + 0.4
            aa_circle(surf, (250, 250, 255), (px + math.cos(a) * 9, py + math.sin(a) * 9), 5)
        for f in self.hat_flakes:
            if "x" in f:
                blit_dot(surf, f["r"], (f["x"], f["y"]), 240)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Text-character renderer: turns every frame into colored letters on black
# ---------------------------------------------------------------------------
MONO_FONTS = ["consolas", "cascadiamono", "lucidaconsole", "couriernew", "menlo", "dejavusansmono"]


class AsciiRenderer:
    RAMP = " .,:;-~=+*xoO#%@"
    CELL_W, CELL_H = 3, 5           # about 427 x 144 characters at 1280 x 720

    def __init__(self):
        cw, ch = self.CELL_W, self.CELL_H
        self.cols, self.rows = -(-W // cw), -(-H // ch)
        self.full = (self.cols * cw, self.rows * ch)
        # draw each character large, then shrink it to the tiny cell so it stays smooth
        big_h = ch * 4
        font = load_font(MONO_FONTS, big_h, bold=True)
        atlas = []
        for c in self.RAMP:
            big = pygame.Surface((cw * 4, big_h))
            big.fill((0, 0, 0))
            img = font.render(c, True, (255, 255, 255))
            big.blit(img, ((big.get_width() - img.get_width()) // 2, (big_h - img.get_height()) // 2))
            cell = pygame.transform.smoothscale(big, (cw, ch))
            atlas.append(pygame.surfarray.array_red(cell))            # (cw, ch)
        atlas = np.array(atlas, dtype=np.float32)
        atlas = np.clip(atlas / max(1.0, atlas[1:].max()) * 255, 0, 255)  # use the full range
        self.atlas = atlas.astype(np.uint16)
        n = len(self.RAMP) - 1
        v = np.arange(256)
        # brightness -> character index, with a gamma curve so dark areas stay sparse
        self.lut = np.where(v > 30, np.minimum(n, ((v / 255.0) ** 0.8 * n * 1.15).astype(int)), 0)
        self.small = pygame.Surface((self.cols, self.rows))
        self.mask = pygame.Surface(self.full)
        shape = (self.cols, cw, self.rows, ch, 3)
        self.buf = np.empty(shape, dtype=np.uint16)

    def render(self, scene, target):
        pygame.transform.smoothscale(scene, (self.cols, self.rows), self.small)
        # work in pygame's (x, y) layout so the result can be copied straight to the screen
        rgb = pygame.surfarray.array3d(self.small).astype(np.uint16)       # (cols, rows, 3)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        lum = (r * 299 + g * 587 + b * 114) // 1000
        # strong reds/oranges/greens also count as bright, so the hat, scarf,
        # carrot and lights get dense letters while blue scenery stays dim
        bright = np.maximum(np.maximum(r, g), lum)
        letters = self.atlas[self.lut[bright]].transpose(0, 2, 1, 3)      # (cols, cw, rows, ch)
        np.minimum(rgb * 2, 255, out=rgb)                                  # brightened scene color
        np.multiply(letters[..., None], rgb[:, None, :, None, :], out=self.buf)
        self.buf >>= 8
        pygame.surfarray.blit_array(self.mask, self.buf.reshape(self.full[0], self.full[1], 3))
        target.blit(self.mask, (0, 0))
        # soft glow around bright letters
        glow = pygame.transform.smoothscale(self.mask, (self.full[0] // 6, self.full[1] // 6))
        glow = pygame.transform.smoothscale(glow, self.full)
        target.blit(glow, (0, 0), special_flags=pygame.BLEND_RGB_ADD)


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------
class ChristmasScene:
    def __init__(self, screen):
        self.screen = screen
        self.canvas = pygame.Surface((W, H)).convert()
        self.ascii = AsciiRenderer()
        self.rng = random.Random(2512)
        self.t = 0.0
        self.glow = GlowBank()
        self.glow.warm(260, (52, 60, 98))
        self.glow.warm(150, (80, 70, 44), 2.2)
        self.background, bulbs = build_background(self.rng, self.glow)
        self.vignette = make_vignette()
        self.stars = StarField(self.rng)
        self.lights = ChristmasLights(bulbs)
        self.snow_back = [Snowflake(self.rng, 0) for _ in range(170)] + \
                         [Snowflake(self.rng, 1) for _ in range(130)]
        self.snow_front = [Snowflake(self.rng, 2) for _ in range(60)]
        self.snowman = Snowman(self.rng)
        self.particles = []
        self.sparkles = []
        self.next_sparkle = 0.0

    def on_impact(self, ball, index):
        rng = self.rng
        cx, cy = ball.x, ball.bottom()
        count = (90, 55, 40)[index]
        power = (1.0, 0.8, 0.7)[index]
        for _ in range(count):
            a = rng.uniform(math.pi * 1.05, math.pi * 1.95)
            sp = rng.uniform(90, 330) * power
            x = cx + rng.uniform(-ball.r * 0.85, ball.r * 0.85)
            self.particles.append(Particle(x, cy - rng.uniform(0, 6), math.cos(a) * sp, math.sin(a) * sp,
                                           rng.choice((1, 2, 2, 3)), rng.uniform(0.5, 1.2)))
        for _ in range(int(14 * power)):  # soft puff of snow dust
            side = rng.choice((-1, 1))
            self.particles.append(Particle(cx + side * rng.uniform(ball.r * 0.4, ball.r), cy - 4,
                                           side * rng.uniform(40, 120), rng.uniform(-60, -20),
                                           rng.choice((5, 6, 7)), rng.uniform(0.6, 1.0),
                                           gravity=40, drag=2.5, alpha=90))

    def update(self, dt):
        self.t += dt
        t = self.t
        wind = 18 + 10 * math.sin(t * 0.3)
        for f in self.snow_back:
            f.update(dt, t, wind)
        for f in self.snow_front:
            f.update(dt, t, wind)
        self.snowman.update(t, dt, self.on_impact)
        self.particles = [p for p in self.particles if p.update(dt)]
        # occasional sparkles, more once the snowman is finished
        done = t > self.snowman.complete_time
        if t >= self.next_sparkle:
            rng = self.rng
            self.next_sparkle = t + (rng.uniform(0.15, 0.4) if done else rng.uniform(0.8, 1.8))
            if done and rng.random() < 0.6:
                x = CENTER_X + rng.uniform(-150, 150)
                y = rng.uniform(260, GROUND_Y)
            else:
                x, y = rng.uniform(40, W - 40), rng.uniform(30, 600)
            self.sparkles.append(Sparkle(x, y, rng.uniform(4, 9), rng.uniform(0.6, 1.1)))
        self.sparkles = [s for s in self.sparkles if s.update(dt)]

    def draw(self):
        s = self.canvas
        t = self.t
        s.blit(self.background, (0, 0))
        self.stars.draw(s, t, self.glow)
        self.glow.draw(s, MOON_POS, 150, (80, 70, 44), 0.35 + 0.15 * math.sin(t * 0.8), 2.2)
        for f in self.snow_back:
            f.draw(s)
        self.lights.draw(s, t, self.glow)
        self.snowman.draw(s, t, self.glow)
        for p in self.particles:
            p.draw(s)
        for f in self.snow_front:
            f.draw(s)
        for sp in self.sparkles:
            sp.draw(s, self.glow)
        s.blit(self.vignette, (0, 0))
        self.ascii.render(s, self.screen)


def main():
    os.environ.setdefault("SDL_VIDEO_CENTERED", "1")   # center the window...
    pygame.init()
    screen = pygame.display.set_mode((W, H), display=0)  # ...on the main (primary) monitor
    pygame.display.set_caption("Merry Christmas - Let It Snow")
    clock = pygame.time.Clock()
    scene = ChristmasScene(screen)
    clock.tick()  # don't count loading time as the first frame
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
        dt = min(clock.tick(FPS) / 1000.0, 1 / 20)
        scene.update(dt)
        scene.draw()
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    main()
