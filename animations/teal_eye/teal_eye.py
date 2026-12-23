"""
Teal / black ASCII human eye set into a face. The eye follows your cursor.

Install:  pip3 install numpy pillow
Run:      python3 teal_eye.py
Quit:     ESC, or close the window.
"""

import math
import time
import tkinter as tk

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont, ImageTk
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
COLS, ROWS = (248, 78) if HAVE_PIL else (100, 44)
FONT_SIZE = 6
FPS = 100
GAZE_SMOOTH = 0.14
GLITCH_EVERY = (1.6, 4.5)     # seconds between glitch bursts (min, max)
GLITCH_LEN = (0.08, 0.30)     # how long a burst lasts
DILATE_GAIN = 0.150           # how far the pupil opens at full mouse speed
DILATE_SMOOTH = 0.11          # seconds for the pupil to react / settle back
DILATE_SPEED = 2.6            # cursor speed that counts as 'full' dilation

# where the eye sits inside the face, in face units
EYE_HALF_W = 1.78
EYE_HALF_H = 0.61
EYE_CY = 0.02
FACE_AX = 2.30                # how far the face extends sideways in the frame

CHARSET = (
    " .'`^\",:;Il!i~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao"
    "sgeyTSVFPEAKHDRNGBM*#W&8%@$"
)
RAMP = np.frombuffer(CHARSET.encode(), dtype=np.uint8)
GLYPH_NOISE = np.frombuffer(
    b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    b"0123456789@#%&*+=~$?!/\\<>",
    dtype=np.uint8,
)

# Three materials, each with its own colour ramp. A cell picks a material
# (skin / sclera / iris) and a brightness level inside it.
NLEV = 32                      # brightness steps per material
MAT_SKIN, MAT_SCLERA, MAT_IRIS = 0, 1, 2

SKIN_STOPS = [
    (0.00, "#000000"), (0.12, "#050a1c"), (0.26, "#062030"),
    (0.40, "#06433f"), (0.54, "#0a6f63"), (0.68, "#15a892"),
    (0.82, "#54dcc3"), (0.93, "#b8f4ea"), (1.00, "#fff4df"),
]
SCLERA_STOPS = [
    (0.00, "#000000"), (0.10, "#070f16"), (0.22, "#132430"),
    (0.36, "#2d4653"), (0.50, "#55707a"), (0.64, "#8aa2a8"),
    (0.78, "#bccbcc"), (0.90, "#e2ecea"), (1.00, "#ffffff"),
]
IRIS_STOPS = [
    (0.00, "#000000"), (0.10, "#01141c"), (0.22, "#02303a"),
    (0.34, "#04544e"), (0.46, "#067a68"), (0.58, "#0aa287"),
    (0.70, "#17c7a6"), (0.80, "#3ee0c2"), (0.89, "#79f0dc"),
    (0.95, "#b6f9ee"), (1.00, "#f2fffd"),
]


def _ramp(stops, n):
    pos = np.array([p for p, _ in stops], dtype=np.float32)
    cols = np.array(
        [[int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)] for _, c in stops],
        dtype=np.float32,
    )
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return np.stack([np.interp(t, pos, cols[:, k]) for k in range(3)], axis=1)


PAL_RGB = np.concatenate(
    [_ramp(SKIN_STOPS, NLEV), _ramp(SCLERA_STOPS, NLEV), _ramp(IRIS_STOPS, NLEV)]
).round().astype(np.uint16)
NCOL = len(PAL_RGB)
PALETTE = ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in PAL_RGB]

MAC_FONTS = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Monaco.ttf",
    "/Library/Fonts/Courier New.ttf",
]


def build_atlas(size: int):
    font = None
    for path in MAC_FONTS:
        try:
            font = ImageFont.truetype(path, size)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    chars = sorted({chr(c) for c in RAMP} | {chr(c) for c in GLYPH_NOISE})
    gw = max(1, int(round(font.getlength("M"))))
    ascent, descent = font.getmetrics()
    gh = max(1, ascent + descent)

    atlas = np.zeros((len(chars), gh, gw), dtype=np.uint8)
    lut = np.zeros(256, dtype=np.uint8)
    for i, ch in enumerate(chars):
        img = Image.new("L", (gw, gh), 0)
        ImageDraw.Draw(img).text((0, 0), ch, font=font, fill=255)
        atlas[i] = np.asarray(img)
        lut[ord(ch)] = i
    return atlas, lut, gw, gh


class AsciiEye:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Eye - Teal")
        root.configure(bg="black")

        if HAVE_PIL:
            self.atlas, self.lut, self.gw, self.gh = build_atlas(FONT_SIZE)
            self.tiles = (
                (
                    self.atlas[:, None, :, :, None].astype(np.uint16)
                    * PAL_RGB[None, :, None, None, :]
                )
                >> 8
            ).astype(np.uint8)
            self.canvas = tk.Canvas(
                root, width=COLS * self.gw, height=ROWS * self.gh,
                bg="black", bd=0, highlightthickness=0,
            )
            self.canvas.pack(padx=12, pady=12)
            self.item = self.canvas.create_image(0, 0, anchor="nw")
            self.photo = None
        else:
            self.text = tk.Text(
                root, width=COLS, height=ROWS, font=("Menlo", 10), bg="black",
                fg="#0e8c7c", bd=0, highlightthickness=0, wrap="none",
                cursor="arrow", insertwidth=0, state="disabled",
            )
            self.text.pack(padx=12, pady=12)
            self.tags = [f"c{i}" for i in range(NCOL)]
            for tag, colour in zip(self.tags, PALETTE):
                self.text.tag_configure(tag, foreground=colour)

        self.mouse = (0.0, 0.0)
        self.gaze = (0.0, 0.0)
        self.motion_accum = 0.0      # distance travelled since the last frame
        self.dilate = 0.0            # smoothed 0..1 pupil response
        self.start = time.perf_counter()
        self.last_t = self.start
        self.rng = np.random.default_rng(7)

        root.bind("<Motion>", self.on_motion)
        root.bind("<Escape>", lambda _e: root.destroy())

        # face-space coordinates
        xs = np.linspace(-1.0, 1.0, COLS, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, ROWS, dtype=np.float32)
        fx, fy = np.meshgrid(xs, ys)
        self.fx = (fx * FACE_AX).astype(np.float32)
        self.fy = fy.astype(np.float32)

        # eye-space coordinates (the old gx/gy, now a window inside the face)
        self.gx = (self.fx * (1.55 / EYE_HALF_W)).astype(np.float32)
        self.gy = ((self.fy - EYE_CY) / EYE_HALF_H).astype(np.float32)

        self.dx_cell = float(self.gx[0, 1] - self.gx[0, 0])
        self.dy_cell = float(self.gy[1, 0] - self.gy[0, 0])

        self.noise = self.rng.random((ROWS, COLS), dtype=np.float32)
        self.noise2 = self.rng.random((ROWS, COLS), dtype=np.float32)
        self.glyphs = GLYPH_NOISE[
            self.rng.integers(0, len(GLYPH_NOISE), (ROWS, COLS))
        ]

        gx, gy = self.gx, self.gy
        self.sphere = np.clip(
            1.0 - (np.sqrt(gx ** 2 + gy ** 2) / 1.45) ** 2, 0.0, 1.0
        ).astype(np.float32)
        self.sphere_lit = (0.46 + 0.52 * np.sqrt(self.sphere)).astype(np.float32)
        self.safe = np.clip(1.0 - (gx / 1.42) ** 2, 0.0, 1.0).astype(np.float32)

        vein = np.zeros((ROWS, COLS), dtype=np.float32)
        for k, ph in enumerate(self.rng.random(7) * 2.0 * np.pi):
            side = -1.0 if k % 2 else 1.0
            path = 0.30 * np.sin(gx * (5.0 + k) + ph) + 0.10 * np.sin(gx * 13.0 + ph * 2)
            w = np.exp(-((gy - path) / 0.030) ** 2)
            reach = np.clip((np.abs(gx) - 0.45) / 0.9, 0.0, 1.0)
            vein += w * reach * (0.55 + 0.45 * np.sin(ph + side * gx * 3.0))
        self.vein = (0.22 * np.clip(vein, 0.0, 1.2)).astype(np.float32)
        self.crypt_phase = self.rng.random(24).astype(np.float32) * 2.0 * np.pi

        self.face_base = self.build_face()

        self.glitch_start = 0.0
        self.glitch_end = 0.0
        self.next_glitch = 1.0

        self.frames = 0
        self.fps_t0 = time.perf_counter()
        self.tick()

    # ------------------------------------------------------------------ face
    def build_face(self) -> np.ndarray:
        """Everything around the eye: brow, socket, nose bridge, cheek, skin."""
        x, y = self.fx, self.fy

        # base skin, lit from upper-left
        lum = 0.46 - 0.10 * y - 0.05 * x

        # brow ridge: a lit bulge with shadow pooling beneath it
        lum += 0.16 * np.exp(-(((y + 0.50) / 0.20) ** 2) - ((x / 1.5) ** 2))
        lum -= 0.20 * np.exp(-(((y + 0.26) / 0.13) ** 2))

        # eye socket: soft recess around the aperture
        socket = np.sqrt((x / 1.05) ** 2 + ((y - EYE_CY) / 0.46) ** 2)
        lum -= 0.26 * np.exp(-((socket - 0.95) / 0.55) ** 2)

        # nose bridge on the right: ridge highlight then a falling shadow
        lum += 0.13 * np.exp(-(((x - 2.05) / 0.26) ** 2))
        lum -= 0.17 * np.exp(-(((x - 1.76) / 0.18) ** 2))

        # temple falls away on the left
        lum -= 0.13 * np.clip((-x - 1.55) / 0.7, 0.0, 1.0)

        # cheekbone highlight + the tear-trough crease above it
        lum += 0.12 * np.exp(-(((y - 0.62) / 0.26) ** 2) - ((x / 1.4) ** 2))
        lum -= 0.13 * np.exp(-(((y - 0.34) / 0.075) ** 2)) * np.clip(
            1.0 - (x / 1.5) ** 2, 0.0, 1.0
        )

        # brow hair: an arched band of short angled strokes
        arch = -0.58 - 0.13 * np.clip(1.0 - (x / 1.35) ** 2, 0.0, 1.0) + 0.06 * x
        band = np.exp(-(((y - arch) / 0.105) ** 2))
        hair = 0.5 + 0.5 * np.sin(x * 52.0 + y * 16.0 + self.noise2 * 3.0)
        lum -= band * (0.34 + 0.26 * hair)

        # skin texture: pores and fine grain
        lum += 0.045 * (self.noise - 0.5)
        lum += 0.030 * (self.noise2 - 0.5)
        return lum.astype(np.float32)

    # ------------------------------------------------------------------ input
    def on_motion(self, event: tk.Event) -> None:
        w = max(self.root.winfo_width(), 1)
        h = max(self.root.winfo_height(), 1)
        nx = min(max((event.x / w) * 2.0 - 1.0, -1.0), 1.0)
        ny = min(max((event.y / h) * 2.0 - 1.0, -1.0), 1.0)
        ox, oy = self.mouse
        self.motion_accum += math.hypot(nx - ox, ny - oy)
        self.mouse = (nx, ny)

    # ----------------------------------------------------------------- render
    def frame(self, t: float):
        gx, gy = self.gx, self.gy

        cycle = t % 5.2
        blink = math.sin(cycle / 0.22 * math.pi) if cycle < 0.22 else 0.0
        lid_open = 0.58 * (1.0 - blink) + 0.02

        lid = lid_open * self.safe ** 0.80
        inside = (np.abs(gy) < lid) & (np.abs(gx) < 1.42)

        now = time.perf_counter()
        dt = min(now - self.last_t, 0.1)
        self.last_t = now
        k = 1.0 - math.exp(-dt / GAZE_SMOOTH)
        gxx, gyy = self.gaze
        mx, my = self.mouse
        gxx += (mx - gxx) * k
        gyy += (my - gyy) * k
        self.gaze = (gxx, gyy)

        # the globe rotates far enough to carry the iris off to the side
        # pupil responds to how fast the cursor is moving, then settles back
        speed = self.motion_accum / max(dt, 1e-4)
        self.motion_accum = 0.0
        target = min(speed / DILATE_SPEED, 1.0)
        self.dilate += (target - self.dilate) * (
            1.0 - math.exp(-dt / DILATE_SMOOTH)
        )

        cx = gxx * 0.88 + 0.03 * math.sin(t * 0.9)
        cy = gyy * 0.42

        dx = gx - cx
        dy = gy - cy

        # as the eye rolls, the iris turns away from us and foreshortens into
        # an ellipse, squashed along the direction it has rolled
        mag = math.hypot(cx, cy)
        if mag > 1e-5:
            ux, uy = cx / mag, cy / mag
        else:
            ux, uy = 1.0, 0.0
        par = dx * ux + dy * uy          # along the roll
        perp = -dx * uy + dy * ux        # across it
        squash = max(1.0 - 0.52 * min(mag / 1.05, 1.0), 0.25)
        par_s = par / squash
        r = np.sqrt(par_s * par_s + perp * perp)
        ang = np.arctan2(dy, dx)        # fixed frame: the iris must not spin

        # the eyeball is one rigid body: its shading, veins and surface texture
        # translate with the iris, while the lids and face stay put
        ox = int(round(cx / self.dx_cell))
        oy = int(round(cy / self.dy_cell))
        if ox or oy:
            sphere_lit = np.roll(self.sphere_lit, (oy, ox), axis=(0, 1))
            sphere = np.roll(self.sphere, (oy, ox), axis=(0, 1))
            vein = np.roll(self.vein, (oy, ox), axis=(0, 1))
            gnoise = np.roll(self.noise, (oy, ox), axis=(0, 1))
        else:
            sphere_lit, sphere = self.sphere_lit, self.sphere
            vein, gnoise = self.vein, self.noise

        lum = sphere_lit + 0.07 * (gnoise - 0.5)
        lum += 0.05 * (self.noise2 - 0.5) * sphere
        lum -= vein

        pupil_r = 0.125 + 0.018 * math.sin(t * 1.3) + DILATE_GAIN * self.dilate
        # the iris is squeezed into a thinner band as the pupil widens
        iris_r = 0.46 + 0.05 * self.dilate
        iris_depth = np.clip(r * (1.0 / iris_r), 0.0, 1.0)
        in_iris = r < iris_r

        coarse = 0.5 + 0.5 * np.sin(ang * 34.0 + 6.0 * r)
        fine = 0.5 + 0.5 * np.sin(ang * 79.0 + 11.0 * r)

        crypt = np.zeros_like(r)
        for k2, ph in enumerate(self.crypt_phase):
            a0 = (k2 / len(self.crypt_phase)) * 2.0 * np.pi + ph * 0.15
            rad = 0.30 + 0.16 * math.sin(ph * 3.0)
            da = np.arctan2(np.sin(ang - a0), np.cos(ang - a0))  # fixed frame
            crypt += np.exp(-((da / 0.12) ** 2) - ((r - rad) / 0.055) ** 2)
        np.clip(crypt, 0.0, 1.0, out=crypt)

        iris_lum = (
            0.16
            + 0.66 * iris_depth ** 1.4
            + 0.17 * coarse * (0.35 + 0.65 * iris_depth)
            + 0.09 * fine * iris_depth
        )
        iris_lum += 0.30 * np.exp(-((r - iris_r * 0.46) / (iris_r * 0.055)) ** 2)
        iris_lum -= 0.34 * crypt
        iris_lum -= 0.30 * np.exp(-((r - pupil_r) / 0.055) ** 2)
        lum = np.where(in_iris, iris_lum, lum)

        ring = np.exp(-((r - iris_r * 0.945) / (iris_r * 0.075)) ** 2)
        lum -= 0.55 * ring * (r < iris_r * 1.10)
        lum = np.where((r > iris_r) & (r < iris_r * 1.18), lum * 0.80, lum)

        lum *= np.clip((r - pupil_r) * (1.0 / 0.030), 0.0, 1.0)

        hx = cx * 0.42 - 0.17
        hy = cy * 0.42 - 0.15
        hr = np.sqrt((gx - hx) ** 2 + (gy - hy) ** 2)
        lum += 1.15 * np.exp(-(hr * (1.0 / 0.085)) ** 2)
        hr2 = np.sqrt((gx - cx * 0.42 - 0.13) ** 2 + (gy - cy * 0.42 + 0.16) ** 2)
        lum += 0.35 * np.exp(-(hr2 * (1.0 / 0.07)) ** 2)
        bounce = np.sqrt((gx * 0.8) ** 2 + (gy - lid * 0.62) ** 2)
        lum += 0.16 * np.exp(-(bounce * (1.0 / 0.30)) ** 2)
        lum += 0.20 * np.exp(-((gy - lid * 0.90) / 0.035) ** 2) * self.safe

        # caruncle: the fleshy bump in the inner corner, with its own shadow
        car = np.exp(-(((gx - 1.26) / 0.15) ** 2) - ((gy / 0.17) ** 2))
        lum += 0.30 * car
        lum -= 0.16 * np.exp(-(((gx - 1.05) / 0.09) ** 2) - ((gy / 0.20) ** 2))

        # tear film pooling in both corners
        lum += 0.18 * np.exp(-(((gx - 1.38) / 0.18) ** 2) - ((gy - 0.10) / 0.07) ** 2)
        lum += 0.12 * np.exp(-(((gx + 1.36) / 0.16) ** 2) - ((gy - 0.06) / 0.06) ** 2)

        # outer corner falls into shadow
        lum -= 0.20 * np.exp(-(((gx + 1.30) / 0.22) ** 2))

        # waterline: wet rim along the lower lid, dark margin along the upper
        lum += 0.26 * np.exp(-((gy - lid * 0.84) / 0.045) ** 2) * self.safe
        lum -= 0.22 * np.exp(-((gy + lid * 0.88) / 0.040) ** 2) * self.safe

        # lid shadow inside the aperture
        lum *= 0.25 + 0.75 * np.clip((lid - np.abs(gy)) * (1.0 / 0.14), 0.0, 1.0)

        # ---------------- composite the eye into the face ----------------------
        face = self.face_base.copy()

        dist = np.abs(gy) - lid                    # >0 outside the aperture
        corner = np.clip(1.0 - (gx / 1.42) ** 2, 0.0, 1.0)

        # upper lid: a lit fold of skin sitting just above the opening
        upper = (gy < 0) & (dist > 0)
        face += 0.14 * np.exp(-((dist / 0.30) ** 2)) * upper * corner
        # crease of the lid fold
        face -= 0.12 * np.exp(-(((dist - 0.42) / 0.09) ** 2)) * upper * corner

        # lower lid: a thin bright rim and a soft bag beneath it
        lower = (gy > 0) & (dist > 0)
        face += 0.18 * np.exp(-((dist / 0.10) ** 2)) * lower * corner
        face -= 0.10 * np.exp(-(((dist - 0.34) / 0.12) ** 2)) * lower * corner

        # lashes: short dark strokes fanning out from the lid line
        # lashes clump together rather than sitting evenly spaced
        clump = 0.65 + 0.55 * (0.5 + 0.5 * np.sin(gx * 9.0 + self.noise2 * 2.0))
        lash_len = (0.34 + 0.16 * np.abs(gx)) * clump
        stroke = 0.5 + 0.5 * np.sin(gx * 115.0 + self.noise * 2.4)
        up_lash = upper & (dist < lash_len) & (stroke > 0.52) & (corner > 0.05)
        face = np.where(up_lash, face * (0.10 + 0.25 * (dist / lash_len)), face)
        lo_lash = lower & (dist < lash_len * 0.40) & (stroke > 0.70) & (corner > 0.05)
        face = np.where(lo_lash, face * 0.40, face)

        # dark lash line hugging the opening itself
        face -= 0.40 * np.exp(-((dist / 0.07) ** 2)) * (dist > 0) * corner

        # inner corner (caruncle) and outer corner shadow
        face -= 0.16 * np.exp(-(((gx - 1.42) / 0.22) ** 2) - ((gy / 0.30) ** 2))
        face -= 0.12 * np.exp(-(((gx + 1.42) / 0.26) ** 2) - ((gy / 0.30) ** 2))

        # crow's feet fanning out from the outer corner
        px = gx + 1.42
        for a in (-0.42, -0.08, 0.30):
            ca, sa = math.cos(a), math.sin(a)
            along = -(px * ca + gy * sa)
            perp = -px * sa + gy * ca
            crease = np.exp(-((perp / 0.045) ** 2))
            face -= 0.11 * crease * np.clip(along / 0.10, 0.0, 1.0) * np.clip(
                1.0 - along / 0.75, 0.0, 1.0
            )

        # the lid margin has thickness, and it varies along its length
        margin = np.exp(-((dist / 0.045) ** 2)) * (dist > 0) * corner
        face -= 0.18 * margin * (0.6 + 0.4 * np.sin(gx * 23.0 + self.noise * 3.0))

        lum = np.where(inside, lum, face)
        np.clip(lum, 0.0, 1.0, out=lum)

        # pick a material per cell, then a brightness level inside it
        mat = np.where(
            inside,
            np.where(r < iris_r * 1.12, MAT_IRIS, MAT_SCLERA),
            MAT_SKIN,
        ).astype(np.uint8)
        level = (lum * (NLEV - 1) + 0.5).astype(np.uint8)
        ci = (mat * NLEV + level).astype(np.uint8)
        codes = RAMP[(lum * (len(RAMP) - 1) + 0.5).astype(np.uint8)]
        speckle = in_iris & inside & (gnoise > 0.60) & (lum > 0.12)
        # a lighter dusting of letters across the sclera and the skin as well
        speckle |= (~in_iris) & (self.noise > 0.86) & (lum > 0.10)
        np.copyto(codes, self.glyphs, where=speckle)

        g = self.glitch_level(t)
        if g > 0.0:
            self.apply_glitch(codes, ci, g)
        return codes, ci

    # ----------------------------------------------------------------- glitch
    def glitch_level(self, t: float) -> float:
        """0 when calm, rising to 1 in the middle of a burst."""
        if t > self.next_glitch:
            self.glitch_start = t
            self.glitch_end = t + self.rng.uniform(*GLITCH_LEN)
            self.next_glitch = self.glitch_end + self.rng.uniform(*GLITCH_EVERY)
        if t > self.glitch_end:
            return 0.0
        span = max(self.glitch_end - self.glitch_start, 1e-4)
        return float(math.sin((t - self.glitch_start) / span * math.pi)) ** 0.5

    def apply_glitch(self, codes: np.ndarray, ci: np.ndarray, g: float) -> None:
        rng = self.rng
        bands = int(2 + 9 * g)
        for _ in range(bands):
            h = int(rng.integers(1, max(2, int(7 * g) + 2)))
            y0 = int(rng.integers(0, max(1, ROWS - h)))
            sl = slice(y0, y0 + h)

            # horizontal tear
            shift = int(rng.integers(-1, 2) * rng.integers(2, int(4 + 30 * g)))
            if shift:
                codes[sl] = np.roll(codes[sl], shift, axis=1)
                ci[sl] = np.roll(ci[sl], shift, axis=1)

            roll = rng.random()
            if roll < 0.34:
                # colour tear: the band jumps to another material's ramp
                ci[sl] = (ci[sl] + NLEV * int(rng.integers(1, 3))) % NCOL
            elif roll < 0.62:
                # brightness blowout inside the band
                lv = ci[sl] % NLEV
                mt = ci[sl] - lv
                ci[sl] = mt + np.minimum(
                    lv.astype(np.int16) + int(6 + 14 * g), NLEV - 1
                ).astype(np.uint8)

            # character corruption
            if rng.random() < 0.55:
                noise = rng.random((h, COLS)) < (0.12 + 0.45 * g)
                junk = GLYPH_NOISE[rng.integers(0, len(GLYPH_NOISE), (h, COLS))]
                np.copyto(codes[sl], junk, where=noise)

        # occasional whole-frame dropout line
        if rng.random() < 0.4 * g:
            y0 = int(rng.integers(0, ROWS))
            codes[y0] = GLYPH_NOISE[rng.integers(0, len(GLYPH_NOISE), COLS)]
            ci[y0] = (ci[y0] + NLEV) % NCOL

    # ------------------------------------------------- fast path: image blit
    def draw_image(self, codes: np.ndarray, ci: np.ndarray) -> None:
        gh, gw = self.gh, self.gw
        tile = self.tiles[self.lut[codes], ci]
        rgb = tile.transpose(0, 2, 1, 3, 4).reshape(ROWS * gh, COLS * gw, 3)
        img = Image.fromarray(rgb, "RGB")
        if self.photo is None:
            self.photo = ImageTk.PhotoImage(img)
            self.canvas.itemconfig(self.item, image=self.photo)
        else:
            self.photo.paste(img)

    # ------------------------------------------------- slow path: text widget
    def draw_text(self, codes: np.ndarray, ci: np.ndarray) -> None:
        body = b"\n".join(row.tobytes() for row in codes).decode("latin-1")
        txt = self.text
        txt.configure(state="normal")
        txt.delete("1.0", "end")
        txt.insert("1.0", body)

        change = np.empty((ROWS, COLS), dtype=bool)
        change[:, 0] = True
        np.not_equal(ci[:, 1:], ci[:, :-1], out=change[:, 1:])
        rows, starts = np.nonzero(change)
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = COLS
        ends[:-1][rows[:-1] != rows[1:]] = COLS
        vals = ci[rows, starts]

        buckets = [[] for _ in range(NCOL)]
        for row, s, e, v in zip(
            rows.tolist(), starts.tolist(), ends.tolist(), vals.tolist()
        ):
            if v:
                buckets[v] += [f"{row + 1}.{s}", f"{row + 1}.{e}"]
        for tag, idx in zip(self.tags, buckets):
            if idx:
                txt.tag_add(tag, *idx)
        txt.configure(state="disabled")

    # -------------------------------------------------------------------- loop
    def tick(self) -> None:
        t0 = time.perf_counter()
        codes, ci = self.frame(t0 - self.start)
        if HAVE_PIL:
            self.draw_image(codes, ci)
        else:
            self.draw_text(codes, ci)

        self.frames += 1
        now = time.perf_counter()
        if now - self.fps_t0 >= 1.0:
            self.root.title(f"Eye - Teal   {self.frames / (now - self.fps_t0):.0f} fps")
            self.frames = 0
            self.fps_t0 = now

        delay = int(1000.0 / FPS - (now - t0) * 1000.0)
        self.root.after(max(1, delay), self.tick)


def main() -> None:
    if not HAVE_PIL:
        print("Pillow not found - running the slow fallback renderer.")
        print("For the fast one:  pip3 install pillow")
    root = tk.Tk()
    AsciiEye(root)
    root.mainloop()


if __name__ == "__main__":
    main()
