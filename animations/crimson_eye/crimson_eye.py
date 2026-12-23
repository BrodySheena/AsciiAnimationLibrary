"""Crimson Eye - an ASCII-rendered eye that follows the palm of a hand in a mirrored webcam view."""

import argparse
import math
import random
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    sys.exit("mediapipe is not installed.  pip install mediapipe opencv-python numpy")


# ----------------------------------------------------------------------------- ascii atlas

RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"


def build_atlas(cw, ch):
    """One antialiased grayscale tile per glyph, sorted dark -> dense."""
    tiles = []
    big_w, big_h = cw * 4, ch * 4
    scale = (big_h * 0.72) / 30.0
    for c in RAMP:
        big = np.zeros((big_h, big_w), np.uint8)
        if c.strip():
            (tw, th), _ = cv2.getTextSize(c, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            ox = max((big_w - tw) // 2, 0)
            oy = (big_h + th) // 2
            cv2.putText(big, c, (ox, oy), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 2, cv2.LINE_AA)
        tiles.append(cv2.resize(big, (cw, ch), interpolation=cv2.INTER_AREA))
    atlas = np.stack(tiles).astype(np.float32) / 255.0
    means = atlas.reshape(len(atlas), -1).mean(1)
    atlas = atlas[np.argsort(means)]
    gain = 0.98 / float(np.sort(means)[-1] + 1e-6)
    return np.clip(atlas * gain, 0.0, 1.0)


def render_ascii(atlas, lum, color):
    """lum (R,C) 0..1 picks the glyph; color (R,C,3) BGR 0..1 tints it."""
    n = atlas.shape[0]
    idx = np.clip((lum * (n - 1) + 0.5).astype(np.int32), 0, n - 1)
    tiles = atlas[idx]                                   # (R, C, ch, cw)
    out = tiles[..., None] * color[:, :, None, None, :]  # (R, C, ch, cw, 3)
    r, c, ch, cw, _ = out.shape
    out = out.transpose(0, 2, 1, 3, 4).reshape(r * ch, c * cw, 3)
    out = out + 0.42 * cv2.GaussianBlur(out, (0, 0), 1.3)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ----------------------------------------------------------------------------- the eye

CREAM = np.array([0.82, 0.91, 0.99], np.float32)   # BGR, warm bone white
SCLERA = np.array([0.78, 0.88, 0.97], np.float32)
CRIMSON = np.array([0.14, 0.17, 1.00], np.float32)
DEEP_RED = np.array([0.05, 0.05, 0.62], np.float32)
BG_RED = np.array([0.12, 0.14, 0.95], np.float32)
BG_PALE = np.array([0.88, 0.90, 0.94], np.float32)


class EyeField:
    """Builds the per-cell luminance / colour field of the eye each frame."""

    EYE_W = 1.00      # half width of the eye, in world units
    LID_UP = 0.52     # half height of the upper lid arc
    LID_DN = 0.44
    IRIS_R = 0.55
    PUPIL_R = 0.215

    def __init__(self, rows, cols, cw, ch):
        self.rows, self.cols = rows, cols
        xr = 1.14
        yr = xr * (rows * ch) / float(cols * cw)
        x = np.linspace(-xr, xr, cols, dtype=np.float32)
        y = np.linspace(-yr, yr, rows, dtype=np.float32)
        self.X, self.Y = np.meshgrid(x, y)

        rng = np.random.default_rng(11)
        self.freq = np.array([6, 8, 9, 11, 12, 14, 15, 17, 18, 20, 21, 23, 25, 27], np.float32)
        self.phase = rng.uniform(0, 2 * np.pi, self.freq.size).astype(np.float32)
        self.amp = rng.uniform(0.30, 1.00, self.freq.size).astype(np.float32)
        self.amp_sum = float(self.amp.sum())

        self.grain = rng.random((rows, cols)).astype(np.float32)
        self.bg_n = rng.random((rows, cols)).astype(np.float32)
        self.bg_on = (rng.random((rows, cols)) < 0.16).astype(np.float32)
        self.bg_hue = rng.random((rows, cols)).astype(np.float32)
        self.bg_ph = rng.uniform(0, 2 * np.pi, (rows, cols)).astype(np.float32)

        # the soft bright drift of glyphs along the lower left of the frame
        cluster = np.exp(-(((self.X + 0.80) / 0.62) ** 2 + ((self.Y - 0.72) / 0.26) ** 2))
        self.bg_bias = (cluster * 0.22).astype(np.float32)

    def compute(self, t, gx, gy, blink, pupil_scale=1.0, iris_scale=1.0):
        X, Y = self.X, self.Y
        lid_up = self.LID_UP * blink
        lid_dn = self.LID_DN * blink

        k = np.clip(1.0 - (X / self.EYE_W) ** 2, 0.0, 1.0)
        top = -lid_up * np.power(k, 0.55)
        bot = lid_dn * np.power(k, 0.80)
        inside = (Y > top) & (Y < bot) & (np.abs(X) < self.EYE_W)

        # ---- iris / pupil
        cx, cy = gx * 0.44, gy * 0.23
        dx, dy = X - cx, Y - cy
        d = np.sqrt(dx * dx + dy * dy)
        ang = np.arctan2(dy, dx)

        s = np.zeros_like(d)
        drift = 0.05 * math.sin(t * 0.55)
        for f, p, a in zip(self.freq, self.phase, self.amp):
            s += a * np.sin(f * ang + p + drift)
        s = 0.5 + 0.5 * (s / self.amp_sum)
        s = smoothstep(0.46, 0.72, s)

        R = self.IRIS_R * iris_scale
        rp = min(self.PUPIL_R * pupil_scale, 0.62 * R) * (1.0
                             + 0.10 * np.sin(3 * ang + 0.55 * t)
                             + 0.06 * np.sin(5 * ang - 0.40 * t)
                             + 0.05 * np.sin(7 * ang + 1.20 * t))

        spoke_in = np.clip((d - rp * 1.00) / 0.11, 0.0, 1.0)
        spoke_out = np.clip((R - d) / 0.18, 0.0, 1.0)
        redness = np.clip(s * spoke_in * spoke_out * 1.90, 0.0, 1.0)

        # collarette: the hot ring of red right around the pupil
        collar = np.exp(-(((d - rp * 1.35) / 0.085) ** 2))
        redness = np.clip(redness + collar * 0.90, 0.0, 1.0)

        iris_lum = 1.00 - 0.10 * redness
        iris_lum *= 1.0 - 0.22 * smoothstep(R * 0.55, R, d)          # darker toward limbus
        limbal = np.exp(-(((d - R) / 0.040) ** 2))
        iris_lum *= 1.0 - 0.93 * limbal
        iris_col = CREAM * (1.0 - redness)[..., None] + CRIMSON * redness[..., None]
        iris_col = iris_col * (1.0 - 0.45 * limbal)[..., None] + DEEP_RED * (0.45 * limbal)[..., None]

        pupil = 1.0 - smoothstep(rp - 0.018, rp + 0.008, d)
        iris_lum = iris_lum * (1.0 - pupil) + 0.020 * pupil

        in_iris = d < (R + 0.02)

        # ---- sclera
        scl_lum = np.full_like(d, 1.00)
        scl_lum *= 1.0 - 0.55 * smoothstep(0.55, 1.02, np.abs(X))     # corner vignette
        scl_lum *= 1.0 - 0.42 * np.power(np.clip(1.0 - (Y - top) / 0.30, 0.0, 1.0), 1.4)
        scl_lum *= 1.0 - 0.26 * np.clip(1.0 - (bot - Y) / 0.18, 0.0, 1.0)

        lum = np.where(in_iris, iris_lum, scl_lum)
        col = np.where(in_iris[..., None], iris_col, SCLERA)

        # lash line hugging both lids
        rim = np.minimum(Y - top, bot - Y)
        edge = np.clip(1.0 - rim / 0.040, 0.0, 1.0)
        lum *= 1.0 - 0.95 * edge

        lum *= 0.90 + 0.18 * self.grain                                # glyph grain
        lum = np.power(np.clip(lum, 0.0, 1.0), 0.70)
        lum = np.where(inside, lum, 0.0)
        col = np.where(inside[..., None], col, BG_PALE)

        # ---- background field of loose glyphs
        flick = 0.5 + 0.5 * np.sin(t * 2.3 + self.bg_ph)
        n = self.bg_n + self.bg_bias
        bg_lum = self.bg_on * (0.06 + 0.34 * np.power(np.clip(n, 0, 1), 2.6)) * (0.35 + 0.65 * flick)
        bg_lum += (n > 0.985) * 0.30 * flick
        bg_lum = np.clip(bg_lum, 0.0, 0.46)
        bg_col = np.where((self.bg_hue < 0.52)[..., None], BG_RED, BG_PALE)

        # ---- anatomy around the lids: brow ridge, crease, under-eye fold, lashes
        span = np.clip(1.0 - np.abs(X) / 1.05, 0.0, 1.0)
        brow = np.exp(-(((Y - (top - 0.175 - 0.055 * k)) / 0.034) ** 2)) * np.power(span, 0.7)
        crease = np.exp(-(((Y - (top - 0.080)) / 0.024) ** 2)) * np.power(span, 1.2)
        fold = np.exp(-(((Y - (bot + 0.075)) / 0.030) ** 2)) * np.power(span, 1.4)
        tear = np.exp(-((((np.abs(X) - 0.97) / 0.075) ** 2 + (Y / 0.085) ** 2)))

        comb = 0.5 + 0.5 * np.sin(X * 78.0)
        reach = 0.048 * np.power(span, 0.5)
        above = np.clip(1.0 - (top - Y) / np.maximum(reach, 1e-6), 0.0, 1.0) * (Y < top)
        lashes = above * np.power(comb, 4.0)

        # ---- slow glyph aura rippling outward from the eye
        er = np.sqrt((X / 1.30) ** 2 + (Y / 0.78) ** 2)
        ea = np.arctan2(Y / 0.78, X / 1.30)
        aura = 0.5 + 0.5 * np.sin(er * 15.0 - t * 0.9 + 1.5 * np.sin(ea * 3.0 + 0.4 * t))
        aura = np.power(aura, 7.0) * np.clip((er - 1.02) / 0.40, 0.0, 1.0)
        aura *= np.clip((2.45 - er) / 1.10, 0.0, 1.0)

        pale_d = np.clip(brow * 0.26 + crease * 0.30 + fold * 0.22 + lashes * 0.30, 0.0, 0.62)
        red_d = np.clip(aura * 0.26 + tear * 0.40, 0.0, 0.62)
        bg_col = np.where((red_d > pale_d)[..., None], BG_RED,
                          np.where((pale_d > 0.02)[..., None], BG_PALE, bg_col))
        bg_lum = np.clip(bg_lum + pale_d + red_d, 0.0, 0.70)

        lum = np.where(inside, lum, bg_lum)
        col = np.where(inside[..., None], col, bg_col)
        return np.clip(lum, 0.0, 1.0), col.astype(np.float32)


# ----------------------------------------------------------------------------- hand tracking

PALM = [0, 1, 2, 5, 9, 13, 17]
TIPS = [4, 8, 12, 16, 20]
BOX = (0.20, 0.10, 0.80, 0.88)   # left, top, right, bottom of the tracking box
SPREAD_CLOSED = 1.20             # mean fingertip reach of scrunched fingers
SPREAD_OPEN = 2.05               # ... of a fully spread hand
HAND_NEAR = 0.62                 # bounding-box diagonal of a hand close to the lens
HAND_FAR = 0.16                  # ... of a small or distant hand


class HandTracker(threading.Thread):
    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap = cap
        self.lock = threading.Lock()
        self.running = True
        self.frame = None
        self.palm = None
        self.bbox = None
        self.points = None
        self.spread = None
        self.metrics = None
        self.landmarks = 0
        self.fps = 0.0
        self.model_ms = 0.0
        self.error = None

    def run(self):
        cap = self.cap
        hands = mp.solutions.hands.Hands(
            max_num_hands=1, model_complexity=1,
            min_detection_confidence=0.6, min_tracking_confidence=0.6)
        times = deque(maxlen=30)
        while self.running:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            frame = cv2.flip(frame, 1)
            t0 = time.perf_counter()
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ms = (time.perf_counter() - t0) * 1000.0
            times.append(time.perf_counter())

            palm = bbox = points = spread = metrics = None
            nlm = 0
            if res.multi_hand_landmarks:
                lm = res.multi_hand_landmarks[0].landmark
                nlm = len(lm)
                pts = np.array([[lm[i].x, lm[i].y] for i in PALM], np.float32)
                palm = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
                allp = np.array([[p.x, p.y] for p in lm], np.float32)
                points = allp
                bbox = (float(allp[:, 0].min()), float(allp[:, 1].min()),
                        float(allp[:, 0].max()), float(allp[:, 1].max()))
                ref = float(np.linalg.norm(allp[0] - allp[9])) + 1e-6
                reach = np.linalg.norm(allp[TIPS] - np.array(palm, np.float32), axis=1)
                spread = float(reach.mean() / ref)
                ext = np.linalg.norm(allp[[8, 12, 16, 20]] - allp[0], axis=1) / ref
                metrics = {"fingers": int((ext > 1.55).sum()),
                           "pinch": float(np.linalg.norm(allp[4] - allp[8]) / ref),
                           "curl": float(np.clip(1.0 - (spread - 1.0) / 1.25, 0.0, 1.0))}
            fps = 0.0
            if len(times) > 1:
                span = times[-1] - times[0]
                if span > 0:
                    fps = (len(times) - 1) / span
            with self.lock:
                self.frame = frame
                self.palm = palm
                self.bbox = bbox
                self.points = points
                self.spread = spread
                self.metrics = metrics
                self.landmarks = nlm
                self.fps = fps
                self.model_ms = ms
        cap.release()
        hands.close()

    def snapshot(self):
        with self.lock:
            frame = None if self.frame is None else self.frame.copy()
            return (frame, self.palm, self.bbox, self.points, self.spread, self.metrics,
                    self.landmarks, self.fps, self.model_ms, self.error)


# ----------------------------------------------------------------------------- side panel

PANEL_BG = (12, 11, 13)
LABEL = (150, 150, 156)
VALUE = (216, 216, 222)
TITLE = (205, 205, 212)
ACCENT = (70, 70, 235)


def put_spaced(img, text, org, scale, color, spacing=3, thick=1):
    x, y = org
    for c in text:
        cv2.putText(img, c, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        (w, _), _ = cv2.getTextSize(c if c != " " else "n", cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        x += w + spacing
    return x


def draw_panel(w, h, frame, palm, bbox, points, spread, metrics, nlm, fps, ms,
               status, gaze, drive, hand_size, error):
    panel = np.zeros((h, w, 3), np.uint8)
    panel[:] = PANEL_BG
    cv2.line(panel, (0, 0), (0, h), (44, 42, 48), 1)

    put_spaced(panel, "HAND SIGNAL", (30, 70), 0.78, TITLE, spacing=6, thick=2)

    px0, px1 = 30, w - 30
    pw = px1 - px0
    py0 = 92
    ph = int(pw * 0.5625)
    cv2.rectangle(panel, (px0, py0), (px1, py0 + ph), (26, 25, 29), -1)

    if error:
        cv2.putText(panel, error, (px0 + 10, py0 + ph // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (120, 120, 200), 1, cv2.LINE_AA)
    elif frame is not None:
        view = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        view = cv2.addWeighted(gray, 0.78, view, 0.22, 0)
        view = cv2.convertScaleAbs(view, alpha=1.12, beta=-8)
        panel[py0:py0 + ph, px0:px1] = view

        bx0 = px0 + int(BOX[0] * pw)
        by0 = py0 + int(BOX[1] * ph)
        bx1 = px0 + int(BOX[2] * pw)
        by1 = py0 + int(BOX[3] * ph)
        cv2.rectangle(panel, (bx0, by0), (bx1, by1), (196, 196, 200), 1, cv2.LINE_AA)

        if points is not None:
            px = (px0 + points[:, 0] * pw).astype(int)
            py = (py0 + points[:, 1] * ph).astype(int)
            for a, b in mp.solutions.hands.HAND_CONNECTIONS:
                cv2.line(panel, (px[a], py[a]), (px[b], py[b]), (120, 120, 240), 1, cv2.LINE_AA)
            for i in range(len(px)):
                r = 4 if i in TIPS else 2
                cv2.circle(panel, (px[i], py[i]), r, (225, 225, 235), -1, cv2.LINE_AA)
        if bbox is not None:
            hx0 = px0 + int(bbox[0] * pw)
            hy0 = py0 + int(bbox[1] * ph)
            hx1 = px0 + int(bbox[2] * pw)
            hy1 = py0 + int(bbox[3] * ph)
            cv2.rectangle(panel, (hx0, hy0), (hx1, hy1), (90, 90, 235), 1, cv2.LINE_AA)
        if palm is not None:
            cv2.circle(panel, (px0 + int(palm[0] * pw), py0 + int(palm[1] * ph)),
                       4, (120, 120, 245), -1, cv2.LINE_AA)

    y = py0 + ph + 34
    cv2.circle(panel, (px0 + 6, y - 5), 5, ACCENT, -1, cv2.LINE_AA)
    put_spaced(panel, status, (px0 + 20, y), 0.48, VALUE, spacing=2)

    y += 20
    cv2.line(panel, (px0, y), (px1, y), (52, 50, 56), 1)

    rows = [
        ("Palm X, Y", "--" if palm is None else "%d%%, %d%%" % (palm[0] * 100, palm[1] * 100)),
        ("Gaze target X, Y", "%+0.2f, %+0.2f" % gaze),
        ("Finger spread", "--" if spread is None else "%0.2f" % spread),
        ("Fingers extended", "--" if metrics is None else "%d of 4" % metrics["fingers"]),
        ("Thumb-index pinch", "--" if metrics is None else "%0.2f" % metrics["pinch"]),
        ("Curl", "--" if metrics is None else "%d%%" % (metrics["curl"] * 100)),
        ("Hand size", "--" if hand_size is None else "%0.2f" % hand_size),
        ("Pupil / iris", "%d%%" % (drive * 100)),
        ("Landmarks", str(nlm)),
        ("Tracking rate", "%0.1f fps" % fps),
        ("Model time", "%0.1f ms" % ms),
    ]
    y += 34
    for label, value in rows:
        put_spaced(panel, label, (px0, y), 0.50, LABEL, spacing=1)
        put_spaced(panel, value, (px0 + 300, y), 0.50, VALUE, spacing=1)
        y += 32
    return panel


# ----------------------------------------------------------------------------- main

def builtin_camera_index():
    """Index of the Mac's own camera, skipping Continuity Camera (iPhone/iPad)."""
    try:
        import AVFoundation as AVF
    except Exception:
        return 0, []
    try:
        devices = AVF.AVCaptureDevice.devicesWithMediaType_(AVF.AVMediaTypeVideo)
        names = [str(d.localizedName()) for d in devices]
    except Exception:
        return 0, []
    if not names:
        return 0, []
    skip = ("iphone", "ipad", "desk view", "continuity")
    for i, n in enumerate(names):
        low = n.lower()
        if ("facetime" in low or "built-in" in low) and not any(k in low for k in skip):
            return i, names
    for i, n in enumerate(names):
        if not any(k in n.lower() for k in skip):
            return i, names
    return 0, names


def main():
    ap = argparse.ArgumentParser(description="ASCII crimson eye that tracks your palm.")
    ap.add_argument("--camera", type=int, default=None,
                    help="camera index; omitted, the built-in Mac camera is chosen")
    ap.add_argument("--cols", type=int, default=200)
    ap.add_argument("--rows", type=int, default=92)
    ap.add_argument("--cell", type=int, nargs=2, default=(7, 12), metavar=("W", "H"))
    ap.add_argument("--window-width", type=int, default=1800)
    args = ap.parse_args()

    cw, ch = args.cell
    atlas = build_atlas(cw, ch)
    eye = EyeField(args.rows, args.cols, cw, ch)

    def open_camera(index, width=None, height=None, tries=30):
        cap = cv2.VideoCapture(index)
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(tries):
            if cap.isOpened() and cap.read()[0]:
                return cap
            time.sleep(0.2)
        cap.release()
        return None

    index = args.camera
    if index is None:
        index, names = builtin_camera_index()
        if names:
            print("Cameras: " + ", ".join("%d=%s" % (i, n) for i, n in enumerate(names)))
        print("Using camera %d." % index)
    cap = open_camera(index, 1280, 720)
    if cap is None:
        print("1280x720 not available, falling back to the camera's default mode.")
        cap = open_camera(index, tries=20)
    if cap is None:
        sys.exit("Camera %d would not open. Close anything else using the webcam, and "
                 "allow camera access for Terminal in System Settings > Privacy & "
                 "Security > Camera, then run this again." % index)
    print("Camera ready at %dx%d." % (cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                                      cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    tracker = HandTracker(cap)
    tracker.start()

    eye_w, eye_h = args.cols * cw, args.rows * ch
    panel_w = 800

    win = "Hand Signal"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    scale = args.window_width / float(eye_w + panel_w)
    cv2.resizeWindow(win, args.window_width, int((eye_h) * scale))

    gx = gy = 0.0
    drive = 0.5
    blink_at = time.time() + random.uniform(3.0, 6.0)
    blink_t = -1.0
    start = time.time()

    while True:
        now = time.time()
        t = now - start
        (frame, palm, bbox, points, spread, metrics,
         nlm, fps, ms, error) = tracker.snapshot()

        if palm is not None:
            in_box = BOX[0] <= palm[0] <= BOX[2] and BOX[1] <= palm[1] <= BOX[3]
            status = "Tracking palm" if in_box else "Move palm into box"
            tx = (palm[0] - 0.5) * 2.6
            ty = (palm[1] - 0.5) * 2.6
        else:
            status = "Camera unavailable" if error else "Waiting for hand"
            tx = ty = 0.0

        tx = max(-1.0, min(1.0, tx))
        ty = max(-1.0, min(1.0, ty))
        gx += (tx - gx) * 0.24
        gy += (ty - gy) * 0.24

        if spread is not None:
            t_open = (spread - SPREAD_CLOSED) / (SPREAD_OPEN - SPREAD_CLOSED)
            t_open = max(0.0, min(1.0, t_open))
        else:
            t_open = 0.5

        if bbox is not None:
            hand_size = math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])
            t_size = (hand_size - HAND_FAR) / (HAND_NEAR - HAND_FAR)
            t_size = max(0.0, min(1.0, t_size))
        else:
            hand_size = None
            t_size = 0.5

        target = 0.58 * t_size + 0.42 * t_open
        drive += (target - drive) * 0.30
        pupil_scale = 0.34 + 1.06 * drive
        iris_scale = 0.66 + 0.48 * drive

        if blink_t < 0 and now > blink_at:
            blink_t = now
        blink = 1.0
        if blink_t > 0:
            u = (now - blink_t) / 0.17
            if u >= 1.0:
                blink_t = -1.0
                blink_at = now + random.uniform(3.0, 7.0)
            else:
                blink = 1.0 - 0.94 * math.sin(u * math.pi)

        lum, col = eye.compute(t, gx, gy, blink, pupil_scale, iris_scale)
        eye_img = render_ascii(atlas, lum, col)
        panel = draw_panel(panel_w, eye_h, frame, palm, bbox, points, spread, metrics,
                           nlm, fps, ms, status, (gx, gy), drive, hand_size, error)

        cv2.imshow(win, np.hstack([eye_img, panel]))
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    tracker.running = False
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
