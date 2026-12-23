#!/usr/bin/env python3
"""ASCII Scorpion - a scorpion made of text that chases your mouse in the terminal.

Run:   python3 ascii_scorpion.py
Quit:  q  or  Ctrl+C
Works in macOS Terminal, iTerm2 and the VS Code terminal (they report mouse movement).
"""
import math, os, re, select, sys, termios, time, tty

# ---------- settings ----------
SIZE = 1.6          # overall scorpion size
MAX_SPEED = 70.0    # columns per second
ACCEL = 7.0         # how quickly it speeds up and slows down
TURN = 4.5          # how sharply it can turn
FPS = 30

SHELL, BELLY = 5, 9
COUNT = SHELL + BELLY
TAIL = 6
GAP = 1.5 * SIZE
TAIL_GAP = 3.2 * SIZE
REACH = 12 * SIZE   # the pincers close around the mouse at this distance

# brightness levels -> terminal colors
COLORS = {1: "\033[38;5;240m", 2: "\033[38;5;246m", 3: "\033[38;5;252m", 4: "\033[1;97m"}
RESET = "\033[0m"

# World units: 1 unit = 1 column = half a row, so shapes aren't squashed.


def clamp(v, a, b):
    return a if v < a else b if v > b else v


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def at(n, f, s):
    """Point relative to a segment: f forward, s sideways."""
    c, k = math.cos(n["a"]), math.sin(n["a"])
    return (n["x"] + c * f - k * s, n["y"] + k * f + c * s)


def dir_char(dx, dy):
    ang = math.degrees(math.atan2(-dy / 2, dx)) % 180
    if ang < 22.5 or ang >= 157.5:
        return "-"
    if ang < 67.5:
        return "/"
    if ang < 112.5:
        return "|"
    return "\\"


# ---------- text canvas ----------
class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ch = [[" "] * w for _ in range(h)]
        self.lv = [[0] * w for _ in range(h)]

    def put(self, x, y, c, lv):
        col, row = int(round(x)), int(round(y / 2))
        if 0 <= col < self.w and 0 <= row < self.h and lv >= self.lv[row][col]:
            self.ch[row][col] = c
            self.lv[row][col] = lv

    def line(self, a, b, lv=3, c=None):
        (x1, y1), (x2, y2) = a, b
        c = c or dir_char(x2 - x1, y2 - y1)
        n = int(max(abs(x2 - x1), abs(y2 - y1) / 2) * 1.6) + 1
        for i in range(n + 1):
            t = i / n
            self.put(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, c, lv)

    def ring(self, cx, cy, r, lv=3):
        steps = max(10, int(r * 9))
        for i in range(steps):
            a = i / steps * math.tau
            self.put(cx + math.cos(a) * r, cy + math.sin(a) * r,
                     dir_char(-math.sin(a), math.cos(a)), lv)

    def render(self):
        out, cur = [], None
        for r in range(self.h):
            out.append("\033[%d;1H" % (r + 1))
            for c in range(self.w):
                ch, lv = self.ch[r][c], self.lv[r][c]
                if ch != " " and lv != cur:
                    out.append(COLORS[lv])
                    cur = lv
                out.append(ch)
        return "".join(out) + RESET


# ---------- the scorpion ----------
class Scorpion:
    def __init__(self, w, h):
        self.heading = 0.0
        self.speed = 0.0
        self.clock = 0.0
        self.curl = 0.5
        self.curl_side = 1.0
        self.grab = 0.0
        self.body = [{"x": w / 2 - i * GAP, "y": h / 2, "a": 0.0} for i in range(COUNT)]
        self.tail = [{"x": 0.0, "y": 0.0, "a": 0.0} for _ in range(TAIL)]
        self.legs = []
        spec = zip([0.75, 1.2, 1.75, 2.3], [10, 11, 12, 13.5], [6.5, 7, 7.5, 8.5], [7, 7.5, 8, 9])
        for k, (angle, reach, up, low) in enumerate(spec):
            for side in (-1, 1):
                leg = {"node": k + 1, "angle": angle, "side": side, "knee": -1 if k < 2 else 1,
                       "group": (k + (1 if side > 0 else 0)) % 2,
                       "reach": reach * SIZE, "upper": up * SIZE, "lower": low * SIZE,
                       "t": 1.0, "fx": 0.0, "fy": 0.0}
                leg["x"], leg["y"] = self.rest(leg, (1.5 if leg["group"] else -1.5) * SIZE)
                self.legs.append(leg)
        self.hands = [{"side": s, "x": w / 2, "y": h / 2} for s in (-1, 1)]

    @staticmethod
    def half_width(i):
        if i < SHELL:
            return (2.0 + 1.2 * math.sqrt(i / (SHELL - 1))) * SIZE
        t = (i - SHELL) / (BELLY - 1)
        return (3.2 + 0.6 * math.sin(math.pi * t) - 1.7 * t * t) * SIZE

    def hip(self, leg):
        n = self.body[leg["node"]]
        x, y = at(n, 0, leg["side"] * self.half_width(leg["node"]) * 0.8)
        return x, y, n["a"]

    def rest(self, leg, lead):
        x, y, a = self.hip(leg)
        b = a + leg["side"] * leg["angle"]
        return (x + math.cos(b) * leg["reach"] + math.cos(a) * lead,
                y + math.sin(b) * leg["reach"] + math.sin(a) * lead)

    def update(self, dt, tx, ty):
        self.clock += dt
        head = self.body[0]
        dx, dy = tx - head["x"], ty - head["y"]
        dist = math.hypot(dx, dy)
        off = wrap(math.atan2(dy, dx) - self.heading) if dist > 1 else 0.0

        want = clamp((dist - REACH) * 6, -20, MAX_SPEED)   # backs up if the mouse is too close
        if want > 0:
            want *= max(0.0, math.cos(off))
        self.speed += (want - self.speed) * min(1, ACCEL * dt)
        turn = clamp(off * 6, -TURN, TURN)
        self.heading += turn * dt
        head["x"] += math.cos(self.heading) * self.speed * dt
        head["y"] += math.sin(self.heading) * self.speed * dt
        head["a"] = self.heading

        for i in range(1, COUNT):
            p, n = self.body[i - 1], self.body[i]
            bend = 0.02 if i < SHELL else 0.11
            raw = math.atan2(p["y"] - n["y"], p["x"] - n["x"])
            n["a"] = p["a"] + clamp(wrap(raw - p["a"]), -bend, bend)
            n["x"] = p["x"] - math.cos(n["a"]) * GAP
            n["y"] = p["y"] - math.sin(n["a"]) * GAP

        # tail: coils up when still, streams out when running
        target_side = math.copysign(1, turn) if abs(turn) > 1.5 else math.copysign(1, self.curl_side)
        self.curl_side += (target_side - self.curl_side) * min(1, 3 * dt)
        want_curl = 0.56 - 0.36 * clamp(abs(self.speed) / MAX_SPEED, 0, 1)
        self.curl += (want_curl - self.curl) * min(1, 4 * dt)
        prev = self.body[-1]
        for i, n in enumerate(self.tail):
            goal = prev["a"] + self.curl_side * self.curl + math.sin(self.clock * 2.2 - i * 0.7) * 0.05
            n["a"] += wrap(goal - n["a"]) * min(1, (16 - i) * dt)
            gap = TAIL_GAP if i else TAIL_GAP * 0.8
            n["x"] = prev["x"] - math.cos(n["a"]) * gap
            n["y"] = prev["y"] - math.sin(n["a"]) * gap
            prev = n

        # pincers: spread while chasing, close in and snap at the mouse
        near = clamp(1 - (abs(dist - REACH) - 1.5) / 9, 0, 1) * max(0.0, math.cos(off))
        self.grab += (near - self.grab) * min(1, 8 * dt)
        for h in self.hands:
            gx, gy = at(head, (8 - 0.4 * self.grab) * SIZE, h["side"] * (7 - 2.8 * self.grab) * SIZE)
            h["x"] += (gx - h["x"]) * min(1, 22 * dt)
            h["y"] += (gy - h["y"]) * min(1, 22 * dt)

        # feet stay planted until the body has moved too far past them
        busy = [0, 0]
        for l in self.legs:
            if l["t"] < 1:
                busy[l["group"]] += 1
        step_time = clamp(0.2 - abs(self.speed) / 600, 0.08, 0.2)
        for l in self.legs:
            if l["t"] >= 1:
                rx, ry = self.rest(l, 0)
                hx, hy, _ = self.hip(l)
                drift = math.hypot(rx - l["x"], ry - l["y"])
                stretch = math.hypot(hx - l["x"], hy - l["y"])
                if stretch > (l["upper"] + l["lower"]) * 0.98 or (drift > 3.5 * SIZE and not busy[1 - l["group"]]):
                    l["fx"], l["fy"], l["t"] = l["x"], l["y"], 0.0
                    busy[l["group"]] += 1
            if l["t"] < 1:
                l["t"] = min(1.0, l["t"] + dt / step_time)
                gx, gy = self.rest(l, clamp(self.speed * 0.07, -2.5 * SIZE, 3 * SIZE))
                e = l["t"] * l["t"] * (3 - 2 * l["t"])
                l["x"] = l["fx"] + (gx - l["fx"]) * e
                l["y"] = l["fy"] + (gy - l["fy"]) * e

    # ---------- drawing ----------
    @staticmethod
    def limb(x, y, tx, ty, upper, lower, flip):
        a = math.atan2(ty - y, tx - x)
        d = clamp(math.hypot(tx - x, ty - y), abs(upper - lower) + 0.5, (upper + lower) * 0.995)
        b = math.acos(clamp((upper * upper + d * d - lower * lower) / (2 * upper * d), -1, 1))
        return ((x + math.cos(a + b * flip) * upper, y + math.sin(a + b * flip) * upper),
                (x + math.cos(a) * d, y + math.sin(a) * d))

    def draw(self, cv):
        # legs
        for l in self.legs:
            hx, hy, _ = self.hip(l)
            knee, foot = self.limb(hx, hy, l["x"], l["y"], l["upper"], l["lower"], l["side"] * l["knee"])
            cv.line((hx, hy), knee, 2)
            cv.line(knee, foot, 2)
            cv.put(*knee, "o", 2)
            cv.put(*foot, "^" if foot[1] < knee[1] else "v", 3)

        # pincers
        head = self.body[0]
        snap = max(0.0, math.sin(self.clock * 7)) * self.grab
        for h in self.hands:
            sx, sy = at(head, -0.5 * SIZE, h["side"] * 1.8 * SIZE)
            elbow, hand = self.limb(sx, sy, h["x"], h["y"], 5 * SIZE, 5 * SIZE, h["side"])
            cv.line((sx, sy), elbow, 3)
            cv.line(elbow, hand, 3)
            cv.put(*elbow, "O", 3)
            a = self.heading - h["side"] * (0.15 + 0.4 * self.grab)
            palm = (hand[0] + math.cos(a) * 2.2 * SIZE, hand[1] + math.sin(a) * 2.2 * SIZE)
            cv.ring(hand[0] + math.cos(a) * 1.1 * SIZE, hand[1] + math.sin(a) * 1.1 * SIZE, 1.4 * SIZE, 4)
            cv.put(hand[0] + math.cos(a) * 1.1 * SIZE, hand[1] + math.sin(a) * 1.1 * SIZE, "@", 4)
            open_ = 0.5 - 0.4 * snap
            for f in (1, -1):
                fa = a + f * open_ * h["side"]
                tip = (palm[0] + math.cos(fa) * 3.2 * SIZE, palm[1] + math.sin(fa) * 3.2 * SIZE)
                bend = (tip[0] - math.cos(a - f * h["side"] * 1.2) * 1.2 * SIZE,
                        tip[1] - math.sin(a - f * h["side"] * 1.2) * 1.2 * SIZE)
                cv.line(palm, bend, 4)
                cv.line(bend, tip, 4)

        # tail
        prev = self.body[-1]
        for i, n in enumerate(self.tail):
            w = (1.9 - i * 0.12) * SIZE
            if i == TAIL - 1:
                s = 1 if self.curl_side >= 0 else -1
                cx, cy = at(n, 0.8 * SIZE, 0)
                cv.ring(cx, cy, 2.2 * SIZE, 4)
                cv.put(cx, cy, "#", 3)
                b1 = at(n, -2 * SIZE, -0.3 * s * SIZE)
                b2 = at(n, -3.6 * SIZE, -1.6 * s * SIZE)
                tip = at(n, -3.4 * SIZE, -3.2 * s * SIZE)
                cv.line(b1, b2, 4)
                cv.line(b2, tip, 4)
                cv.put(*tip, "*", 4)
            for side in (-1, 1):
                cv.line(at(prev, 0, side * (w + 0.15)), at(n, 0, side * w), 3)
            cv.line(at(n, 0, -w), at(n, 0, w), 2)
            cv.put(*at(n, TAIL_GAP * 0.45, 0), ":", 1)
            prev = n

        # body
        b = self.body
        for i in range(COUNT):
            n, w = b[i], self.half_width(i)
            cv.line(at(n, 0, -w), at(n, 0, w), 1, "=" if i < SHELL else ":")
            if i:
                p, pw = b[i - 1], self.half_width(i - 1)
                for side in (-1, 1):
                    cv.line(at(p, 0, side * pw), at(n, 0, side * w), 4)
                cv.line((p["x"], p["y"]), (n["x"], n["y"]), 2)
            if i >= SHELL:
                for side in (-1, 1):
                    cv.put(*at(n, 0, side * w * 0.55), "-" if abs(math.cos(n["a"])) < 0.5 else "|", 2)
        # head
        w0 = self.half_width(0)
        cv.line(at(b[0], 0, -w0), at(b[0], 1.4 * SIZE, -w0 * 0.5), 4)
        cv.line(at(b[0], 1.4 * SIZE, -w0 * 0.5), at(b[0], 1.4 * SIZE, w0 * 0.5), 4)
        cv.line(at(b[0], 1.4 * SIZE, w0 * 0.5), at(b[0], 0, w0), 4)
        for side in (-1, 1):
            cv.put(*at(b[1], 0.6 * SIZE, side * 0.9 * SIZE), "o", 4)
        cv.put(*at(b[0], 2.3 * SIZE, 0), "v" if abs(math.cos(self.heading)) < 0.7 else ">" if math.cos(self.heading) > 0 else "<", 3)


# ---------- terminal ----------
MOUSE = re.compile(r"\x1b\[<(\d+);(\d+);(\d+)[Mm]")


def main():
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    out = sys.stdout
    try:
        tty.setcbreak(fd)
        # alternate screen, hide cursor, report every mouse movement
        out.write("\033[?1049h\033[?25l\033[?1003h\033[?1006h\033[2J")
        out.flush()
        cols, rows = os.get_terminal_size()
        scorpion = Scorpion(cols, rows * 2)
        mouse = None
        buf = ""
        step = 1 / 120
        last = time.time()
        bank = 0.0
        while True:
            # read keys and mouse
            while select.select([fd], [], [], 0)[0]:
                buf += os.read(fd, 4096).decode(errors="ignore")
            for m in MOUSE.finditer(buf):
                mouse = (int(m.group(2)) - 1, (int(m.group(3)) - 1) * 2)
            if "q" in MOUSE.sub("", buf):
                break
            buf = buf[buf.rfind("\x1b"):] if "\x1b" in buf and not buf.endswith(("M", "m")) else ""

            cols, rows = os.get_terminal_size()
            if mouse is None:   # wander until the mouse moves over the terminal
                t = scorpion.clock
                target = (cols / 2 + math.cos(t * 0.7) * cols * 0.3, rows + math.sin(t * 1.1) * rows * 0.56)
            else:
                target = mouse

            now = time.time()
            bank += min(0.1, now - last)
            last = now
            while bank >= step:
                scorpion.update(step, *target)
                bank -= step

            cv = Canvas(cols, rows)
            scorpion.draw(cv)
            out.write(cv.render())
            out.flush()
            time.sleep(max(0.0, 1 / FPS - (time.time() - now)))
    except KeyboardInterrupt:
        pass
    finally:
        out.write("\033[?1003l\033[?1006l" + RESET + "\033[?25h\033[?1049l")
        out.flush()
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


if __name__ == "__main__":
    main()
