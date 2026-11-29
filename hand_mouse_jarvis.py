"""
HAND MOUSE - Jarvis-Luftmaus (genau gleiches Verhalten wie die Luftmaus in Jarvis).

GESTEN
  Offene Hand / Zeigefinger    Zeiger folgt den Knoecheln (Zeige- + Mittelfinger-Knoechel)
  Daumen kommt zum Zeigefinger Zeiger bleibt stehen (rutscht nie vor dem Klick)
  Daumen + Zeigefinger         Klick (Mittelfinger eingeknickt). Halten + Hand bewegen = ziehen
  Faust halten, hoch/runter    Scrollen
  Victory 1,2 s still halten   Luftmaus an / aus

TASTEN im Vorschaufenster
  + / -  Empfindlichkeit   C  Mitte = aktuelle Handposition   S  Bildschirme   O  Ring am Zeiger
  H  Vorschau verstecken   P  Pause   Q / Esc  beenden

UEBERALL:  Ctrl+Alt+M  an/aus    Ctrl+Alt+H  Vorschau    Ctrl+Alt+Q  beenden
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import threading
import time
import traceback
import urllib.request
from collections import deque

IS_WIN = platform.system() == "Windows"

# --------------------------------------------------------------------------------------
# EINSTELLUNGEN
# --------------------------------------------------------------------------------------
CONFIG = {
    "camera_index": 0,
    "cam_width": 640,
    "cam_height": 360,                     # wie Jarvis (16:9)
    "cam_fps": 60,

    # Bereich im Kamerabild fuer die Fingerspitze (Anteil der Bildbreite/-hoehe)
    "area_width": 0.56,                     # Jarvis: x 0.22 - 0.78
    "area_height": 0.50,                    # Jarvis: y 0.18 - 0.68
    "area_center": (0.50, 0.43),
    "start_enabled": True,                 # Luftmaus beim Start an (Victory 1,2 s halten = an/aus wie in Jarvis)
    "follow": "knuckles",                  # knuckles = Zeiger folgt den Knoecheln, tip = der Fingerspitze
    "sensitivity": 1.0,
    # Teil des Kamerabildes, in dem die Hand sicher erkannt wird (das Feld bleibt immer darin)
    "reach_left": 0.07,
    "reach_right": 0.93,
    "reach_top": 0.05,
    "reach_bottom": 0.82,
    "edge_margin": 0.04,                   # die aeussersten 4 % des Feldes zaehlen schon als Bildschirmrand

    # absolute = Bereich im Bild = ganzer Bildschirm
    # trackpad = Zeiger bewegt sich relativ, langsam = praezise, schnell = weit (Beschleunigung)
    "relative": False,
    "trackpad_gain_slow": 0.45,
    "trackpad_gain_fast": 1.7,
    "trackpad_speed_ref": 2600.0,          # px/s, ab hier volle Beschleunigung

    "screens": "current",                  # current | all | main

    "anchor_ids": (5, 9, 13, 17),          # Fingerknoechel
    "approach_on": 0.60,                   # Daumen naeher als das -> Knoechel steuern
    "approach_off": 0.75,
    "approach_rewind_s": 0.15,

    "pinch_press": 0.25,
    "pinch_release": 0.38,
    "press_frames": 3,
    "release_frames": 2,
    "right_click": True,

    "click_rewind_s": 0.10,
    "drag_threshold_px": 40,
    "glide_s": 0.20,

    "filter_min_cutoff": 0.8,
    "filter_beta": 0.006,

    "fist_hold_s": 0.25,
    "scroll_gain": 8000.0,                 # 120 = eine Mausrad-Raste, pro Bildhoehe Bewegung
    "scroll_h_gain": 0.8,                  # seitlich etwas schwaecher
    "scroll_invert": False,
    "scroll_momentum": True,
    "momentum_min": 900.0,                 # Einheiten/s, darunter kein Nachlaufen
    "momentum_decay_s": 0.30,

    "two_hand_zoom": True,
    "zoom_step": 1.12,                     # Abstand-Faktor pro Zoomstufe

    "toggle_hold_s": 1.2,
    "toggle_cooldown_s": 3.0,

    "dropout_s": 0.15,                     # kurz verlorene Hand (Bewegungsunschaerfe) nicht als "weg" werten
    "lost_hand_reset_s": 0.30,
    "cursor_hud": True,
    "preview_width": 520,
}

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(HERE, "settings.json")
LOG_PATH = os.path.join(HERE, "hand_mouse_log.txt")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")

SAVED_KEYS = ("follow", "sensitivity", "area_center", "relative", "screens", "cursor_hud",
              "pinch_press", "pinch_release", "approach_on", "approach_off")

THUMB_TIP, INDEX_TIP, MIDDLE_TIP = 4, 8, 12
TIPS, PIPS, MCPS = (8, 12, 16, 20), (6, 10, 14, 18), (5, 9, 13, 17)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def log(*a):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a) + "\n")
    except Exception:
        pass


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def load_settings(cfg):
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            s = json.load(f)
    except Exception:
        return
    if s.get("v") != 7:                                     # older versions -> start with the exact Jarvis values
        return
    if s.get("follow", "tip") != cfg["follow"]:
        s.pop("area_center", None)                          # centre was set for the fingertip, not the knuckles
    for k in SAVED_KEYS:
        if k in s and k != "follow":
            cfg[k] = tuple(s[k]) if k == "area_center" else s[k]


def save_settings(cfg):
    try:
        d = {"v": 7}
        for k in SAVED_KEYS:
            val = cfg[k]
            d[k] = [round(x, 4) for x in val] if k == "area_center" else (round(val, 4) if isinstance(val, float) else val)
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)
    except Exception as e:
        log("save settings:", e)


class OneEuroFilter:
    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x_prev, self.dx_prev, self.t_prev = None, 0.0, None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.t_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-4)
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * (x - self.x_prev) / dt + (1 - a_d) * self.dx_prev
        a = self._alpha(self.min_cutoff + self.beta * abs(dx_hat), dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


# --------------------------------------------------------------------------------------
# OS: mouse, screens
# --------------------------------------------------------------------------------------
class MouseBackend:
    def __init__(self):
        from pynput.mouse import Button, Controller
        from pynput.keyboard import Controller as KController, Key
        self._m, self._k, self._ctrl = Controller(), KController(), Key.ctrl
        self._btn = {"left": Button.left, "right": Button.right}
        self._last = None
        self.origin = (0, 0)                     # top-left of the active screen box

    def position(self):
        return self._m.position

    def move(self, x, y):
        p = (int(round(x + self.origin[0])), int(round(y + self.origin[1])))
        if p != self._last:
            self._m.position = p
            self._last = p

    def press(self, b):
        self._m.press(self._btn[b])

    def release(self, b):
        self._m.release(self._btn[b])

    def click(self, b):
        self._m.click(self._btn[b])

    def scroll_units(self, ux, uy):              # 120 units = one wheel notch
        self._m.scroll(ux / 120.0, uy / 120.0)

    def zoom(self, steps):
        self._k.press(self._ctrl)
        try:
            self._m.scroll(0, steps)
        finally:
            self._k.release(self._ctrl)


def set_dpi_aware():
    if IS_WIN:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


class Screens:
    """Which screen area the hand controls: the monitor the cursor is on, all monitors, or the main one."""

    def __init__(self):
        self.refresh()

    def refresh(self):
        self.mons = self._monitors()
        self.virtual = self._virtual()

    @staticmethod
    def _monitors():
        if IS_WIN:
            try:
                import ctypes
                from ctypes import wintypes
                u = ctypes.windll.user32

                class MONITORINFO(ctypes.Structure):
                    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]
                out = []
                CB = ctypes.WINFUNCTYPE(ctypes.c_int, wintypes.HMONITOR, wintypes.HDC,
                                        ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

                def cb(hmon, hdc, lprc, data):
                    mi = MONITORINFO()
                    mi.cbSize = ctypes.sizeof(MONITORINFO)
                    u.GetMonitorInfoW(hmon, ctypes.byref(mi))
                    r = mi.rcMonitor
                    out.append((r.left, r.top, r.right - r.left, r.bottom - r.top, bool(mi.dwFlags & 1)))
                    return 1
                u.EnumDisplayMonitors(0, 0, CB(cb), 0)
                if out:
                    out.sort(key=lambda m: not m[4])
                    return [m[:4] for m in out]
            except Exception as e:
                log("monitors:", e)
            import ctypes
            return [(0, 0, ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1))]
        try:
            import tkinter
            r = tkinter.Tk(); r.withdraw()
            w, h = r.winfo_screenwidth(), r.winfo_screenheight()
            r.destroy()
            return [(0, 0, w, h)]
        except Exception:
            return [(0, 0, 1920, 1080)]

    def _virtual(self):
        if IS_WIN:
            import ctypes
            g = ctypes.windll.user32.GetSystemMetrics
            w, h = g(78), g(79)
            if w > 0 and h > 0:
                return (g(76), g(77), w, h)
        return self.mons[0]

    def box(self, mode, cursor):
        if mode == "all":
            return self.virtual
        if mode == "main":
            return self.mons[0]
        cx, cy = cursor
        for m in self.mons:
            if m[0] <= cx < m[0] + m[2] and m[1] <= cy < m[1] + m[3]:
                return m
        return self.mons[0]


# --------------------------------------------------------------------------------------
# Hand pose
# --------------------------------------------------------------------------------------
class Pose:
    __slots__ = ("size", "ext", "curled", "fist", "peace", "r_left", "r_right", "to_left", "to_right", "index_out")

    def __init__(self, p):
        self.size = max(dist(p[0], p[9]), 1.5 * dist(p[5], p[17]), 1e-6)
        w = p[0]
        self.ext = [dist(w, p[t]) > dist(w, p[j]) * 1.12 for t, j in zip(TIPS, PIPS)]
        self.curled = [dist(w, p[t]) < dist(w, p[m]) for t, m in zip(TIPS, MCPS)]
        self.fist = all(self.curled)
        self.index_out = dist(w, p[8]) > dist(w, p[6]) * 1.03      # index (even slightly bent) points
        self.peace = self.ext[0] and self.ext[1] and not self.ext[2] and not self.ext[3]
        self.r_left = dist(p[THUMB_TIP], p[INDEX_TIP]) / self.size
        self.r_right = dist(p[THUMB_TIP], p[MIDDLE_TIP]) / self.size
        # thumb only resting against the side/base of the finger (normal pointing pose) -> no pinch coming
        t = p[THUMB_TIP]
        self.to_left = min(dist(t, p[5]), dist(t, p[6])) / self.size > 0.28
        self.to_right = min(dist(t, p[9]), dist(t, p[10])) / self.size > 0.28

    def approach(self, cfg):
        """How close a pinch is (smaller = closer); ignores a resting thumb and a curled middle finger."""
        r = 9.9
        if not self.curled[0] and (self.to_left or self.r_left < cfg["pinch_release"]):
            r = self.r_left
        if cfg["right_click"] and not self.curled[1] and (self.to_right or self.r_right < cfg["pinch_release"]):
            r = min(r, self.r_right)
        return r

    def pinching(self, cfg):
        return self.r_left < cfg["pinch_press"] and not self.curled[0]

    @property
    def name(self):
        if self.fist:
            return "Faust"
        if self.peace:
            return "Victory"
        if self.r_left < CONFIG["pinch_press"]:
            return "Pinch"
        return "Hand"


# --------------------------------------------------------------------------------------
# Gesture engine (pure logic -> testable)
# --------------------------------------------------------------------------------------
class HandMouse:
    """Tracking modes:
       tip     - index finger extended, thumb away: cursor follows the FINGERTIP
                 (absolute inside the box, or trackpad-style with acceleration)
       knuckle - thumb close / pinching / fist / finger bent: only knuckle MOVEMENT counts (relative),
                 so pinching never drags the cursor away. Mode changes glide, never jump."""

    def __init__(self, backend, screen_w, screen_h, frame_w, frame_h, cfg=CONFIG):
        self.b, self.cfg = backend, cfg
        self.sw, self.sh, self.fw, self.fh = screen_w, screen_h, frame_w, frame_h
        mk = lambda: OneEuroFilter(cfg["filter_min_cutoff"], cfg["filter_beta"])
        self.ftx, self.fty, self.fkx, self.fky = mk(), mk(), mk(), mk()
        self.history = deque()
        self.state = "idle"                      # idle | left | right | scroll | zoom
        self.mode = "tip"                        # tip | knuckle
        self.pending, self.pending_n, self.release_n = None, 0, 0
        self.fist_since = None
        self.peace_since, self.toggle_t = None, -99.0
        self.cursor = (screen_w / 2, screen_h / 2)
        self.frozen = self.cursor
        self.offset = [0.0, 0.0]
        self.base, self.kref = self.cursor, (0.0, 0.0)
        self.tip = self.knk = (0.0, 0.0)
        self.tip_prev = None
        self.dragging = False
        self.scroll_pos = self.scroll_prev = None
        self.scroll_acc = [0.0, 0.0]
        self.scroll_v = [0.0, 0.0]
        self.momentum = [0.0, 0.0]
        self.zoom_ref = self.zoom_step_d = None
        self.block_until_open = False
        self.calib = None
        self.last_t = None
        self.enabled, self.paused = True, False
        self.pose = None
        self.marker = None
        self.tip_n = None
        self.hand_visible = False
        self.event, self.event_t = "", -99.0
        self.on_reset = None                     # callback(engine) when the hand (re)appears
        self.on_settings = None                  # callback() after calibration
        self._fresh = False

    # ---- area / settings ----------------------------------------------------------------
    def area(self):
        """Box in the camera image that maps to the screen; always inside the part of the image where the
        whole hand is still tracked, so the fingertip never has to reach the very image edge."""
        c = self.cfg
        lx, rx, ty, by = c["reach_left"], c["reach_right"], c["reach_top"], c["reach_bottom"]
        if c["follow"] != "tip":                  # knuckles: fingers stick out above them, wrist below
            ty, by = max(ty, 0.20), 0.88
        w = min(c["area_width"] / c["sensitivity"], rx - lx)
        h = min(c["area_height"] / c["sensitivity"], by - ty)
        cx = min(max(c["area_center"][0], lx + w / 2), rx - w / 2)
        cy = min(max(c["area_center"][1], ty + h / 2), by - h / 2)
        return cx - w / 2, cy - h / 2, w, h

    def say(self, text, t=None):
        self.event, self.event_t = text, (t if t is not None else (self.last_t or 0.0))

    def set_center_here(self):
        if self.tip_n:
            self.cfg["area_center"] = tuple(self.tip_n)
            self.say("Mitte gesetzt")

    def change_sensitivity(self, factor):
        self.cfg["sensitivity"] = min(max(self.cfg["sensitivity"] * factor, 0.4), 4.0)
        self.say(f"Empfindlichkeit {self.cfg['sensitivity']:.2f}")

    def toggle_relative(self):
        self.cfg["relative"] = not self.cfg["relative"]
        self.tip_prev = None
        self.offset = [self.cursor[0] - self.tip[0], self.cursor[1] - self.tip[1]]
        self.say("Trackpad-Modus" if self.cfg["relative"] else "Absolut-Modus")

    def set_enabled(self, on, t=None):
        if not on:
            self._end_gesture()
            self.momentum = [0.0, 0.0]
        self.enabled = on
        self.say("Maus AN" if on else "Maus AUS", t)

    def set_paused(self, paused):
        if paused:
            self._end_gesture()
            self.momentum = [0.0, 0.0]
        self.paused = paused
        self.say("Pause" if paused else "Weiter")

    def set_box(self, w, h, cursor_local):
        self.sw, self.sh = w, h
        self.cursor = self._clamp(cursor_local)

    def start_calibration(self, t):
        self._end_gesture()
        self.calib = {"t0": t, "open": [], "pinch": []}

    def calib_text(self):
        if not self.calib:
            return None
        el = (self.last_t or 0) - self.calib["t0"]
        if el < 2.0:
            return "KALIBRIEREN 1/2: Hand offen, Zeigefinger zeigen"
        return "KALIBRIEREN 2/2: Daumen + Zeigefinger zusammen"

    def _map(self, nx, ny, clamp):
        x0, y0, w, h = self.area()
        m = self.cfg["edge_margin"]                       # the last few % of the box already = screen edge
        u = ((nx - x0) / w - m) / (1 - 2 * m)
        v = ((ny - y0) / h - m) / (1 - 2 * m)
        if clamp:
            u, v = min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)
        return u * (self.sw - 1), v * (self.sh - 1)

    # ---- helpers -----------------------------------------------------------------------
    def _clamp(self, p):
        return min(max(p[0], 0), self.sw - 1), min(max(p[1], 0), self.sh - 1)

    def _rewound(self, t, back=None):
        target, pos = t - (self.cfg["click_rewind_s"] if back is None else back), None
        for ht, hx, hy in self.history:
            if ht <= target:
                pos = (hx, hy)
            else:
                break
        if pos is None and self.history:
            pos = self.history[0][1:]
        return pos or self.cursor

    def _move(self, p):
        p = self._clamp(p)
        self.cursor = p
        self.b.move(*p)

    def _knuckle_from(self, pos):
        self.base, self.kref = self._clamp(pos), self.knk

    def _knuckle_pos(self):
        return self._clamp((self.base[0] + self.knk[0] - self.kref[0], self.base[1] + self.knk[1] - self.kref[1]))

    def _emit_scroll(self, ux, uy):
        self.scroll_acc[0] += ux
        self.scroll_acc[1] += uy
        sx = self.scroll_acc[0] if abs(self.scroll_acc[0]) >= 12 else 0.0
        sy = self.scroll_acc[1] if abs(self.scroll_acc[1]) >= 12 else 0.0
        if sx or sy:
            self.b.scroll_units(sx, sy)
            self.scroll_acc[0] -= sx
            self.scroll_acc[1] -= sy

    # ---- public ------------------------------------------------------------------------
    def hand_lost(self):
        self._end_gesture()
        self.momentum = [0.0, 0.0]
        self.marker = self.tip_n = self.pose = None
        self.fist_since = self.peace_since = None
        self.hand_visible = False
        self.calib = None if self.calib and (self.last_t or 0) - self.calib["t0"] > 6 else self.calib

    def pick_primary(self, hands):
        """With two hands in view, keep following the one we followed before (else the bigger one)."""
        if len(hands) == 1:
            return 0
        if self.marker is not None:
            def d(h):
                kx = sum(h[i][0] for i in MCPS) / 4
                ky = sum(h[i][1] for i in MCPS) / 4
                return min(dist(self.marker, h[INDEX_TIP]), dist(self.marker, (kx, ky)))
            return min(range(len(hands)), key=lambda i: d(hands[i]))
        return max(range(len(hands)), key=lambda i: dist(hands[i][0], hands[i][9]))

    def update_two(self, pa, pb, t):
        """Both hands pinching -> zoom with Ctrl + mouse wheel."""
        c = self.cfg
        self.hand_visible = True
        self.last_t = t
        if self.paused or not self.enabled or not c["two_hand_zoom"]:
            return
        if self.state != "zoom":
            self._end_gesture()
            self.state = "zoom"
            self.zoom_ref = None
            self.say("Zoom", t)
        ma = ((pa[4][0] + pa[8][0]) / 2, (pa[4][1] + pa[8][1]) / 2)
        mb = ((pb[4][0] + pb[8][0]) / 2, (pb[4][1] + pb[8][1]) / 2)
        d = max(dist(ma, mb), 1.0)
        if self.zoom_ref is None:
            self.zoom_ref = d
            return
        r = d / self.zoom_ref
        if r > c["zoom_step"] or r < 1 / c["zoom_step"]:
            self.b.zoom(1 if r > 1 else -1)
            self.zoom_ref = d

    def update(self, pts, t, hold_clicks=False):
        c = self.cfg
        if self.state == "zoom":                 # leaving two-hand zoom: no click until the pinch opens
            self.state = "idle"
            self.block_until_open = True
            self._knuckle_from(self.cursor)
        if self.last_t is None or t - self.last_t > c["lost_hand_reset_s"]:
            for f in (self.ftx, self.fty, self.fkx, self.fky):
                f.reset()
            self.history.clear()
            self.mode = "tip"
            self._fresh = True
            if self.on_reset:
                self.on_reset(self)
        dt = 0.0 if self.last_t is None else min(t - self.last_t, 0.1)
        self.last_t = t
        self.hand_visible = True

        pose = self.pose = Pose(pts)
        ids = c["anchor_ids"]
        kx = sum(pts[i][0] for i in ids) / len(ids) / self.fw
        ky = sum(pts[i][1] for i in ids) / len(ids) / self.fh
        follow_tip = c["follow"] == "tip"
        self.tip_n = (pts[INDEX_TIP][0] / self.fw, pts[INDEX_TIP][1] / self.fh) if follow_tip else (kx, ky)
        tx, ty = self._map(*self.tip_n, clamp=not c["relative"])
        self.tip = (self.ftx(tx, t), self.fty(ty, t))
        kx_s, ky_s = self._map(kx, ky, clamp=False)
        self.knk = (self.fkx(kx_s, t), self.fky(ky_s, t))
        if self._fresh:                          # hand just appeared: start from where the mouse is
            self._fresh = False
            self.offset = [self.cursor[0] - self.tip[0], self.cursor[1] - self.tip[1]]
            self.tip_prev = self.tip
            self._knuckle_from(self.cursor)
        k = math.exp(-dt / c["glide_s"]) if dt > 0 else 1.0
        self.offset = [self.offset[0] * k, self.offset[1] * k]

        # scroll momentum keeps running after the fist opens
        if any(self.momentum) and self.state != "scroll":
            self._emit_scroll(self.momentum[0] * dt, self.momentum[1] * dt)
            md = math.exp(-dt / c["momentum_decay_s"]) if dt > 0 else 1.0
            self.momentum = [m * md for m in self.momentum]
            if math.hypot(*self.momentum) < 150:
                self.momentum = [0.0, 0.0]

        # ---- choose mode (hysteresis)
        rmin = pose.approach(c)
        if self.mode == "tip":
            if self.state != "idle" or not pose.index_out or pose.fist or rmin < c["approach_on"]:
                self.mode = "knuckle"
                self._knuckle_from(self._rewound(t, c["approach_rewind_s"]))
        elif self.state == "idle" and pose.index_out and not pose.fist and rmin > c["approach_off"]:
            self.mode = "tip"
            self.offset = [self.cursor[0] - self.tip[0], self.cursor[1] - self.tip[1]]
            self.tip_prev = self.tip
        if self.mode == "tip":
            if c["relative"]:
                if self.tip_prev is None:
                    self.tip_prev = self.tip
                ddx, ddy = self.tip[0] - self.tip_prev[0], self.tip[1] - self.tip_prev[1]
                self.tip_prev = self.tip
                speed = math.hypot(ddx, ddy) / dt if dt > 0 else 0.0
                g = c["trackpad_gain_slow"] + (c["trackpad_gain_fast"] - c["trackpad_gain_slow"]) * min(speed / c["trackpad_speed_ref"], 1.0)
                out = self._clamp((self.cursor[0] + ddx * g, self.cursor[1] + ddy * g))
            else:
                out = self._clamp((self.tip[0] + self.offset[0], self.tip[1] + self.offset[1]))
            self.marker = pts[INDEX_TIP] if follow_tip else (kx * self.fw, ky * self.fh)
        else:
            out = self._knuckle_pos()
            self.marker = (kx * self.fw, ky * self.fh)
        self.history.append((t, out[0], out[1]))
        while self.history and t - self.history[0][0] > 0.6:
            self.history.popleft()

        # ---- calibration (K)
        if self.calib:
            el = t - self.calib["t0"]
            if 0.5 < el < 2.0:
                self.calib["open"].append(pose.r_left)
            elif 2.6 < el < 4.2:
                self.calib["pinch"].append(pose.r_left)
            elif el >= 4.2:
                self._finish_calibration(t)
            self._move(out)
            return

        # ---- ✌️ hold -> mouse on / off
        if pose.peace and self.state == "idle":
            if self.peace_since is None:
                self.peace_since = t
            elif t - self.peace_since >= c["toggle_hold_s"] and t - self.toggle_t > c["toggle_cooldown_s"]:
                self.toggle_t, self.peace_since = t, t + 999
                self.set_enabled(not self.enabled, t)
        else:
            self.peace_since = None

        if self.paused or not self.enabled:
            self.cursor = out
            return

        if self.block_until_open:
            if pose.r_left > c["pinch_release"] and pose.r_right > c["pinch_release"]:
                self.block_until_open = False
            else:
                hold_clicks = True

        if self.state == "idle":
            if pose.fist:
                self.pending, self.pending_n = None, 0
                if self.fist_since is None:
                    self.fist_since = t
                elif t - self.fist_since >= c["fist_hold_s"]:
                    self._start_gesture("scroll", t)
                return
            self.fist_since = None
            cand = None
            if not hold_clicks:
                if pose.pinching(c):
                    cand = "left"
                if (c["right_click"] and pose.r_right < c["pinch_press"] and not pose.curled[1]
                        and (cand is None or pose.r_right < pose.r_left)):
                    cand = "right"
            if cand:
                if cand == self.pending:
                    self.pending_n += 1
                else:
                    self.pending, self.pending_n = cand, 1
                if self.pending_n >= c["press_frames"]:
                    self._start_gesture(cand, t)
                    return
            else:
                self.pending, self.pending_n = None, 0
            self._move(out)
            return

        # ---- active gesture (always knuckle mode)
        if self.state == "scroll":
            ended = not pose.fist
        elif self.state == "left":
            ended = pose.r_left > c["pinch_release"] or pose.fist
        else:
            ended = pose.r_right > c["pinch_release"] or pose.fist
        self.release_n = self.release_n + 1 if ended else 0
        if self.release_n >= c["release_frames"]:
            self._end_gesture()
            return

        if self.state == "left":
            if not self.dragging and dist(self._knuckle_pos(), self.frozen) > c["drag_threshold_px"]:
                self.dragging = True
                self._knuckle_from(self.frozen)
                self.say("Ziehen", t)
            if self.dragging:
                self._move(self._knuckle_pos())
        elif self.state == "scroll" and pose.fist:
            sp = self.scroll_pos
            self.scroll_pos = (kx, ky) if sp is None else (0.5 * sp[0] + 0.5 * kx, 0.5 * sp[1] + 0.5 * ky)
            if self.scroll_prev is not None and dt > 0:
                dx = self.scroll_pos[0] - self.scroll_prev[0]         # + = fist moved right
                dy = self.scroll_prev[1] - self.scroll_pos[1]         # + = fist moved up
                sgn = -1 if c["scroll_invert"] else 1
                ux = dx * c["scroll_gain"] * c["scroll_h_gain"] * sgn if abs(dx) > 0.0012 else 0.0
                uy = dy * c["scroll_gain"] * sgn if abs(dy) > 0.0008 else 0.0
                if abs(uy) > 2 * abs(ux):                             # mostly vertical -> no sideways drift
                    ux = 0.0
                elif abs(ux) > 2 * abs(uy):
                    uy = 0.0
                self._emit_scroll(ux, uy)
                self.scroll_v = [0.5 * self.scroll_v[0] + 0.5 * ux / dt, 0.5 * self.scroll_v[1] + 0.5 * uy / dt]
            self.scroll_prev = self.scroll_pos

    # ---- internals ---------------------------------------------------------------------
    def _finish_calibration(self, t):
        c, cal = self.cfg, self.calib
        self.calib = None
        if len(cal["open"]) < 5 or len(cal["pinch"]) < 5:
            self.say("Kalibrierung: Hand nicht gesehen", t)
            return
        o = sorted(cal["open"])[len(cal["open"]) // 2]
        p = sorted(cal["pinch"])[len(cal["pinch"]) // 2]
        if o - p < 0.25:
            self.say("Kalibrierung fehlgeschlagen - nochmal K", t)
            return
        span = o - p
        c["pinch_press"] = round(p + 0.30 * span, 3)
        c["pinch_release"] = round(p + 0.48 * span, 3)
        c["approach_on"] = round(max(p + 0.68 * span, c["pinch_release"] + 0.1), 3)
        c["approach_off"] = round(c["approach_on"] + 0.15, 3)
        self.say(f"Kalibriert ({p:.2f} / {o:.2f})", t)
        if self.on_settings:
            self.on_settings()

    def _start_gesture(self, g, t):
        self.state, self.release_n = g, 0
        self.pending, self.pending_n, self.fist_since = None, 0, None
        self.frozen = self._clamp(self._rewound(t))
        self._move(self.frozen)
        self.mode = "knuckle"
        self._knuckle_from(self.frozen)
        self.dragging = False
        self.momentum = [0.0, 0.0]
        if g == "left":
            self.b.press("left")
            self.say("Klick", t)
        elif g == "right":
            self.b.click("right")
            self.say("Rechtsklick", t)
        else:
            self.scroll_pos = self.scroll_prev = None
            self.scroll_acc, self.scroll_v = [0.0, 0.0], [0.0, 0.0]
            self.say("Scrollen", t)

    def _end_gesture(self):
        if self.state == "left":
            self.b.release("left")
        if self.state == "scroll" and self.cfg["scroll_momentum"] and math.hypot(*self.scroll_v) > self.cfg["momentum_min"]:
            self.momentum = list(self.scroll_v)
        if self.state not in ("idle", "zoom"):
            self._knuckle_from(self.cursor)
        self.state, self.release_n, self.dragging = "idle", 0, False
        self.pending, self.pending_n = None, 0

    # ---- what the cursor ring shows ------------------------------------------------------
    def hud_state(self):
        c = self.cfg
        t = self.last_t or 0.0
        label = self.event if t - self.event_t < 1.3 else ""
        if self.calib:
            label = "Kalibrieren"
        if not self.hand_visible and not label:
            return None
        prog = 0.0
        if self.state != "idle":
            prog = 1.0
        elif self.pose is not None and not self.pose.curled[0]:
            r = self.pose.approach(c)
            prog = min(max((c["approach_on"] - r) / max(c["approach_on"] - c["pinch_press"], 1e-3), 0.0), 1.0)
        if self.paused or not self.enabled:
            kind = "off"
        elif self.calib:
            kind = "calib"
        elif self.state != "idle":
            kind = self.state
        else:
            kind = self.mode
        ox, oy = getattr(self.b, "origin", (0, 0))
        return {"x": self.cursor[0] + ox, "y": self.cursor[1] + oy, "p": round(prog, 2), "kind": kind,
                "label": label, "drag": self.dragging, "hand": self.hand_visible}


# --------------------------------------------------------------------------------------
# Jarvis air mouse - exact same rules as jarvis3/server.py (_gesture_run, hand_pose)
# --------------------------------------------------------------------------------------
def jarvis_hand_pose(lm):
    """Same as Jarvis hand_pose(): lm = 21 (x, y) in 0..1 image coordinates -> (pose, ext, pinch)."""
    def d(a, b):
        return ((lm[a][0] - lm[b][0]) ** 2 + (lm[a][1] - lm[b][1]) ** 2) ** 0.5
    size = d(0, 9) or 1e-6
    ext = [d(0, t) > d(0, t - 2) * 1.12 for t in (8, 12, 16, 20)]           # index, middle, ring, pinky
    thumb = d(4, 17) > d(3, 17) * 1.05 and d(4, 5) > size * 0.55
    pinch = d(4, 8) / size
    n = sum(ext)
    if pinch < 0.33 and ext[1] and ext[2] and ext[3]:
        pose = "ok"
    elif pinch < 0.28 and not ext[1]:
        pose = "pinch"
    elif n == 4 and thumb:
        pose = "palm"
    elif n == 0 and thumb and abs(lm[4][1] - lm[0][1]) > size * 0.6:
        pose = "thumbs_up" if lm[4][1] < lm[5][1] else "thumbs_down"
    elif n == 0:
        pose = "fist"
    elif ext[0] and ext[1] and not ext[2] and not ext[3]:
        pose = "peace"
    elif ext[0] and not any(ext[1:]):
        pose = "point"
    elif ext[0] and ext[1] and ext[2] and not ext[3]:
        pose = "three"
    elif ext[0] and ext[3] and not ext[1] and not ext[2]:
        pose = "rock"
    else:
        pose = None
    return pose, ext, pinch


class JarvisOneEuro:
    """Jarvis OneEuro (min_cutoff=1.2, beta=0.015)."""

    def __init__(self, min_cutoff=1.2, beta=0.015, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _a(cut, dt):
        r = 2 * math.pi * cut * dt
        return r / (r + 1)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = max(1e-3, t - self.t)
        self.t = t
        dx = (x - self.x) / dt
        self.dx += self._a(self.dc, dt) * (dx - self.dx)
        cut = self.mc + self.beta * abs(self.dx)
        self.x += self._a(cut, dt) * (x - self.x)
        return self.x


POSE_LABEL = {"pinch": "Pinch", "palm": "Hand", "point": "Zeigen", "fist": "Faust", "peace": "Victory",
              "ok": "OK", "thumbs_up": "Daumen hoch", "thumbs_down": "Daumen runter", "three": "Drei", "rock": "Rock", None: "-"}


class _PoseInfo:
    def __init__(self, pose, pinch):
        self.raw, self.name, self.r_left = pose, POSE_LABEL.get(pose, str(pose)), pinch


class JarvisMouse:
    """The Jarvis air mouse, frame by frame:
       - cursor = average of index + middle knuckle (lm 5, 9), box x 0.22-0.78 / y 0.18-0.68 of the image
       - cursor only moves with an open hand or a pointing finger, and freezes as soon as the thumb comes
         closer than 0.6 hand sizes to the index tip (so it never slips before a click)
       - pinch (thumb + index, middle finger bent) = mouse button down where the cursor is; it only drags
         once the knuckles moved more than 0.035 of the image; opening = button up
       - fist held 0.35 s, then move it up/down = scroll (4000 wheel units per image height)
       - victory held 1.2 s (hand still) = mouse on/off, 3 s cooldown"""

    def __init__(self, backend, screen_w, screen_h, frame_w, frame_h, cfg=CONFIG):
        self.b, self.cfg = backend, cfg
        self.sw, self.sh, self.fw, self.fh = screen_w, screen_h, frame_w, frame_h
        self.fx, self.fy = JarvisOneEuro(), JarvisOneEuro()
        self.mx, self.my = screen_w / 2, screen_h / 2
        self.dragging, self.drag_move, self.pinch_at = False, False, (0.0, 0.0)
        self.xs = []
        self.pose_t, self.last_pose, self.cool = 0.0, None, 0.0
        self.mouse_t = -99.0
        self.enabled = cfg.get("start_enabled", True)
        self.paused = False
        self.last_t = None
        self.last_hand = 0.0
        self.pose = None
        self.marker = None
        self.approaching = False
        self.scrolling = False
        self.state = "idle"
        self.mode = "knuckle"
        self.calib = None
        self.event, self.event_t = "", -99.0
        self.on_reset = None
        self.on_settings = None

    # ---- box / settings ------------------------------------------------------------------
    def area(self):
        c = self.cfg
        w = min(c["area_width"] / c["sensitivity"], 0.9)
        h = min(c["area_height"] / c["sensitivity"], 0.9)
        cx = min(max(c["area_center"][0], w / 2), 1 - w / 2)
        cy = min(max(c["area_center"][1], h / 2), 1 - h / 2)
        return cx - w / 2, cy - h / 2, w, h

    def say(self, text, t=None):
        self.event, self.event_t = text, (t if t is not None else (self.last_t or 0.0))

    def set_center_here(self):
        if self.marker:
            self.cfg["area_center"] = (self.marker[0] / self.fw, self.marker[1] / self.fh)
            self.say("Mitte gesetzt")

    def change_sensitivity(self, factor):
        self.cfg["sensitivity"] = min(max(self.cfg["sensitivity"] * factor, 0.5), 3.0)
        self.say(f"Empfindlichkeit {self.cfg['sensitivity']:.2f}")

    def set_box(self, w, h, cursor_local):
        self.sw, self.sh = w, h
        self.mx = min(max(cursor_local[0], 0), w - 1)
        self.my = min(max(cursor_local[1], 0), h - 1)

    def calib_text(self):
        return None

    def set_enabled(self, on, t=None):
        if self.dragging:
            self.b.release("left")
            self.dragging = False
        self.enabled = on
        self.say("Luftmaus AN" if on else "Luftmaus AUS", t)

    def set_paused(self, paused):
        if paused and self.dragging:
            self.b.release("left")
            self.dragging = False
        self.paused = paused
        self.say("Pause" if paused else "Weiter")

    def pick_primary(self, hands):
        """Jarvis: the closer (bigger) hand drives the gestures."""
        return max(range(len(hands)), key=lambda i: math.hypot((hands[i][0][0] - hands[i][9][0]) / self.fw,
                                                                (hands[i][0][1] - hands[i][9][1]) / self.fh))

    # ---- frames ------------------------------------------------------------------------------
    def hand_lost(self, t=None):
        t = t if t is not None else (self.last_t or 0.0)
        if self.last_hand and t - self.last_hand > 0.6:          # short dropouts keep the history
            self.xs.clear()
        self.last_pose = None
        if self.dragging:
            self.b.release("left")
            self.dragging = False
        self.pose = self.marker = None
        self.scrolling = self.approaching = False
        self.state = "idle"

    def update(self, pts, t, **_):
        if self.last_hand == 0.0 or t - self.last_hand > 0.6:
            if self.on_reset:
                self.on_reset(self)                              # which screen the cursor is on now
        self.last_t, self.last_hand = t, t
        lm = [(x / self.fw, y / self.fh) for x, y in pts]
        pose, ext, pinch = jarvis_hand_pose(lm)
        self.pose = _PoseInfo(pose, pinch)
        cx, cy = lm[9]
        mouse = self.enabled and not self.paused
        ax, ay = (lm[5][0] + lm[9][0]) / 2, (lm[5][1] + lm[9][1]) / 2
        self.marker = (ax * self.fw, ay * self.fh)
        self.scrolling = False

        # ---- air mouse: knuckles steer, pinch = click / drag, fist = scroll
        if mouse:
            x0, y0, w, h = self.area()
            tx = min(1, max(0, (ax - x0) / w)) * self.sw
            ty = min(1, max(0, (ay - y0) / h)) * self.sh
            fx, fy = self.fx(tx, t), self.fy(ty, t)
            self.approaching = approaching = pinch < 0.6              # thumb + index closing in -> freeze
            if pose == "pinch":
                if not self.dragging:
                    self.b.move(int(self.mx), int(self.my))
                    self.b.press("left")
                    self.dragging, self.pinch_at, self.drag_move = True, (ax, ay), False
                    self.say("Klick", t)
                elif not self.drag_move and ((ax - self.pinch_at[0]) ** 2 + (ay - self.pinch_at[1]) ** 2) ** 0.5 > 0.035:
                    self.drag_move = True                               # pinched hand really moves -> drag
                if self.drag_move:
                    self.mx, self.my = fx, fy
                    self.b.move(int(self.mx), int(self.my))
            else:
                if self.dragging:
                    self.b.release("left")
                    self.dragging = False
                if pose in ("point", "palm") and not approaching:
                    self.mx, self.my = fx, fy
                    self.b.move(int(self.mx), int(self.my))
            if pose == "fist" and self.last_pose == "fist" and t - self.pose_t > 0.35 and not self.dragging and len(self.xs) > 2:
                self.b.scroll_units(0, (self.xs[-1][2] - cy) * 4000 * (-1 if self.cfg.get("scroll_invert") else 1))
                self.scrolling = True
            self.xs.append((t, cx, cy, pose))
            self.xs[:] = self.xs[-6:]
        else:
            self.approaching = False
            self.xs.append((t, cx, cy, pose))
            self.xs[:] = [p for p in self.xs if t - p[0] < 0.7]
        self.state = "left" if self.dragging else "scroll" if self.scrolling else "idle"

        # ---- held poses (only when the hand is still)
        if not mouse and len(self.xs) >= 3 and ((self.xs[-1][1] - self.xs[-3][1]) ** 2 + (self.xs[-1][2] - self.xs[-3][2]) ** 2) ** 0.5 > 0.05:
            self.pose_t = t
        if pose != self.last_pose:
            self.last_pose, self.pose_t = pose, t
            return
        held = t - self.pose_t
        if not pose or t < self.cool or self.paused:
            return
        if pose == "peace" and held > 1.2 and self.cfg.get("victory_toggle", True) and t - self.mouse_t > 3:
            self.mouse_t = t
            self.set_enabled(not self.enabled, t)
            self.cool, self.pose_t = t + 1.5, t + 99

    def update_two(self, *a, **k):
        pass                                                    # Jarvis: no two-hand zoom while the air mouse is on

    # ---- cursor ring ------------------------------------------------------------------------
    def hud_state(self):
        t = self.last_t or 0.0
        label = self.event if t - self.event_t < 1.3 else ""
        hand = self.pose is not None
        if not hand and not label:
            return None
        if self.paused or not self.enabled:
            kind = "off"
        elif self.dragging:
            kind = "left"
        elif self.scrolling or (self.pose and self.pose.raw == "fist"):
            kind = "scroll"
        else:
            kind = "knuckle" if self.approaching else "tip"
        p = 0.0
        if self.dragging:
            p = 1.0
        elif self.pose is not None and self.enabled:
            p = min(max((0.6 - self.pose.r_left) / (0.6 - 0.28), 0.0), 1.0)
        ox, oy = getattr(self.b, "origin", (0, 0))
        return {"x": self.mx + ox, "y": self.my + oy, "p": round(p, 2), "kind": kind, "label": label,
                "drag": self.dragging and self.drag_move, "hand": hand}



# --------------------------------------------------------------------------------------
# Ring at the mouse cursor (click-through overlay, Windows)
# --------------------------------------------------------------------------------------
HUD_COLORS = {"tip": "#5cdcff", "knuckle": "#ffb547", "left": "#4dff88", "right": "#ff5470",
              "scroll": "#c77dff", "zoom": "#ffe066", "off": "#7a7a7a", "calib": "#ffffff"}


class CursorHUD:
    W, H = 220, 120

    def __init__(self):
        self.state = None
        self.visible = True
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import ctypes
            import tkinter as tk
            KEY = "#010203"
            root = tk.Tk()
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.configure(bg=KEY)
            root.attributes("-transparentcolor", KEY)
            cv = tk.Canvas(root, width=self.W, height=self.H, bg=KEY, highlightthickness=0)
            cv.pack()
            root.geometry(f"{self.W}x{self.H}+-3000+-3000")
            root.update_idletasks()
            u = ctypes.windll.user32
            hwnd = u.GetParent(root.winfo_id()) or root.winfo_id()
            ex = u.GetWindowLongW(hwnd, -20)
            # layered + click-through + tool window (no taskbar) + never takes focus
            u.SetWindowLongW(hwnd, -20, ex | 0x80000 | 0x20 | 0x80 | 0x08000000)
            last = [None, None]

            def tick():
                if not self.running:
                    root.destroy()
                    return
                s = self.state if self.visible else None
                key = None if s is None else (int(s["x"]), int(s["y"]), s["p"], s["kind"], s["label"], s["drag"])
                if key != last[0]:
                    last[0] = key
                    cv.delete("all")
                    if s is None:
                        root.geometry(f"+-3000+-3000")
                    else:
                        cx, cy = self.W // 2, 40
                        col = HUD_COLORS.get(s["kind"], "#5cdcff")
                        r = 22
                        if s["hand"]:
                            cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline=col, width=1)
                            for a in range(0, 360, 90):                         # tick marks (Jarvis look)
                                rad = math.radians(a + 45)
                                cv.create_line(cx + math.cos(rad) * (r + 3), cy + math.sin(rad) * (r + 3),
                                               cx + math.cos(rad) * (r + 8), cy + math.sin(rad) * (r + 8), fill=col, width=2)
                            if s["p"] > 0.02:
                                cv.create_arc(cx - r + 4, cy - r + 4, cx + r - 4, cy + r - 4, start=90,
                                              extent=-359.9 * s["p"], style="arc", outline=col, width=4)
                            if s["kind"] in ("left", "right", "scroll", "zoom"):
                                cv.create_oval(cx - 5, cy - 5, cx + 5, cy + 5, fill=col, outline=col)
                        if s["label"]:
                            cv.create_text(cx + 1, cy + r + 19, text=s["label"], fill="#000001", font=("Segoe UI", 11, "bold"))
                            cv.create_text(cx, cy + r + 18, text=s["label"], fill=col, font=("Segoe UI", 11, "bold"))
                        root.geometry(f"+{int(s['x']) - cx}+{int(s['y']) - cy}")
                root.after(15, tick)
            tick()
            root.mainloop()
        except Exception as e:
            log("cursor hud disabled:", repr(e))

    def close(self):
        self.running = False


# --------------------------------------------------------------------------------------
# Camera / model / preview
# --------------------------------------------------------------------------------------
class Camera:
    def __init__(self, index, w, h, fps):
        import cv2
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if IS_WIN else cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise SystemExit(f"Kamera {index} laesst sich nicht oeffnen. Versuch --camera 1")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.seq, self.running = None, 0, True
        self.cond = threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.cond:
                self.frame, self.seq = f, self.seq + 1
                self.cond.notify_all()

    def read(self, last_seq):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or not self.running, timeout=1.0)
            return self.frame, self.seq

    def close(self):
        self.running = False
        self.cap.release()


def ensure_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return
    print("Lade Hand-Modell (~7 MB, nur einmal) ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def bgr(hex_col):
    h = hex_col.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def draw_preview(cv2, frame, e, hands, fps, cfg):
    import numpy as np
    h, w = frame.shape[:2]
    frame = (frame * 0.55).astype(np.uint8)                              # darker -> neon HUD pops
    x0, y0, aw, ah = e.area()
    a, b = (int(x0 * w), int(y0 * h)), (int((x0 + aw) * w), int((y0 + ah) * h))
    L = 18
    for (px, py), (sx, sy) in (((a[0], a[1]), (1, 1)), ((b[0], a[1]), (-1, 1)), ((a[0], b[1]), (1, -1)), ((b[0], b[1]), (-1, -1))):
        cv2.line(frame, (px, py), (px + sx * L, py), (255, 200, 60), 2)
        cv2.line(frame, (px, py), (px, py + sy * L), (255, 200, 60), 2)
    hud = e.hud_state() or {}
    col = bgr(HUD_COLORS.get(hud.get("kind", "tip"), "#5cdcff"))
    for i, pts in enumerate(hands):
        P = [(int(x), int(y)) for x, y in pts]
        c = col if (i == 0 or e.state == "zoom") else (140, 140, 140)
        for p1, p2 in HAND_CONNECTIONS:
            cv2.line(frame, P[p1], P[p2], c, 2, cv2.LINE_AA)
        for j, p in enumerate(P):
            cv2.circle(frame, p, 3 if j in TIPS or j == 4 else 2, (255, 255, 255), -1, cv2.LINE_AA)
    if e.marker and hands:
        m = (int(e.marker[0]), int(e.marker[1]))
        cv2.circle(frame, m, 11, col, 1, cv2.LINE_AA)
        if hud.get("p", 0) > 0.02:
            cv2.ellipse(frame, m, (16, 16), -90, 0, 360 * hud["p"], col, 3, cv2.LINE_AA)
    if e.paused:
        status = "PAUSE (P)"
    elif not e.enabled:
        status = "LUFTMAUS AUS - Victory 1,2 s halten"
    else:
        status = {"idle": "MAUS AN", "left": "KLICK", "right": "RECHTSKLICK", "scroll": "SCROLLEN", "zoom": "ZOOM"}[e.state]
        status += " / ZIEHEN" if e.dragging else ""
        if CONFIG["follow"] == "tip":
            status += "  [Spitze]" if e.mode == "tip" else "  [Knoechel]"
    p = e.pose
    lines = [status,
             f"Jarvis-Luftmaus | Bildschirm: {cfg['screens']} | Empf {cfg['sensitivity']:.2f} | {fps:3.0f} fps",
             (f"{p.name}   Pinch {p.r_left:.2f}  (Klick < 0.28, Zeiger stoppt < 0.60)" if p else "keine Hand"),
             e.calib_text() or (e.event if (e.last_t or 0) - e.event_t < 2 else "")]
    for i, s in enumerate(lines):
        if not s:
            continue
        cv2.putText(frame, s, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, s, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col if i == 0 else (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(frame, "+/- C S O H P Q", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
    scale = cfg["preview_width"] / w
    return cv2.resize(frame, (int(w * scale), int(h * scale)))


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def run(args):
    set_dpi_aware()
    load_settings(CONFIG)
    if args.sensitivity:
        CONFIG["sensitivity"] = args.sensitivity
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    ensure_model()
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6, min_tracking_confidence=0.5))

    cam = Camera(args.camera, CONFIG["cam_width"], CONFIG["cam_height"], CONFIG["cam_fps"])
    frame, seq = cam.read(0)
    if frame is None:
        raise SystemExit("Kamera liefert kein Bild.")
    fh, fw = frame.shape[:2]

    screens = Screens()
    backend = MouseBackend()
    l, t_, w, h = screens.box(CONFIG["screens"], backend.position())
    backend.origin = (l, t_)
    engine = JarvisMouse(backend, w, h, fw, fh)

    def choose_box(eng):
        pos = backend.position()
        bl, bt, bw, bh = screens.box(CONFIG["screens"], pos)
        backend.origin = (bl, bt)
        eng.set_box(bw, bh, (pos[0] - bl, pos[1] - bt))
    engine.on_reset = choose_box
    engine.on_settings = lambda: save_settings(CONFIG)

    hud = CursorHUD() if (IS_WIN and not args.no_hud) else None
    if hud:
        hud.visible = CONFIG["cursor_hud"]

    flags = {"quit": False, "toggle_mouse": False, "toggle_preview": False}
    hotkeys = None
    try:
        from pynput import keyboard
        hotkeys = keyboard.GlobalHotKeys({
            "<ctrl>+<alt>+m": lambda: flags.__setitem__("toggle_mouse", True),
            "<ctrl>+<alt>+h": lambda: flags.__setitem__("toggle_preview", True),
            "<ctrl>+<alt>+q": lambda: flags.__setitem__("quit", True),
        })
        hotkeys.start()
    except Exception as e:
        log("hotkeys:", e)

    win = "Hand Mouse"
    show = not args.no_preview
    window_open = False
    print(f"Hand Mouse (Jarvis-Luftmaus) laeuft. Kamera {fw}x{fh}. Ctrl+Alt+Q beendet, Ctrl+Alt+H zeigt die Vorschau.")
    log("start", f"screens={screens.mons}", f"cam={fw}x{fh}")

    t0, last_ts, fps, t_fps, last_seen = time.monotonic(), -1, 0.0, time.monotonic(), 0.0
    try:
        while not flags["quit"]:
            frame, seq = cam.read(seq)
            if frame is None:
                continue
            frame = cv2.flip(frame, 1)
            now = time.monotonic()
            ts = max(int((now - t0) * 1000), last_ts + 1)
            last_ts = ts
            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)

            hands = [[(lm.x * fw, lm.y * fh) for lm in hl] for hl in (res.hand_landmarks or [])]
            if hands:
                last_seen = now
                i = engine.pick_primary(hands)
                hands.insert(0, hands.pop(i))                      # primary (closer) hand first
                engine.update(hands[0], now)
            else:
                engine.hand_lost(now)                              # like Jarvis: no hand -> button up at once

            if flags["toggle_mouse"]:
                flags["toggle_mouse"] = False
                engine.set_enabled(not engine.enabled, engine.last_t)
            if flags["toggle_preview"]:
                flags["toggle_preview"] = False
                show = not show

            if hud:
                hud.state = engine.hud_state()

            dt, t_fps = now - t_fps, now
            if dt > 0:
                fps = 0.9 * fps + 0.1 / dt

            if show:
                if not window_open:
                    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
                    try:
                        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
                    except Exception:
                        pass
                    window_open = True
                cv2.imshow(win, draw_preview(cv2, frame, engine, hands, fps, CONFIG))
                k = cv2.waitKey(1) & 0xFF
                changed = True
                if k in (ord("q"), 27):
                    break
                elif k == ord("p"):
                    engine.set_paused(not engine.paused); changed = False
                elif k in (ord("+"), ord("=")):
                    engine.change_sensitivity(1.15)
                elif k == ord("-"):
                    engine.change_sensitivity(1 / 1.15)
                elif k == ord("c"):
                    engine.set_center_here()
                elif k == ord("s"):
                    order = ["current", "all", "main"]
                    CONFIG["screens"] = order[(order.index(CONFIG["screens"]) + 1) % 3] if CONFIG["screens"] in order else "current"
                    screens.refresh()
                    engine.last_hand = 0.0                        # re-pick the screen box on the next frame
                    engine.say({"current": "Bildschirm: aktueller", "all": "Bildschirm: alle", "main": "Bildschirm: Haupt"}[CONFIG["screens"]])
                elif k == ord("o"):
                    CONFIG["cursor_hud"] = not CONFIG["cursor_hud"]
                    if hud:
                        hud.visible = CONFIG["cursor_hud"]
                elif k == ord("h"):
                    show = False; changed = False
                else:
                    changed = False
                if changed:
                    save_settings(CONFIG)
                try:
                    closed = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
                except Exception:
                    closed = True
                if window_open and show and closed:
                    show = False                                   # closed with X -> just hide, keep running
            if not show and window_open:
                try:
                    cv2.destroyWindow(win)                         # already gone if closed with X
                    cv2.waitKey(1)
                except Exception:
                    pass
                window_open = False
    except KeyboardInterrupt:
        pass
    finally:
        engine.hand_lost()                                         # never leave a button stuck
        if hud:
            hud.close()
        if hotkeys:
            hotkeys.stop()
        cam.close()
        landmarker.close()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        log("stop")


def main():
    ap = argparse.ArgumentParser(description="Maus mit der Hand steuern.")
    ap.add_argument("--camera", type=int, default=CONFIG["camera_index"])
    ap.add_argument("--sensitivity", type=float, default=None, help="z.B. 1.5 = empfindlicher")
    ap.add_argument("--no-preview", action="store_true", help="unsichtbar starten (Ctrl+Alt+H zeigt die Vorschau)")
    ap.add_argument("--no-hud", action="store_true", help="kein Ring am Mauszeiger")
    args = ap.parse_args()
    try:
        run(args)
    except SystemExit as e:
        log("exit:", e)
        if e.code and not isinstance(e.code, int):
            print(e.code)
        raise
    except Exception:
        log("CRASH\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
