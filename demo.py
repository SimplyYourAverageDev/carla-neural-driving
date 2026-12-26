#!/usr/bin/env python3
"""CARLA 1.0 demo: a neural network drives, and the video shows only the network.

LEAD TransFuser v6 (pretrained) drives the ego vehicle from the leaderboard SENSORS
inputs (see lead_driver.py). Every pixel of the output is either something the
network was fed this step (its three stitched 384x384 cameras, its LiDAR raster,
radar returns, the sparse GPS target points, its speedometer) or something it
predicted (path, waypoints, target speed, boxes, BEV / perspective semantics,
depth). No simulator ground truth is drawn. The simulator pose is used only by the
evaluator that decides when the clip ends, and for the final stats on stdout.

Main process: tick (20 Hz, the rate the model was trained at), run the network,
snapshot its inputs/outputs into numpy. A process pool draws frames; ffmpeg
(NVENC) encodes them in order.
"""

import argparse
import collections
import concurrent.futures
import math
import os
import multiprocessing as mp
import queue
import random
import subprocess
import threading
import time

import cv2
import numpy as np

import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner

W, H = 1920, 1080
FPS = 20                      # sim rate = video rate
TILE = 640                    # each 384x384 input camera is shown at 640x640
FF_AFTER = 2 * FPS            # standstill frames before the 3x fast-forward kicks in

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_B = cv2.FONT_HERSHEY_DUPLEX
ACCENT = (255, 200, 40)       # BGR
ROUTE_C = (240, 240, 0)       # cyan
WP_C = (40, 80, 255)
TP_C = (0, 230, 255)


def bgr(r, g, b):
    return (b, g, r)


# LEAD's own colour tables (lead/policy/transfuser/visualization/colors.py), as BGR
BEV_COLORS = np.array([bgr(*c) for c in (
    (0, 0, 0), (250, 250, 250), (255, 255, 0), (160, 160, 0), (15, 60, 255), (0, 255, 0),
    (255, 0, 0), (255, 0, 255), (255, 0, 0), (0, 255, 0), (255, 0, 0), (0, 0, 255))], np.uint8)
BEV_COLORS[0] = (30, 26, 24)
BEV_COLORS[1] = (92, 88, 84)       # road: dimmed so overlays stay readable
SEM_COLORS = np.array([bgr(*c) for c in (
    (70, 70, 70), (31, 119, 180), (128, 64, 128), (250, 170, 30), (0, 255, 60),
    (157, 234, 50), (255, 0, 0), (255, 255, 0), (125, 0, 0), (220, 20, 60))], np.uint8)
BOX_CLASSES = {  # class id -> (label, BGR, height m, drawn as ground plate)
    0: ("CAR", (255, 110, 30), 1.5, False),
    1: ("PED", (60, 255, 60), 1.8, False),
    2: ("LIGHT", (60, 60, 255), 0.05, True),
    3: ("STOP", (160, 160, 250), 0.05, True),
    4: ("EMERGENCY", (200, 60, 255), 1.8, False),
    5: ("OBSTACLE", (40, 220, 255), 0.8, False),
    6: ("BIKE", (60, 60, 255), 1.7, False),
}
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]

# ---------------------------------------------------------------- UI bits ---


def darken(img, x, y, w, h, a=0.6):
    sub = img[y:y + h, x:x + w]
    cv2.convertScaleAbs(sub, dst=sub, alpha=1 - a)  # in place on the uint8 view


def titled(img, x, y, w, h, title, right_text=None):
    """Panel chrome; content goes at (x, y+26) with size (w, h)."""
    darken(img, x, y, w, h + 26, 0.88)
    cv2.line(img, (x, y + 25), (x + w - 1, y + 25), ACCENT, 1)
    cv2.putText(img, title, (x + 10, y + 18), FONT, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    if right_text:
        (tw, _), _ = cv2.getTextSize(right_text, FONT, 0.43, 1)
        cv2.putText(img, right_text, (x + w - tw - 10, y + 18), FONT, 0.43, ACCENT, 1, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x + w - 1, y + h + 25), (110, 110, 110), 1)


def label(img, text, org, color, scale=0.5):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    x, y = int(org[0]), int(org[1])
    x0, y0 = max(x - 3, 0), max(y - th - 5, 0)
    x1, y1 = min(x + tw + 3, img.shape[1]), min(y + 4, img.shape[0])
    if x1 > x0 and y1 > y0:
        darken(img, x0, y0, x1 - x0, y1 - y0, 0.6)
    cv2.putText(img, text, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def bar(img, x, y, w, h, frac, color, centered=False):
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 70, 70), -1)
    if centered:
        cx = x + w // 2
        e = cx + int(frac * w / 2)
        cv2.rectangle(img, (min(cx, e), y), (max(cx, e), y + h), color, -1)
        cv2.line(img, (cx, y - 2), (cx, y + h + 2), (200, 200, 200), 1)
    else:
        cv2.rectangle(img, (x, y), (x + int(max(0, min(frac, 1)) * w), y + h), color, -1)


def plot(img, x, y, w, h, series, lo, hi, colors, title):
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), 1)
    for s, c in zip(series, colors):
        if len(s) < 2:
            continue
        arr = np.array(s, np.float32)
        xs = x + np.linspace(0, w, len(arr))
        ys = y + h - (np.clip(arr, lo, hi) - lo) / (hi - lo) * h
        cv2.polylines(img, [np.c_[xs, ys].astype(np.int32)], False, c, 2, cv2.LINE_AA)
    cv2.putText(img, title, (x + 6, y + 16), FONT, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

# ------------------------------------------- ego frame -> input cameras ---


class InputCams:
    """Projects ego-frame points (x fwd, y right, z up, m) into the stitched camera view."""

    def __init__(self, specs):
        self.cams = specs  # [(x, y, z, yaw_deg, fov)] left, front, right

    def to_cam(self, pts, i):
        cx, cy, cz, yaw, _ = self.cams[i]
        pts = np.asarray(pts, np.float64)
        dx, dy = pts[..., 0] - cx, pts[..., 1] - cy
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        return np.stack([dx * c + dy * s, -dx * s + dy * c, pts[..., 2] - cz], -1)

    def proj(self, pc, i):
        """camera coords (fwd, right, up) -> pixel in the stitched TILE-scaled image."""
        f = TILE / 2 / math.tan(math.radians(self.cams[i][4]) / 2)
        return np.stack([i * TILE + TILE / 2 + f * pc[..., 1] / pc[..., 0], TILE / 2 - f * pc[..., 2] / pc[..., 0]], -1)

    def segments(self, a, b, i, near=0.3):
        """Ego-frame segments (N, 3) -> tile-local pixel segments (M, 2, 2), clipped to fwd >= near."""
        pa, pb = self.to_cam(a, i), self.to_cam(b, i)
        keep = (pa[:, 0] >= near) | (pb[:, 0] >= near)
        pa, pb = pa[keep], pb[keep]
        da = pa[:, 0] < near  # move the behind-camera end onto the near plane
        t = ((near - pa[:, 0]) / np.where(da, pb[:, 0] - pa[:, 0], 1.0))[:, None]
        pa = np.where(da[:, None], pa + (pb - pa) * t, pa)
        db = pb[:, 0] < near
        t = ((near - pb[:, 0]) / np.where(db, pa[:, 0] - pb[:, 0], 1.0))[:, None]
        pb = np.where(db[:, None], pb + (pa - pb) * t, pb)
        if not len(pa):
            return np.zeros((0, 2, 2))
        u = np.stack([self.proj(pa, i), self.proj(pb, i)], 1) - [i * TILE, 0]
        return u[np.abs(u).reshape(len(u), 4).max(1) < 1e5]


def box_corners(b, height):
    """8 ego-frame corners of a predicted box row (x, y, half-length, half-width, yaw, ...)."""
    x, y, hl, hw, yaw = b[:5]
    c, s = math.cos(yaw), math.sin(yaw)
    ground = [(x + sx * hl * c - sy * hw * s, y + sx * hl * s + sy * hw * c)
              for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return np.array([[gx, gy, 0.0] for gx, gy in ground] + [[gx, gy, height] for gx, gy in ground])


def draw_main(img, cams, s):
    """Network predictions drawn onto its own (upscaled) input cameras."""
    tiles = range(len(cams.cams))
    # -- predicted route as a ground ribbon (densified), fading with distance
    route = s["route"]
    if route is not None and len(route) > 1:
        r = np.r_[[[0.0, 0.0]], route]
        seg = np.linalg.norm(np.diff(r, axis=0), axis=1)
        acc = np.r_[0, np.cumsum(seg)]
        t = np.arange(0, acc[-1], 0.4)
        dense = np.c_[np.interp(t, acc, r[:, 0]), np.interp(t, acc, r[:, 1])]
        tang = np.gradient(dense, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
        nrm = np.c_[-tang[:, 1], tang[:, 0]]
        left = np.c_[dense - nrm * 0.85, np.full(len(dense), 0.05)]
        right = np.c_[dense + nrm * 0.85, np.full(len(dense), 0.05)]
        over = img.copy()
        for i in tiles:
            pl, pr = cams.to_cam(left, i), cams.to_cam(right, i)
            ok = (pl[:, 0] > 0.5) & (pr[:, 0] > 0.5)
            ul, ur = cams.proj(pl, i), cams.proj(pr, i)
            sub_x0 = i * TILE
            for k in range(len(dense) - 1):
                if ok[k] and ok[k + 1]:
                    q = np.array([ul[k], ul[k + 1], ur[k + 1], ur[k]])
                    if np.abs(q).max() > 1e5:
                        continue
                    roi = over[:, sub_x0:sub_x0 + TILE]
                    cv2.fillConvexPoly(roi, (q - [sub_x0, 0]).astype(np.int32), ROUTE_C, cv2.LINE_AA)
        cv2.addWeighted(over, 0.45, img, 0.55, 0, dst=img)

    def segments3d(sa, sb, color, th):
        for i in tiles:
            u = cams.segments(sa, sb, i)
            if len(u):
                cv2.polylines(img[:, i * TILE:(i + 1) * TILE], list(u.astype(np.int32)), False, color, th, cv2.LINE_AA)

    def polyline3d(pts, color, th):
        segments3d(pts[:-1], pts[1:], color, th)

    def point3d(p, fn):
        for i in tiles:
            pc = cams.to_cam(np.array([p]), i)
            if pc[0, 0] < 0.5:
                continue
            u = cams.proj(pc, i)[0]
            if i * TILE <= u[0] < (i + 1) * TILE and 0 <= u[1] < TILE:
                roi = img[:, i * TILE:(i + 1) * TILE]
                fn(roi, (int(u[0] - i * TILE), int(u[1])), pc[0, 0])

    # -- predicted waypoints (2 s horizon at 4 Hz)
    wps = s["waypoints"]
    if wps is not None:
        polyline3d(np.c_[np.r_[[[0, 0]], wps], np.full(len(wps) + 1, 0.05)], WP_C, 2)
        for k, w in enumerate(wps):
            point3d([w[0], w[1], 0.05], lambda roi, u, d: cv2.circle(roi, u, max(3, int(60 / d)), WP_C, -1, cv2.LINE_AA))
        if np.hypot(*wps[-1]) > 2:
            point3d([wps[-1][0], wps[-1][1], 0.05],
                    lambda roi, u, d: label(roi, "+2.0 s", (u[0] + 8, u[1] - 6), WP_C, 0.5))

    # -- GPS target point (navigation input)
    tp = s["target_points"].get("target_point")
    if tp is not None:
        def pin(roi, u, d):
            top = (u[0], u[1] - int(1500 / max(d, 5)))
            cv2.line(roi, u, top, TP_C, 2, cv2.LINE_AA)
            cv2.circle(roi, top, 7, TP_C, 2, cv2.LINE_AA)
            label(roi, f"GPS target {d:.0f} m", (top[0] + 10, top[1] + 4), TP_C, 0.48)
        point3d([tp[0], tp[1], 0.0], pin)

    # -- predicted boxes
    for b in s["boxes"]:
        name, col, h, plate = BOX_CLASSES.get(int(b[7]), ("?", (200, 200, 200), 1.0, False))
        corners = box_corners(b, h)
        e = np.array(EDGES[:4] if plate else EDGES)
        segments3d(corners[e[:, 0]], corners[e[:, 1]], col, 2)
        txt = f"{name} {b[8]:.2f}"
        if int(b[7]) in (0, 1, 4, 6) and abs(b[5]) > 0.5:
            txt += f"  {b[5] * 3.6:.0f} km/h"
        point3d([b[0], b[1], h + 0.4], lambda roi, u, d: label(roi, txt, (u[0] - 30, u[1]), col, 0.48))


def bev_px(x, y):
    """ego (x fwd, y right) -> 384x384 BEV canvas; x in [-32, 64], y in [-40, 40], 4 px/m."""
    return 32 + (y + 40) * 4, (64 - x) * 4


def bev_canvas(grid, colors):
    """LEAD's raw BEV grid (rows = y, cols = x) -> forward-up 384x384 canvas."""
    img = np.full((384, 384, 3), 18, np.uint8)
    img[:, 32:352] = np.rot90(colors[grid])
    return img


def draw_ego(img):
    x0, y0 = bev_px(2.45, -1.06)
    x1, y1 = bev_px(-2.45, 1.06)
    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 255), -1)


def draw_bev(s):
    img = bev_canvas(s["bev_semantic"], BEV_COLORS)
    for b in s["boxes"]:
        _, col, _, _ = BOX_CLASSES.get(int(b[7]), ("?", (200, 200, 200), 1.0, False))
        pts = np.array([bev_px(x, y) for x, y, _ in box_corners(b, 0)[:4]], np.int32)
        cv2.polylines(img, [pts], True, col, 2, cv2.LINE_AA)
    rd = s["radar_detections"]
    if rd is not None:
        for x, y, v, valid in rd:
            if valid > 0.5:
                u = tuple(int(c) for c in bev_px(x, y))
                cv2.drawMarker(img, u, (40, 40, 255), cv2.MARKER_TILTED_CROSS, 9, 2, cv2.LINE_AA)
    if s["route"] is not None:
        cv2.polylines(img, [np.array([bev_px(x, y) for x, y in s["route"]], np.int32)], False, ROUTE_C, 3, cv2.LINE_AA)
    if s["waypoints"] is not None:
        for x, y in s["waypoints"]:
            cv2.circle(img, tuple(int(c) for c in bev_px(x, y)), 3, WP_C, -1, cv2.LINE_AA)
    for k, rad in (("previous_target_point", 4), ("target_point", 7), ("next_target_point", 4)):
        p = s["target_points"].get(k)
        if p is not None:
            u = np.clip(np.array(bev_px(*p)), 4, 380).astype(int)
            cv2.circle(img, tuple(u), rad, TP_C, 2, cv2.LINE_AA)
    draw_ego(img)
    return img


def draw_lidar(s):
    g = np.clip(s["lidar_input"] * 1.6, 0, 1)
    heat = cv2.applyColorMap((g * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat[g == 0] = (18, 18, 18)
    img = np.full((384, 384, 3), 18, np.uint8)
    img[:, 32:352] = np.rot90(heat)
    ri = s["radar_input"]
    if ri is not None:
        for x, y in ri[:, :2]:
            if x or y:
                cv2.circle(img, tuple(int(c) for c in bev_px(x, y)), 2, (60, 255, 60), -1, cv2.LINE_AA)
    draw_ego(img)
    return img


def depth_vis(d):
    d = np.asarray(d, np.float32)
    inv = np.clip(1.0 - np.log1p(np.clip(d, 0, None)) / np.log1p(_W["depth_max"]), 0, 1)
    return cv2.applyColorMap((inv * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)

# ------------------------------------------------------- render workers ---


_W = {}


def worker_init(static):
    cv2.setNumThreads(1)
    _W.update(static)
    _W["cams"] = InputCams(static["cam_specs"])


def render_frame(s):
    img = np.zeros((H, W, 3), np.uint8)
    main = cv2.resize(cv2.cvtColor(s["rgb_input"], cv2.COLOR_RGB2BGR), (3 * TILE, TILE), interpolation=cv2.INTER_CUBIC)
    draw_main(main, _W["cams"], s)
    img[:TILE] = main
    for i in (1, 2):
        cv2.line(img, (i * TILE, 0), (i * TILE, TILE - 1), (20, 20, 20), 2)
    # header
    darken(img, 0, 0, W, 34, 0.7)
    cv2.putText(img, "WHAT THE NETWORK SEES", (14, 23), FONT_B, 0.62, ACCENT, 1, cv2.LINE_AA)
    cv2.putText(img, "its 3 input cameras (384x384 each, left / front / right)  +  what it predicts:",
                (290, 23), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    x = 1000
    for txt, col in (("path", ROUTE_C), ("2 s waypoints", WP_C), ("detections", (255, 110, 30)), ("GPS route target", TP_C)):
        cv2.rectangle(img, (x, 12), (x + 14, 24), col, -1)
        cv2.putText(img, txt, (x + 20, 23), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        x += 40 + cv2.getTextSize(txt, FONT, 0.5, 1)[0][0]

    y0 = TILE + 8
    x0 = 8
    titled(img, x0, y0, 384, 384, "PREDICTED BEV", "x = radar head")
    img[y0 + 26:y0 + 410, x0:x0 + 384] = draw_bev(s)
    x0 += 392
    titled(img, x0, y0, 384, 384, "LIDAR INPUT  (2 sensors)", "green = radar input")
    img[y0 + 26:y0 + 410, x0:x0 + 384] = draw_lidar(s)
    x0 += 392
    titled(img, x0, y0, 576, 384, "PREDICTED SEMANTICS + DEPTH  (from cameras)")
    img[y0 + 26:y0 + 218, x0:x0 + 576] = SEM_COLORS[cv2.resize(s["semantic"], (576, 192), interpolation=cv2.INTER_NEAREST)]
    img[y0 + 218:y0 + 410, x0:x0 + 576] = depth_vis(cv2.resize(np.asarray(s["depth"], np.float32), (576, 192),
                                                               interpolation=cv2.INTER_AREA))
    x0 += 584
    hud(img, x0, y0, W - 8 - x0, 384, s)
    if s["ff"]:
        (tw, _), _ = cv2.getTextSize(">> 3x  WAITING", FONT_B, 0.9, 2)
        darken(img, W // 2 - tw // 2 - 14, 46, tw + 28, 44, 0.75)
        cv2.putText(img, ">> 3x  WAITING", (W // 2 - tw // 2, 78), FONT_B, 0.9, ACCENT, 2, cv2.LINE_AA)
    return img.tobytes()


def hud(img, x, y, w, h, s):
    titled(img, x, y, w, h, "NETWORK OUTPUT -> CONTROL", f"{s['net_ms']:.0f} ms / step")
    cy = y + 26
    cv2.putText(img, "NEURAL NET DRIVING", (x + 12, cy + 30), FONT_B, 0.72, (90, 255, 90), 1, cv2.LINE_AA)
    cv2.putText(img, "LEAD TransFuser v6, ResNet-34", (x + 12, cy + 52), FONT, 0.44, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(img, f"{s['speed'] * 3.6:3.0f}", (x + 10, cy + 112), FONT_B, 1.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "km/h (measured)", (x + 120, cy + 90), FONT, 0.43, (170, 170, 170), 1, cv2.LINE_AA)
    ts = s["target_speed"]
    cv2.putText(img, f"target {ts * 3.6:.0f} km/h" if ts is not None else "target -", (x + 120, cy + 112),
                FONT, 0.55, ACCENT, 1, cv2.LINE_AA)
    for i, (k, val, frac, col, cen) in enumerate((
            ("steer", f"{s['steer']:+.2f}", s["steer"], ACCENT, True),
            ("throttle", f"{s['throttle']:.2f}", s["throttle"], (90, 255, 90), False),
            ("brake", f"{s['brake']:.2f}", s["brake"], (60, 60, 255), False))):
        yy = cy + 132 + i * 20
        cv2.putText(img, k, (x + 12, yy + 9), FONT, 0.43, (180, 180, 180), 1, cv2.LINE_AA)
        bar(img, x + 86, yy, 150, 9, frac, col, centered=cen)
        cv2.putText(img, val, (x + 246, yy + 9), FONT, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

    # target-speed distribution (the head the throttle/brake come from)
    probs, classes = s["speed_probs"], s["speed_classes"]
    bx, by, bw, bh = x + 310, cy + 96, w - 322, 92
    cv2.putText(img, "target speed head (km/h)", (bx, cy + 84), FONT, 0.42, (190, 190, 190), 1, cv2.LINE_AA)
    if probs is not None:
        n = len(probs)
        cw = bw / n
        for i, (p, c) in enumerate(zip(probs, classes)):
            x0 = int(bx + i * cw + 2)
            top = int(by + bh - p * bh)
            col = (60, 60, 255) if i == 0 else ACCENT
            cv2.rectangle(img, (x0, top), (int(x0 + cw - 4), by + bh), col, -1)
            cv2.putText(img, f"{c * 3.6:.0f}", (x0, by + bh + 14), FONT, 0.36, (180, 180, 180), 1, cv2.LINE_AA)

    hist = s["hist"]
    ph = 92
    py = cy + 210
    plot(img, x + 10, py, w - 20, ph, [hist["target"], hist["speed"]], 0, 60,
         [ACCENT, (255, 255, 255)], "speed (white) vs net target speed (blue), km/h, last 10 s")
    lines = ("inputs: 3x RGB 384x384, 2x LiDAR, 4x radar, GNSS + IMU, speedometer,",
             "sparse GPS route points. No map, no HD lanes, no simulator state.",
             f"sim t {s['sim_t']:5.1f} s   |   CARLA 1.0 (UE5)  {_W['map_name']}")
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x + 12, py + ph + 20 + i * 18), FONT, 0.41, (175, 175, 175), 1, cv2.LINE_AA)

# ---------------------------------------------------------------- main ---


def main():
    from lead_driver import NeuralDriver

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/out/demo.mp4")
    ap.add_argument("--ckpt", default="/root/lead_ckpt/resnet34_v1.5.0/seed0")
    ap.add_argument("--frames", type=int, default=2400)
    ap.add_argument("--npcs", type=int, default=15)
    ap.add_argument("--walkers", type=int, default=30)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--min-route", type=float, default=350)
    ap.add_argument("--max-route", type=float, default=650)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stuck-end", type=float, default=40.0, help="end the clip after this many s stopped")
    ap.add_argument("--pipeline", action="store_true",
                    help="start the next tick while the net runs (one frame = 50 ms of control latency)")
    ap.add_argument("--compile", default="reduce-overhead", help="torch.compile mode for the net forward ( = eager)")
    ap.add_argument("--camera-profile", default="", help="CARLA 1.0 post_process_profile for the net's cameras "
                    "(empty: server default, AutomotiveHDR)")
    ap.add_argument("--fast", action="store_true", help="enable custom Triton GPU LiDAR/RANSAC/CenterNet & async sensor parsing")
    ap.add_argument("--no-gpu-ransac", action="store_true", help="with --fast, keep CPU Numba RANSAC instead of Triton GPU RANSAC")
    ap.add_argument("--gpu-render", action="store_true", help="render 1080p dashboard on GPU with Triton kernels + NV12 NVENC")
    ap.add_argument("--nvenc-mode", default="auto", choices=("auto", "pynv", "ffmpeg-nv12"),
                    help="GPU video writer backend when --gpu-render is set")
    ap.add_argument("--no-rt", action="store_true", help="set use_ray_tracing=False on the net's RGB cameras")
    ap.add_argument("--dlss", type=float, default=0.0, help="enable DLSS Super Resolution at this screen percentage (e.g. 50; 0=off)")
    ap.add_argument("--two-cam-reproj", action="store_true", help="render 2 wide CARLA cameras and synthesize 3 LEAD views via Triton GPU homography")
    ap.add_argument("--no-video", action="store_true", help="skip frame rendering/encoding (benchmark sim + agent only)")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    random.seed(args.seed)

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(120.0)
    world = client.get_world()
    wmap = world.get_map()
    map_name = wmap.name.split("/")[-1]
    weather = world.get_weather()
    weather.cloudiness = 15.0
    weather.precipitation = 0.0
    weather.sun_altitude_angle = 40.0
    weather.sun_azimuth_angle = 210.0
    world.set_weather(weather)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / FPS
    world.apply_settings(settings)
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_global_distance_to_leading_vehicle(2.5)

    actors, walker_ids, ctrl_ids = [], [], []
    driver = ffmpeg = pool = pending = None
    try:
        bp_lib = world.get_blueprint_library()
        sps = wmap.get_spawn_points()
        grp = GlobalRoutePlanner(wmap, 1.0)
        for _ in range(400):
            a, b = random.sample(sps, 2)
            route = grp.trace_route(a.location, b.location)
            length = sum(route[i][0].transform.location.distance(route[i + 1][0].transform.location)
                         for i in range(len(route) - 1))
            if args.min_route <= length <= args.max_route:
                break
        print(f"route {length:.0f} m", flush=True)

        ego_bp = bp_lib.find("vehicle.lincoln.mkz")  # the vehicle LEAD was trained with
        ego_bp.set_attribute("role_name", "hero")
        ego = world.spawn_actor(ego_bp, a)
        actors.append(ego)

        car_bps = [x for x in bp_lib.filter("vehicle.*")
                   if not x.has_attribute("number_of_wheels") or int(x.get_attribute("number_of_wheels")) == 4]
        others = [sp for sp in sps if sp.location.distance(a.location) > 10]
        random.shuffle(others)
        batch = []
        for sp in others[:args.npcs]:
            bp = random.choice(car_bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", random.choice(bp.get_attribute("color").recommended_values))
            batch.append(carla.command.SpawnActor(bp, sp).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))
        for r in client.apply_batch_sync(batch, True):
            if not r.error:
                actors.append(world.get_actor(r.actor_id))
        try:
            wbps = bp_lib.filter("walker.pedestrian.*")
            wb = []
            for _ in range(args.walkers * 4):
                if len(wb) >= args.walkers:
                    break
                loc = world.get_random_location_from_navigation()
                if loc:
                    loc.z += 1.0
                    bp = random.choice(wbps)
                    if bp.has_attribute("is_invincible"):
                        bp.set_attribute("is_invincible", "false")
                    wb.append(carla.command.SpawnActor(bp, carla.Transform(loc)))
            walker_ids = [r.actor_id for r in client.apply_batch_sync(wb, True) if not r.error]
            cbp = bp_lib.find("controller.ai.walker")
            ctrl_ids = [r.actor_id for r in client.apply_batch_sync(
                [carla.command.SpawnActor(cbp, carla.Transform(), w) for w in walker_ids], True) if not r.error]
            world.tick()
            for cid in ctrl_ids:
                c = world.get_actor(cid)
                c.start()
                c.go_to_location(world.get_random_location_from_navigation())
                c.set_max_speed(1.2 + random.random() * 0.6)
        except Exception as e:
            print("walker spawn failed:", e, flush=True)
        print(f"npcs {len(actors) - 1}, walkers {len(walker_ids)}", flush=True)

        # Evaluator-only sensor: collisions are reported on stdout, never shown to the net.
        collisions = []
        col = world.spawn_actor(bp_lib.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        col.listen(lambda e: collisions.append((e.frame, e.other_actor.type_id)))
        actors.append(col)

        # World setting (not a driving aid): shorter light cycles keep the clip moving.
        for tl in world.get_actors().filter("traffic.traffic_light"):
            tl.set_red_time(4.0)
            tl.set_yellow_time(2.0)
            tl.set_green_time(6.0)

        cam_attrs = {}
        if args.camera_profile:
            cam_attrs["post_process_profile"] = args.camera_profile
        if args.no_rt:
            cam_attrs["use_ray_tracing"] = False
        if args.dlss > 0:
            cam_attrs["enable_dlss"] = True
            cam_attrs["dlss_screen_percentage"] = args.dlss

        driver = NeuralDriver(client, world, ego, route, args.ckpt,
                              camera_attrs=cam_attrs or None,
                              compile_mode=args.compile or None,
                              fast_mode=args.fast,
                              use_gpu_ransac=not args.no_gpu_ransac,
                              two_cam_reproj=args.two_cam_reproj)
        static = {"cam_specs": driver.camera_specs(), "map_name": map_name, "depth_max": 80.0}
        gpu_comp = gpu_writer = None
        if args.no_video:
            pass
        elif args.gpu_render:
            from gpu_compositor import GPUCompositor
            from nvenc_writer import GPUNvencWriter, FFmpegNV12Writer
            gpu_comp = GPUCompositor(static["cam_specs"], map_name, BEV_COLORS, SEM_COLORS, depth_max=80.0)
            if args.nvenc_mode in ("auto", "pynv"):
                try:
                    gpu_writer = GPUNvencWriter(args.out, W, H, FPS)
                    print("video writer: PyNvVideoCodec zero-copy GPU NVENC", flush=True)
                except Exception as e:
                    if args.nvenc_mode == "pynv":
                        raise
                    print(f"PyNvVideoCodec unavailable ({e}), using async FFmpeg NV12 writer", flush=True)
                    gpu_writer = FFmpegNV12Writer(args.out, W, H, FPS)
            else:
                gpu_writer = FFmpegNV12Writer(args.out, W, H, FPS)
                print("video writer: async FFmpeg NV12 GPU pipe", flush=True)
        else:
            pool = mp.get_context("spawn").Pool(args.workers, initializer=worker_init, initargs=(static,))
        for _ in range(10):  # the leaderboard discards the first ticks too
            driver.flush(world.tick())

        if not args.no_video and not args.gpu_render:
            from nvenc_writer import _nvenc_available
            if _nvenc_available():
                vcodec = ["-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq",
                          "-rc", "vbr", "-cq", "19", "-b:v", "0", "-profile:v", "high", "-pix_fmt", "yuv420p"]
            else:
                print("warning: h264_nvenc unavailable in container, falling back to libx264", flush=True)
                vcodec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                          "-profile:v", "high", "-pix_fmt", "yuv420p"]
            ffmpeg = subprocess.Popen(
                ["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *vcodec,
                 "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)

        route_xy = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in route])
        hist = {k: collections.deque(maxlen=FPS * 10) for k in ("speed", "target")}
        t0 = time.time()
        trace = []  # per step: n, speed, target, raw target, P(stop class), throttle, brake, steer
        tick_pool = concurrent.futures.ThreadPoolExecutor(1)

        def tick():
            f = world.tick()
            return f, world.get_snapshot()  # the client's snapshot of frame f, read before the next tick
        prog, moved, stopped, tail, net_ms = 0, 0.0, 0, None, 0.0
        prev = ego.get_location()
        t_wait = t_step = t_rest = t_pred = t_out = 0.0  # main-thread time split, reset every 100 frames

        # Rendered frames go to ffmpeg from a writer thread, in video order: the 6 MB pipe
        # write drops the GIL, so it overlaps the next agent step. The bound is back-pressure.
        in_flight, done_frames = queue.Queue(maxsize=2 * args.workers), [0]
        writer_thread = None
        if ffmpeg is not None:
            def writer():
                while (r := in_flight.get()) is not None:
                    ffmpeg.stdin.write(r.get())
                    done_frames[0] += 1
            writer_thread = threading.Thread(target=writer, daemon=True)
            writer_thread.start()

        pending = tick_pool.submit(tick)
        t_after_warmup = None
        n_after_warmup = 0
        for n in range(args.frames):
            tw = time.time()
            frame, snap_w = pending.result()
            ts = time.time()
            t_wait += ts - tw
            ego_state = snap_w.find(ego.id)
            if args.pipeline:  # this control lands one tick later
                pending = tick_pool.submit(tick)
            control = driver.step(frame, ego_state)
            t_step += time.time() - ts
            net_ms = 0.9 * net_ms + 0.1 * (time.time() - ts) * 1000 if n else (time.time() - ts) * 1000
            tp = time.time()
            ego.apply_control(control)
            gpu_tensors = None
            if args.gpu_render or args.no_video:
                res = driver.prediction_gpu()
                if res is not None:
                    gpu_tensors, p = res
                else:
                    p = None
            else:
                p = driver.prediction()
            t_pred += time.time() - tp
            if not args.pipeline:
                pending = tick_pool.submit(tick)  # next tick renders while we snapshot

            spd = driver.raw["speed"]["speed"]
            if p is None:  # the agent fills its sensor history before the first forward pass
                continue
            if n == 20:
                t_after_warmup = time.time()
                n_after_warmup = n
            trace.append((n, spd, p["target_speed"] or 0.0, p["target_speed_raw"] or 0.0,
                          p["speed_probs"][0] if p["speed_probs"] is not None else np.nan,
                          p["throttle"], p["brake"], p["steer"]))
            hist["speed"].append(spd * 3.6)
            hist["target"].append((p["target_speed"] or 0) * 3.6)
            stopped = stopped + 1 if spd < 0.3 else 0
            ff = stopped > FF_AFTER
            if not args.no_video and not (ff and stopped % 3):
                boxes = p["boxes"] if p["boxes"] is not None else np.zeros((0, 9))
                boxes = boxes[(boxes[:, 2] > 0.1) & (boxes[:, 3] > 0.1)]
                if args.gpu_render:
                    to = time.time()
                    meta = dict(p)
                    meta.update(boxes=boxes, speed=spd, ff=ff, net_ms=net_ms,
                                sim_t=n / FPS, hist={k: list(v) for k, v in hist.items()})
                    nv12 = gpu_comp.render_frame_gpu(
                        gpu_tensors["rgb_chw"], gpu_tensors["bev_logits"], gpu_tensors["lidar_hw"],
                        gpu_tensors["sem_logits"], gpu_tensors["depth_hw"], meta, output_format="nv12",
                    )
                    gpu_writer.write_nv12_gpu(nv12)
                    done_frames[0] = gpu_writer.frames_written
                    t_out += time.time() - to
                else:
                    snap = {k: p[k] for k in ("route", "waypoints", "target_speed", "speed_probs", "speed_classes",
                                              "bev_semantic", "semantic", "target_points", "steer", "throttle",
                                              "brake", "radar_detections", "rgb_input", "lidar_input", "radar_input")}
                    snap.update(boxes=boxes, depth=p["depth"].astype(np.float16), speed=spd, ff=ff, net_ms=net_ms,
                                sim_t=n / FPS, hist={k: list(v) for k, v in hist.items()})
                    to = time.time()
                    in_flight.put(pool.apply_async(render_frame, (snap,)))
                    t_out += time.time() - to

            # ---- evaluator (simulator pose; decides when the clip ends, never drawn)
            loc = ego_state.get_transform().location
            moved += loc.distance(prev)
            prev = loc
            d = np.hypot(*(route_xy[prog:prog + 60] - [loc.x, loc.y]).T)
            prog += int(np.argmin(d))
            remain = len(route_xy) - 1 - prog
            t_rest += time.time() - ts
            if n % 100 == 0:
                sim_fps = (n - n_after_warmup) / max(time.time() - t_after_warmup, 1e-6) if t_after_warmup else n / max(time.time() - t0, 1e-6)
                print(f"frame {n} written {done_frames[0]} v={spd * 3.6:.0f}km/h to_goal={remain}m "
                      f"net={net_ms:.0f}ms sim_fps={sim_fps:.1f} vid_fps={done_frames[0] / max(time.time() - t0, 1e-6):.1f} collisions={len(collisions)} "
                      f"| per frame: tick-wait {t_wait * 10:.0f} ms, agent {t_step * 10:.0f} ms "
                      f"(sensor wait {driver.sensor_wait * 10:.0f}), rest {(t_rest - t_step) * 10:.0f} ms "
                      f"(control+readback {t_pred * 10:.0f}, render+out {t_out * 10:.0f})", flush=True)
                t_wait = t_step = t_rest = t_pred = t_out = driver.sensor_wait = 0.0
            if tail is None and (remain < 5 or stopped > args.stuck_end * FPS):
                print("reached goal" if remain < 5 else "stuck, ending clip", flush=True)
                tail = 2 * FPS
            if tail is not None:
                tail -= 1
                if tail <= 0:
                    break
        if writer_thread is not None:
            in_flight.put(None)
            writer_thread.join()
        if gpu_writer is not None:
            gpu_writer.close()
            done_frames[0] = gpu_writer.frames_written
            gpu_writer = None
        np.save(args.out.rsplit(".", 1)[0] + "_trace.npy", np.array(trace, dtype=np.float64))
        steady_s = time.time() - t_after_warmup if t_after_warmup else time.time() - t0
        steady_n = max(1, n - n_after_warmup) if t_after_warmup else max(1, n)
        print(f"done: {done_frames[0]} frames ({n} sim ticks) in {time.time() - t0:.1f}s "
              f"(steady {steady_n / steady_s:.2f} sim_fps), moved {moved:.0f} m of {length:.0f}, "
              f"collisions {collisions[:10]}", flush=True)
    finally:
        if pending:
            pending.result()
        if pool:
            pool.terminate()
        if gpu_writer:
            gpu_writer.close()
        if ffmpeg:
            ffmpeg.stdin.close()
            ffmpeg.wait()
        if driver:
            driver.destroy()
        client.apply_batch([carla.command.DestroyActor(x) for x in ctrl_ids + walker_ids])
        for x in actors:
            if x.is_alive:
                x.destroy()
        s = world.get_settings()
        s.synchronous_mode = False
        s.fixed_delta_seconds = None
        world.apply_settings(s)
        tm.set_synchronous_mode(False)


if __name__ == "__main__":
    main()
