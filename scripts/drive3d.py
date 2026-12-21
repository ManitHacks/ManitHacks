#!/usr/bin/env python3
"""3D chase-cam render of a Formula Student driverless car: cone track, LiDAR sweep,
live cone map (SLAM-style inset), planned midline and pure-pursuit lookahead.

usage: drive3d.py OUT_BASENAME [--frames a,b,c]   (writes OUT.webp / OUT.gif, or test PNGs)
"""
import math
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from scipy.interpolate import CubicSpline

OUT = sys.argv[1]
TEST = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 and sys.argv[2] == "--frames" else None

W, H, SS = 960, 420, 2
RW, RH = W * SS, H * SS
N, FRAME_MS = 180, 50
FOCAL = 650.0 * SS
NEAR = 0.15

MENLO = "/System/Library/Fonts/Menlo.ttc"
F_SM = ImageFont.truetype(MENLO, 11, index=0)
F_MD = ImageFont.truetype(MENLO, 12, index=0)
F_BD = ImageFont.truetype(MENLO, 12, index=1)

SKY_TOP = np.array([3, 5, 10.0])
HORIZON = np.array([16, 28, 50.0])
GROUND_FAR = np.array([10, 16, 28.0])
GROUND_NEAR = np.array([4, 6, 10.0])
GRID = np.array([30, 56, 96.0])
CYAN = (56, 189, 248)
VIOLET = (167, 139, 250)
WHITE = (230, 237, 243)
MUTED = (125, 133, 144)
CONE_COL = {"b": ((37, 99, 235), (235, 240, 245)), "y": ((250, 204, 21), (20, 20, 20)), "o": ((249, 115, 22), (235, 240, 245))}

# ───────────────────────────── track ─────────────────────────────
ctrl = np.array([(0, 0), (16, 0), (26, 3), (31, 11), (28, 20), (19, 23), (12, 19), (6, 24), (2, 33),
                 (-8, 35), (-16, 28), (-16, 16), (-10, 7)], float) * 1.45
P = np.vstack([ctrl, ctrl[:1]])
d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
spx, spy = CubicSpline(d, P[:, 0], bc_type="periodic"), CubicSpline(d, P[:, 1], bc_type="periodic")
uu = np.linspace(0, d[-1], 20000, endpoint=False)
seg = np.hypot(np.diff(np.r_[spx(uu), spx(uu[:1])]), np.diff(np.r_[spy(uu), spy(uu[:1])]))
su = np.r_[0, np.cumsum(seg)]
LT = su[-1]
DS = 0.05
S = np.arange(0, LT, DS)
U = np.interp(S, su, np.r_[uu, d[-1]])
X, Y = spx(U), spy(U)
dX, dY, ddX, ddY = spx(U, 1), spy(U, 1), spx(U, 2), spy(U, 2)
PSI = np.arctan2(dY, dX)
PSIU = np.unwrap(PSI)
TURN = round((PSIU[-1] - PSIU[0]) / (2 * math.pi)) * 2 * math.pi
KAP = (dX * ddY - dY * ddX) / np.power(dX * dX + dY * dY, 1.5)
NS = len(S)


def at(s):
    i = int(round((s % LT) / DS)) % NS
    return X[i], Y[i], PSI[i], KAP[i]


# cones: blue left, yellow right, orange pair at the start line
HALF_W = 1.65
n_pairs = int(round(LT / 3.2))
cones = []  # (x, y, kind, pair_index)
pair_s = []
for j in range(n_pairs):
    s = j * LT / n_pairs
    x, y, psi, _ = at(s)
    nx, ny = -math.sin(psi), math.cos(psi)
    kl, kr = ("o", "o") if j == 0 else ("b", "y")
    cones.append((x + HALF_W * nx, y + HALF_W * ny, kl, j))
    cones.append((x - HALF_W * nx, y - HALF_W * ny, kr, j))
    pair_s.append(s)
CONES = np.array([(c[0], c[1]) for c in cones])
KINDS = [c[2] for c in cones]
PAIR = np.array([c[3] for c in cones])

# velocity profile (curvature-limited, accel/brake-limited)
A_LAT, A_ACC, A_DEC, VMAX = 8.0, 5.0, 8.0, 15.0
V = np.minimum(VMAX, np.sqrt(A_LAT / np.maximum(np.abs(KAP), 1e-4)))
for _ in range(2):
    for i in range(NS):
        V[i] = min(V[i], math.sqrt(V[i - 1] ** 2 + 2 * A_ACC * DS))
for _ in range(2):
    for i in range(NS - 1, -1, -1):
        V[i] = min(V[i], math.sqrt(V[(i + 1) % NS] ** 2 + 2 * A_DEC * DS))
TT = np.r_[0, np.cumsum(DS / V)]
T = TT[-1]
SK = [float(np.interp(k * T / N, TT, np.r_[S, LT])) for k in range(N)]


def heading_t(t):
    lap = math.floor(t / T)
    s = float(np.interp(t - lap * T, TT, np.r_[S, LT]))
    return float(np.interp(s, S, PSIU)) + lap * TURN


# lagged camera yaw (steady state, periodic)
TAU, DT = 0.22, 0.004
psi_c = heading_t(0.0)
lag = [0.0] * N
t = 0.0
k_next = 0
while t < 3 * T:
    psi_c += (heading_t(t) - psi_c) * DT / TAU
    if t >= 2 * T and k_next < N and t >= 2 * T + k_next * T / N:
        lag[k_next] = psi_c - heading_t(t)
        k_next += 1
    t += DT

print(f"track {LT:.1f} m, min radius {1 / np.abs(KAP).max():.1f} m, lap {T:.1f} s, {len(cones)} cones")

# ───────────────────────────── car mesh ─────────────────────────────
BODY, DARK, ACCENT, HOOP = (38, 48, 66), (16, 20, 28), (56, 189, 248), (150, 160, 175)
TIRE, RIM = (14, 14, 17), (110, 118, 130)
PLATE = (26, 62, 96)


def box(x0, x1, y0, y1, z0, z1, col, top=None):
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    quads = [((0, 1, 2, 3), col), ((4, 5, 6, 7), top or col), ((0, 1, 5, 4), col), ((1, 2, 6, 5), col), ((2, 3, 7, 6), col), ((3, 0, 4, 7), col)]
    return [([v[i] for i in q], c) for q, c in quads]


def frustum(xa, wa, za0, za1, xb, wb, zb0, zb1, col, top=None):
    a = [(xa, -wa, za0), (xa, wa, za0), (xa, wa, za1), (xa, -wa, za1)]
    b = [(xb, -wb, zb0), (xb, wb, zb0), (xb, wb, zb1), (xb, -wb, zb1)]
    faces = [(a, col), (b, col)]
    for i in range(4):
        faces.append(([a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]], top if (i == 2 and top) else col))
    return faces


def cyl_z(cx, cy, z0, z1, r, col, n=12):
    a = [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n), z0) for i in range(n)]
    b = [(p[0], p[1], z1) for p in a]
    return [(a, col), (b, col)] + [([a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]], col) for i in range(n)]


def part(faces, emissive=False):
    pts = np.array([p for f, _ in faces for p in f])
    return {"faces": [(np.array(f, float), c) for f, c in faces], "center": pts.mean(0), "emissive": emissive}


STATIC_PARTS = [
    part(box(-1.05, 1.0, -0.42, 0.42, 0.04, 0.10, DARK)),
    part(frustum(0.55, 0.26, 0.10, 0.52, 1.50, 0.09, 0.10, 0.26, BODY, top=ACCENT)),
    part(box(-0.35, 0.55, -0.28, 0.28, 0.10, 0.55, BODY)),
    part(box(-0.65, 0.30, 0.28, 0.60, 0.10, 0.42, BODY, top=(36, 120, 160))),
    part(box(-0.65, 0.30, -0.60, -0.28, 0.10, 0.42, BODY, top=(36, 120, 160))),
    part(frustum(-0.30, 0.25, 0.10, 0.62, -1.05, 0.14, 0.10, 0.36, BODY)),
    part(box(-0.34, -0.28, 0.17, 0.22, 0.50, 1.00, HOOP)),
    part(box(-0.34, -0.28, -0.22, -0.17, 0.50, 1.00, HOOP)),
    part(box(-0.34, -0.28, -0.22, 0.22, 0.95, 1.02, HOOP)),
    part(box(-0.37, -0.25, -0.08, 0.08, 1.02, 1.10, DARK)),
    part(box(1.22, 1.62, -0.70, 0.70, 0.05, 0.10, DARK)),
    part(box(1.16, 1.36, -0.68, 0.68, 0.12, 0.17, DARK)),
    part(box(1.15, 1.65, 0.66, 0.70, 0.04, 0.30, PLATE)),
    part(box(1.15, 1.65, -0.70, -0.66, 0.04, 0.30, PLATE)),
    part(box(-1.15, -1.04, -0.04, 0.04, 0.34, 0.82, DARK)),
    part(box(-1.38, -1.02, -0.52, 0.52, 0.80, 0.84, DARK)),
    part(box(-1.32, -1.10, -0.52, 0.52, 0.90, 0.95, DARK)),
    part(box(-1.40, -1.00, 0.52, 0.55, 0.58, 1.00, PLATE)),
    part(box(-1.40, -1.00, -0.55, -0.52, 0.58, 1.00, PLATE)),
    part(cyl_z(1.52, 0.0, 0.10, 0.20, 0.06, (20, 22, 28))),
    part(cyl_z(1.52, 0.0, 0.20, 0.235, 0.062, CYAN), emissive=True),
    part(cyl_z(1.52, 0.0, 0.235, 0.25, 0.055, (20, 22, 28))),
]
WHEELS = [(0.78, 0.62, 0.20, True), (0.78, -0.62, 0.20, True), (-0.77, 0.62, 0.22, False), (-0.77, -0.62, 0.22, False)]
WR = 0.235
ARMS = [((0.45, s * 0.26, z0), (0.78, s * 0.52, z1)) for s in (1, -1) for z0, z1 in ((0.18, 0.14), (0.40, 0.32))] + \
       [((-0.55, s * 0.30, z0), (-0.77, s * 0.50, z1)) for s in (1, -1) for z0, z1 in ((0.18, 0.14), (0.38, 0.32))]


def wheel_part(cx, cy, w, steer):
    n = 16
    outer = 1 if cy > 0 else -1
    ring = lambda yy, r: [(r * math.cos(2 * math.pi * i / n), yy, WR + r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    a, b = ring(-w / 2, WR), ring(w / 2, WR)
    faces = [(a, TIRE), (b, TIRE)] + [([a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]], TIRE) for i in range(n)]
    faces.append((ring(outer * (w / 2 + 0.004), 0.15), RIM))
    c, s_ = math.cos(steer), math.sin(steer)
    out = []
    for f, col in faces:
        f = np.array(f, float)
        x, y = f[:, 0] * c - f[:, 1] * s_, f[:, 0] * s_ + f[:, 1] * c
        out.append((np.stack([x + cx, y + cy, f[:, 2]], 1), col))
    return {"faces": out, "center": np.array([cx, cy, WR]), "emissive": False}


LIGHT = np.array([-0.35, 0.45, 0.82])
LIGHT /= np.linalg.norm(LIGHT)

# ───────────────────────────── camera helpers ─────────────────────────────


class Cam:
    def __init__(self, C, yaw, pitch):
        self.C = np.asarray(C, float)
        self.f = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)])
        self.r = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        self.u = np.cross(self.r, self.f)
        self.horizon = RH / 2 - FOCAL * math.tan(pitch)

    def cam(self, P):
        d = np.asarray(P, float) - self.C
        return np.stack([d @ self.r, d @ self.u, d @ self.f], -1)

    @staticmethod
    def proj(pc):
        pc = np.asarray(pc, float)
        return np.stack([RW / 2 + FOCAL * pc[..., 0] / pc[..., 2], RH / 2 - FOCAL * pc[..., 1] / pc[..., 2]], -1)


def clip_near(pc):
    out, n = [], len(pc)
    for i in range(n):
        a, b = pc[i], pc[(i + 1) % n]
        if a[2] >= NEAR:
            out.append(a)
        if (a[2] >= NEAR) != (b[2] >= NEAR):
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return out


def poly(draw, cam, pts, fill, outline=None, width=1):
    pc = clip_near(cam.cam(pts))
    if len(pc) < 3:
        return
    scr = Cam.proj(np.array(pc))
    draw.polygon([tuple(p) for p in scr], fill=fill, outline=outline, width=width)


def polyline(draw, cam, pts, fill, width, dash=False):
    pc = cam.cam(pts)
    for i in range(len(pc) - 1):
        if dash and i % 2:
            continue
        a, b = pc[i], pc[i + 1]
        if a[2] < NEAR and b[2] < NEAR:
            continue
        if a[2] < NEAR:
            a = a + (NEAR - a[2]) / (b[2] - a[2]) * (b - a)
        if b[2] < NEAR:
            b = b + (NEAR - b[2]) / (a[2] - b[2]) * (a - b)
        sa, sb = Cam.proj(a), Cam.proj(b)
        draw.line([tuple(sa), tuple(sb)], fill=fill, width=width)


def hull(points):
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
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


def mix(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def fog_of(dist):
    return 1 - math.exp(-dist / 30.0)


# ───────────────────────────── per-frame scene ─────────────────────────────
CONE_H, CONE_R = 0.46, 0.16
LIDAR_LOCAL = np.array([1.52, 0.0, 0.22])
LIDAR_RANGE = 18.0
LIDAR_FOV = math.radians(110)
RINGS = np.array([2.2, 2.9, 3.7, 4.7, 5.9, 7.4, 9.2, 11.4, 14.0, 17.2])
AZ = np.radians(np.arange(-110, 110.01, 1.25))
SWEEP_FR = 15
WB = 1.55

ys = np.arange(RH)[:, None]
vy, vx = np.mgrid[0:H, 0:W]
VIGNETTE = (1 - 0.42 * (((vx - W / 2) / (W / 2)) ** 2 * 0.6 + ((vy - H / 2) / (H / 2)) ** 2 * 0.4))[..., None]

mapped = np.zeros(len(cones), bool)


def local_to_world(px, py, psi, p):
    c, s = math.cos(psi), math.sin(psi)
    p = np.asarray(p, float)
    x, y = p[..., 0] * c - p[..., 1] * s + px, p[..., 0] * s + p[..., 1] * c + py
    return np.stack([x, y, p[..., 2]], -1)


def background(cam):
    hy = cam.horizon
    col = np.zeros((RH, 3))
    sky = ys[:, 0] < hy
    tsky = np.clip(ys[:, 0] / max(hy, 1), 0, 1) ** 2.2
    tg = np.clip((ys[:, 0] - hy) / max(RH - hy, 1), 0, 1) ** 0.55
    col[sky] = SKY_TOP + (HORIZON - SKY_TOP) * tsky[sky, None]
    col[~sky] = GROUND_FAR + (GROUND_NEAR - GROUND_FAR) * tg[~sky, None]
    col += np.array([10, 26, 48.0]) * np.exp(-((ys[:, 0] - hy) / (38 * SS)) ** 2)[:, None]
    arr = np.broadcast_to(np.clip(col, 0, 255).astype(np.uint8)[:, None, :], (RH, RW, 3))
    return Image.fromarray(np.ascontiguousarray(arr))


def draw_grid(draw, cam):
    step, ext, segl = 4.0, 64.0, 2.0
    cx, cy = round(cam.C[0] / step) * step, round(cam.C[1] / step) * step
    lines = []
    for k in np.arange(-ext, ext + 0.1, step):
        for t0 in np.arange(-ext, ext, segl):
            lines.append(((cx + k, cy + t0), (cx + k, cy + t0 + segl)))
            lines.append(((cx + t0, cy + k), (cx + t0 + segl, cy + k)))
    L = np.array(lines)
    A = np.concatenate([L[:, 0], np.zeros((len(L), 1))], 1)
    B = np.concatenate([L[:, 1], np.zeros((len(L), 1))], 1)
    ca, cb = cam.cam(A), cam.cam(B)
    mid = (A + B) / 2
    dist = np.hypot(mid[:, 0] - cam.C[0], mid[:, 1] - cam.C[1])
    keep = ((ca[:, 2] > NEAR) | (cb[:, 2] > NEAR)) & (dist < 70)
    for a, b, dd in zip(ca[keep], cb[keep], dist[keep]):
        if a[2] < NEAR:
            a = a + (NEAR - a[2]) / (b[2] - a[2]) * (b - a)
        if b[2] < NEAR:
            b = b + (NEAR - b[2]) / (a[2] - b[2]) * (a - b)
        fg = 1 - math.exp(-dd / 24.0)
        c = GRID + (GROUND_FAR - GRID) * fg
        draw.line([tuple(Cam.proj(a)), tuple(Cam.proj(b))], fill=tuple(int(v) for v in c), width=1 if dd > 12 else 2)


def draw_cone(draw, cam, x, y, kind, boxed, hits):
    big = kind == "o"
    h, r = (CONE_H * 1.3, CONE_R * 1.25) if big else (CONE_H, CONE_R)
    base_c = cam.cam(np.array([x, y, 0.0]))
    if base_c[2] < 0.6:
        return
    dist = float(np.hypot(x - cam.C[0], y - cam.C[1]))
    fg = fog_of(dist)
    body, stripe = CONE_COL[kind]
    fogc = tuple(GROUND_FAR.astype(int))
    body_f, stripe_f = mix(body, fogc, fg), mix(stripe, fogc, fg)
    shade_f = mix(tuple(int(c * 0.62) for c in body), fogc, fg)
    n = 14
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)

    def ring(z, rr):
        pts = np.stack([x + rr * np.cos(ang), y + rr * np.sin(ang), np.full(n, z)], 1)
        return [tuple(p) for p in Cam.proj(cam.cam(pts))]

    sq = 1.05 * r
    poly(draw, cam, [(x - sq, y - sq, 0.0), (x + sq, y - sq, 0.0), (x + sq, y + sq, 0.0), (x - sq, y + sq, 0.0)], mix((25, 25, 30), fogc, fg))
    apex = tuple(Cam.proj(cam.cam(np.array([x, y, h]))))
    base = ring(0.02, r)
    draw.polygon(hull(base + [apex]), fill=body_f)
    # shaded half (away from light)
    la = math.atan2(LIGHT[1], LIGHT[0])
    sh_ang = (ang - la + np.pi) % (2 * np.pi) - np.pi
    shade_pts = [base[i] for i in range(n) if abs(sh_ang[i]) > 1.7]
    if len(shade_pts) >= 2:
        draw.polygon(hull(shade_pts + [apex]), fill=shade_f)
    bands = [(0.30, 0.48)] if not big else [(0.28, 0.40), (0.52, 0.62)]
    for z0, z1 in bands:
        r0, r1 = r * (1 - z0), r * (1 - z1)
        draw.polygon(hull(ring(z0 * h, r0) + ring(z1 * h, r1)), fill=stripe_f)
        draw.polygon(hull(ring(z1 * h, r1) + [apex]), fill=body_f)
        top_shade = [p for i, p in enumerate(ring(z1 * h, r1)) if abs(sh_ang[i]) > 1.7]
        if len(top_shade) >= 2:
            draw.polygon(hull(top_shade + [apex]), fill=shade_f)
    if boxed:
        b = 0.30
        corners = np.array([(x + dx, y + dy, z) for z in (0.0, h + 0.08) for dx, dy in ((-b, -b), (b, -b), (b, b), (-b, b))])
        pc = cam.cam(corners)
        if (pc[:, 2] > NEAR).all():
            sc = [tuple(p) for p in Cam.proj(pc)]
            col = mix(body if kind != "y" else (253, 224, 71), (255, 255, 255), 0.35) + (115,)
            for i in range(4):
                draw.line([sc[i], sc[(i + 1) % 4]], fill=col, width=2)
                draw.line([sc[4 + i], sc[4 + (i + 1) % 4]], fill=col, width=2)
                draw.line([sc[i], sc[4 + i]], fill=col, width=2)
    for p, bright in hits:
        pc = cam.cam(p)
        if pc[2] < NEAR:
            continue
        sx, sy = Cam.proj(pc)
        rr = max(1.6, min(4.0, 6.0 / pc[2] * SS))
        col = mix((120, 200, 255), (255, 255, 255), bright)
        draw.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=col)


def render(k):
    s = SK[k]
    px, py, psi, kap = at(s)
    v = float(np.interp(s, S, V))
    # pure pursuit
    Ld = float(np.clip(2.5 + 0.3 * v, 3.5, 7.5))
    lx, ly, _, _ = at(s + Ld)
    rax, ray = px - 0.77 * math.cos(psi), py - 0.77 * math.sin(psi)
    dxw, dyw = lx - rax, ly - ray
    lxl = dxw * math.cos(psi) + dyw * math.sin(psi)
    lyl = -dxw * math.sin(psi) + dyw * math.cos(psi)
    ld_act = math.hypot(lxl, lyl)
    alpha = math.atan2(lyl, lxl)
    kpp = 2 * math.sin(alpha) / ld_act
    steer = math.atan(WB * kpp)

    # camera on a lagged boom next to the car's rear corner
    psic = psi + lag[k]
    boom = np.array([-5.0, 3.3])
    cxw = px + boom[0] * math.cos(psic) - boom[1] * math.sin(psic)
    cyw = py + boom[0] * math.sin(psic) + boom[1] * math.cos(psic)
    cam = Cam((cxw, cyw, 1.75), psic - math.radians(22), math.radians(12))

    # lidar
    sensor = local_to_world(px, py, psi, LIDAR_LOCAL)
    rel = CONES - sensor[:2]
    rng = np.hypot(rel[:, 0], rel[:, 1])
    brg = (np.arctan2(rel[:, 1], rel[:, 0]) - psi + np.pi) % (2 * np.pi) - np.pi
    seen = (rng < LIDAR_RANGE) & (np.abs(brg) < LIDAR_FOV)
    mapped[seen] = True
    phase = (k % SWEEP_FR) / SWEEP_FR
    sweep = LIDAR_FOV - 2 * LIDAR_FOV * phase  # sweeps left -> right

    def glow_at(az):
        dlt = az - sweep
        dlt = np.where(dlt >= 0, dlt, dlt + 2 * LIDAR_FOV)
        return np.exp(-np.degrees(dlt) / 38.0)

    img = background(cam)
    draw = ImageDraw.Draw(img, "RGBA")
    glow = Image.new("RGB", (RW, RH))
    gdraw = ImageDraw.Draw(glow)
    draw_grid(draw, cam)

    # car shadow
    shadow = Image.new("L", (RW, RH), 0)
    sd = ImageDraw.Draw(shadow)
    fp = local_to_world(px, py, psi, np.array([(-1.4, -0.72, 0.0), (1.7, -0.75, 0.0), (1.7, 0.75, 0.0), (-1.4, 0.72, 0.0)]))
    poly(sd, cam, fp, 170)
    shadow = shadow.filter(ImageFilter.GaussianBlur(9 * SS))
    img = Image.composite(Image.new("RGB", (RW, RH), (0, 0, 0)), img, shadow)
    draw = ImageDraw.Draw(img, "RGBA")

    # scan fan (trailing wedge) on the ground
    for j in range(8):
        a0, a1 = sweep + math.radians(3.5 * j), sweep + math.radians(3.5 * (j + 1))
        if a1 > LIDAR_FOV:
            break
        arc = [sensor[:2] + LIDAR_RANGE * np.array([math.cos(psi + a), math.sin(psi + a)]) for a in np.linspace(a0, a1, 4)]
        pts = [(sensor[0], sensor[1], 0.01)] + [(p[0], p[1], 0.01) for p in arc]
        poly(draw, cam, pts, CYAN + (int(42 * (1 - j / 8)),))
    beam_end = sensor[:2] + LIDAR_RANGE * np.array([math.cos(psi + sweep), math.sin(psi + sweep)])
    polyline(gdraw, cam, np.array([(sensor[0], sensor[1], 0.02), (beam_end[0], beam_end[1], 0.02)]), CYAN, 3 * SS)

    # ground returns with shadows behind cones
    near = seen & (rng < LIDAR_RANGE)
    cb, cr = brg[near], rng[near]
    hw = np.arctan2(CONE_R * 1.1, np.maximum(cr, 0.5))
    occl_rng = np.full(AZ.shape, np.inf)
    if len(cb):
        m = np.abs(AZ[:, None] - cb[None, :]) < hw[None, :]
        occl_rng = np.where(m, cr[None, :], np.inf).min(1)
    g_az = glow_at(AZ)
    npts = 0
    pts_world, pts_meta = [], []
    for R in RINGS:
        ok = R < occl_rng
        a = AZ[ok]
        wx = sensor[0] + R * np.cos(psi + a)
        wy = sensor[1] + R * np.sin(psi + a)
        pts_world.append(np.stack([wx, wy, np.zeros_like(wx)], 1))
        pts_meta.append((np.full(len(a), R), g_az[ok]))
        npts += len(a)
    P3 = np.concatenate(pts_world)
    Rr = np.concatenate([m[0] for m in pts_meta])
    Gg = np.concatenate([m[1] for m in pts_meta])
    pc = cam.cam(P3)
    vis = pc[:, 2] > NEAR
    scr = Cam.proj(pc[vis])
    for (sx, sy), z, R, g in zip(scr, pc[vis, 2], Rr[vis], Gg[vis]):
        if not (-10 < sx < RW + 10 and -10 < sy < RH + 10):
            continue
        t = (R - RINGS[0]) / (RINGS[-1] - RINGS[0])
        base = mix(CYAN, VIOLET, t)
        b = 0.22 + 0.78 * g
        col = mix(tuple(GROUND_FAR.astype(int)), mix(base, (255, 255, 255), max(0, g - 0.7) * 1.6), b)
        rr = max(1.1, min(3.2, 5.0 / z * SS))
        draw.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=col)
        if g > 0.55:
            gdraw.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=mix((0, 0, 0), base, g))

    # planned path through mapped cone pairs ahead + pure pursuit
    jn = int(math.ceil((s % LT) / (LT / n_pairs))) % n_pairs
    s_far = s
    wps = []
    for step in range(n_pairs):
        j = (jn + step) % n_pairs
        sj = s + ((pair_s[j] - s) % LT)
        if sj - s > 22 or not mapped[PAIR == j].all():
            break
        s_far = sj
        wps.append(at(sj))
    if s_far > s + 1:
        ss_ = np.arange(s + 0.6, s_far, 0.5)
        path = np.array([(at(q)[0], at(q)[1], 0.03) for q in ss_])
        polyline(gdraw, cam, path, CYAN, 7 * SS)
        polyline(draw, cam, path, (120, 215, 255, 255), 3 * SS)
        for wx, wy, _, _ in wps:
            pc_ = cam.cam(np.array([wx, wy, 0.03]))
            if pc_[2] > NEAR:
                sx, sy = Cam.proj(pc_)
                rr = max(2.0, min(6.0, 10.0 / pc_[2] * SS))
                draw.ellipse([sx - rr, sy - rr * 0.55, sx + rr, sy + rr * 0.55], outline=(186, 230, 253, 230), width=2)
    # pursuit arc from rear axle to lookahead
    ls = np.linspace(0, ld_act, 24)
    if abs(kpp) < 1e-4:
        ax_, ay_ = ls, np.zeros_like(ls)
    else:
        ax_, ay_ = np.sin(kpp * ls) / kpp, (1 - np.cos(kpp * ls)) / kpp
    arc = local_to_world(rax, ray, psi, np.stack([ax_, ay_, np.full_like(ls, 0.04)], 1))
    polyline(draw, cam, arc, VIOLET + (255,), 2 * SS, dash=True)
    ring_pts = np.array([(lx + 0.32 * math.cos(a), ly + 0.32 * math.sin(a), 0.03) for a in np.linspace(0, 2 * np.pi, 20)])
    poly(draw, cam, ring_pts, VIOLET + (70,), outline=VIOLET + (255,), width=2)
    polyline(draw, cam, np.array([(lx, ly, 0.03), (lx, ly, 0.75)]), VIOLET + (220,), 2)
    polyline(gdraw, cam, np.array([(lx, ly, 0.03), (lx, ly, 0.75)]), VIOLET, 5 * SS)

    # depth-sorted objects: cones and car faces
    items = []
    for ci, (cx_, cy_, kind, _) in enumerate(cones):
        dz = cam.cam(np.array([cx_, cy_, 0.2]))[2]
        if dz < 0.6 or dz > 75:
            continue
        hits = []
        if seen[ci]:
            hwc = math.atan2(CONE_R, rng[ci])
            g = float(glow_at(np.array([brg[ci]]))[0])
            for off in (-0.55, 0.0, 0.55):
                a = psi + brg[ci] + off * hwc
                for zz in (0.07, 0.17, 0.27, 0.37):
                    rr_ = rng[ci] - CONE_R * (1 - zz / CONE_H) * 0.8
                    hits.append((np.array([sensor[0] + rr_ * math.cos(a), sensor[1] + rr_ * math.sin(a), zz]), g))
        boxed = seen[ci] and rng[ci] < 11 and abs(brg[ci]) < math.radians(70)
        items.append((dz, "cone", (cx_, cy_, kind, boxed, hits)))
    parts = list(STATIC_PARTS) + [wheel_part(wx, wy, w, steer if fr else 0.0) for wx, wy, w, fr in WHEELS]
    for pt in parts:
        cw = local_to_world(px, py, psi, pt["center"])
        for f, col in pt["faces"]:
            fw = local_to_world(px, py, psi, f)
            cen = fw.mean(0)
            nrm = np.cross(fw[1] - fw[0], fw[2] - fw[0])
            nn = np.linalg.norm(nrm)
            if nn < 1e-9:
                continue
            nrm /= nn
            if np.dot(nrm, cen - cw) < 0:
                nrm = -nrm
            if np.dot(nrm, cam.C - cen) <= 0:
                continue
            if pt["emissive"]:
                c = col
            else:
                diff = max(0.0, float(nrm @ LIGHT))
                hvec = LIGHT + (cam.C - cen) / np.linalg.norm(cam.C - cen)
                spec = max(0.0, float(nrm @ (hvec / np.linalg.norm(hvec)))) ** 24
                c = tuple(min(255, int(col[i] * (0.38 + 0.75 * diff) + 70 * spec)) for i in range(3))
            items.append((cam.cam(cen)[2], "face", (fw, c, pt["emissive"])))
    for a, b in ARMS:
        aw = local_to_world(px, py, psi, np.array([a, b]))
        items.append((cam.cam(aw.mean(0))[2] + 0.05, "line", aw))
    items.sort(key=lambda it: -it[0])
    for _, kind, data in items:
        if kind == "cone":
            draw_cone(draw, cam, *data)
        elif kind == "line":
            polyline(draw, cam, data, (120, 128, 140, 255), 2 * SS)
        else:
            fw, c, em = data
            pc = clip_near(cam.cam(fw))
            if len(pc) < 3:
                continue
            sc = [tuple(p) for p in Cam.proj(np.array(pc))]
            edge = tuple(min(255, int(v * 1.25 + 10)) for v in c)
            draw.polygon(sc, fill=c, outline=edge, width=1)
            if em:
                gdraw.polygon(sc, fill=CYAN)

    # glow
    glow = glow.filter(ImageFilter.GaussianBlur(7 * SS))
    img = ImageChops.add(img, glow.point(lambda q: int(q * 0.9)))

    # minimap
    mm = draw_minimap(img, s, px, py, psi, sensor)
    small = img.resize((W, H), Image.LANCZOS)
    arr = np.asarray(small).astype(float) * VIGNETTE
    small = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    hud(small, k, v, steer, Ld, npts, mm)
    return small


MM_W, MM_H, MM_PAD = 236, 156, 12
MM_X0, MM_Y0 = W - MM_W - MM_PAD, MM_PAD
mx0, my0 = CONES.min(0) - 3
mx1, my1 = CONES.max(0) + 3
inner = (MM_X0 + 10, MM_Y0 + 26, MM_X0 + MM_W - 10, MM_Y0 + MM_H - 10)
MM_SCALE = min((inner[2] - inner[0]) / (mx1 - mx0), (inner[3] - inner[1]) / (my1 - my0))
MM_OX = inner[0] + ((inner[2] - inner[0]) - (mx1 - mx0) * MM_SCALE) / 2
MM_OY = inner[1] + ((inner[3] - inner[1]) - (my1 - my0) * MM_SCALE) / 2


def m2s(x, y):
    return ((MM_OX + (x - mx0) * MM_SCALE) * SS, (MM_OY + (my1 - y) * MM_SCALE) * SS)


def draw_minimap(img, s, px, py, psi, sensor):
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle([MM_X0 * SS, MM_Y0 * SS, (MM_X0 + MM_W) * SS, (MM_Y0 + MM_H) * SS], radius=8 * SS,
                        fill=(8, 12, 20, 215), outline=(48, 54, 61, 255), width=SS)
    for gx in np.arange(math.ceil(mx0 / 10) * 10, mx1, 10):
        d.line([m2s(gx, my0), m2s(gx, my1)], fill=(22, 32, 50, 255), width=1)
    for gy in np.arange(math.ceil(my0 / 10) * 10, my1, 10):
        d.line([m2s(mx0, gy), m2s(mx1, gy)], fill=(22, 32, 50, 255), width=1)
    fan = [m2s(*sensor[:2])] + [m2s(*(sensor[:2] + LIDAR_RANGE * np.array([math.cos(psi + a), math.sin(psi + a)])))
                                for a in np.linspace(-LIDAR_FOV, LIDAR_FOV, 24)]
    d.polygon(fan, fill=CYAN + (26,))
    s0 = SK[0]
    trail = [m2s(*at(q)[:2]) for q in np.arange(s0, s0 + ((s - s0) % LT) + 0.01, 0.6)]
    if len(trail) > 1:
        d.line(trail, fill=(100, 116, 139, 255), width=2 * SS, joint="curve")
    for ci, (cx_, cy_, kind, _) in enumerate(cones):
        if mapped[ci]:
            x, y = m2s(cx_, cy_)
            col = {"b": (59, 130, 246), "y": (250, 204, 21), "o": (249, 115, 22)}[kind]
            d.ellipse([x - 2.2 * SS, y - 2.2 * SS, x + 2.2 * SS, y + 2.2 * SS], fill=col + (255,))
    ahead = [m2s(*at(q)[:2]) for q in np.arange(s, s + 18, 0.6)
             if mapped[PAIR == int(round((q % LT) / (LT / n_pairs))) % n_pairs].all()]
    if len(ahead) > 1:
        d.line(ahead, fill=CYAN + (255,), width=2 * SS, joint="curve")
    cx, cy = m2s(px, py)
    tri = [(cx + 7 * SS * math.cos(-psi + a), cy + 7 * SS * math.sin(-psi + a)) for a in (0, 2.5, -2.5)]
    d.polygon(tri, fill=(255, 255, 255, 255))
    return int(mapped.sum())


def hud(im, k, v, steer, Ld, npts, nmapped):
    d = ImageDraw.Draw(im, "RGBA")
    if (k // 8) % 2 == 0:
        d.ellipse([16, 17, 24, 25], fill=(239, 68, 68, 255))
    d.text((30, 14), "DSG x RMS  //  DRIVERLESS", font=F_BD, fill=WHITE)
    d.text((16, 34), f"/lidar/points  10 Hz  {npts:,} pts", font=F_SM, fill=MUTED)
    # bottom-left telemetry
    x0, y0 = 14, H - 88
    d.rounded_rectangle([x0, y0, x0 + 236, y0 + 74], radius=7, fill=(8, 12, 20, 190), outline=(48, 54, 61, 255))
    rows = [("SPEED", f"{v * 3.6:5.1f} km/h"), ("STEER", f"{math.degrees(steer):+5.1f} deg"),
            ("CTRL", f"pure pursuit  Ld {Ld:.1f} m"), ("PLAN", "cone midline")]
    for i, (a, b) in enumerate(rows):
        d.text((x0 + 10, y0 + 7 + i * 16), a, font=F_SM, fill=MUTED)
        d.text((x0 + 62, y0 + 7 + i * 16), b, font=F_SM, fill=CYAN if i < 2 else WHITE)
    d.text((MM_X0 + 10, MM_Y0 + 8), "LIVE MAP", font=F_BD, fill=WHITE)
    tag = f"{nmapped}/{len(cones)} cones"
    d.text((MM_X0 + MM_W - 10 - F_SM.getlength(tag), MM_Y0 + 9), tag, font=F_SM, fill=MUTED)


if TEST:
    for k in range(max(TEST) + 1):
        if k in TEST:
            render(k).save(f"{OUT}_{k:03d}.png")
            print("frame", k)
        else:  # keep map state consistent
            s = SK[k]
            px, py, psi, _ = at(s)
            sensor = local_to_world(px, py, psi, LIDAR_LOCAL)
            rel = CONES - sensor[:2]
            brg = (np.arctan2(rel[:, 1], rel[:, 0]) - psi + np.pi) % (2 * np.pi) - np.pi
            mapped[(np.hypot(rel[:, 0], rel[:, 1]) < LIDAR_RANGE) & (np.abs(brg) < LIDAR_FOV)] = True
else:
    frames = []
    for k in range(N):
        frames.append(render(k))
        if k % 25 == 0:
            print("frame", k, flush=True)
    frames[0].save(f"{OUT}.webp", save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0, quality=82, method=5)
    pal = [f.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(f"{OUT}.gif", save_all=True, append_images=pal[1:], duration=FRAME_MS, loop=0, optimize=True, disposal=1)
    frames[40].save(f"{OUT}_poster.png")
    print("done")
