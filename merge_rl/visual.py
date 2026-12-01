"""Our own renderer for the live simulator.

HighwayEnv's built-in renderer draws plain coloured boxes and needs pygame and a display. This
module draws the scene itself from the simulator state (lane geometry and vehicle poses) with
Pillow only: textured asphalt and grass, lane markings, car sprites with shadows, glass, lights
and wheels, and a small heads-up display. Vehicle poses are recorded on every simulation
sub-step and interpolated, so the playback is smooth.
"""
import bisect
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1280, 360          # output size in pixels
SCALE = 12.0              # pixels per metre
EGO_FRAC = 0.35           # where the ego car sits horizontally (fraction of the width)
FPS = 25                  # playback frame rate
SS = 2                    # background supersampling
CS = 4                    # car sprite supersampling

ASPHALT = (60, 62, 67)
GRASS = (78, 118, 66)
EGO_COLOR = (34, 186, 108)
CRASH_COLOR = (132, 30, 34)
CAR_COLORS = [(236, 238, 240), (168, 174, 184), (38, 40, 45), (88, 92, 100), (34, 82, 150),
              (168, 34, 40), (200, 184, 150), (22, 44, 92), (120, 124, 130), (196, 90, 40)]


# ---------------------------------------------------------------------------------------
# Geometry and state capture
# ---------------------------------------------------------------------------------------
def road_geometry(road):
    """Lane outlines and marking types, read from the simulator's road network."""
    lanes = []
    for _a, targets in road.network.graph.items():
        for _b, lane_list in targets.items():
            for lane in lane_list:
                try:
                    length = float(lane.length)
                    s_ = np.linspace(0.0, length, max(2, int(length / 2.0) + 1))
                    half = [lane.width_at(v) / 2.0 for v in s_]
                    left = np.array([lane.position(v, -h) for v, h in zip(s_, half)], dtype=float)
                    right = np.array([lane.position(v, h) for v, h in zip(s_, half)], dtype=float)
                except Exception:   # a lane type we cannot read is skipped, not fatal
                    continue
                try:
                    types = tuple(int(t) for t in lane.line_types)
                except Exception:
                    types = (0, 0)
                lanes.append({"left": left, "right": right, "types": types})
    if not lanes:
        raise RuntimeError("could not read the road geometry from the simulator")
    objects = []
    for o in getattr(road, "objects", []):
        objects.append((float(o.position[0]), float(o.position[1]), float(getattr(o, "LENGTH", 2.0)),
                        float(getattr(o, "WIDTH", 2.0)), float(getattr(o, "heading", 0.0))))
    return {"lanes": lanes, "objects": objects}


def snapshot(road, ego):
    """Pose of every vehicle: (id, x, y, heading, length, width, crashed, is_ego, speed)."""
    return [(id(v), float(v.position[0]), float(v.position[1]), float(getattr(v, "heading", 0.0)),
             float(getattr(v, "LENGTH", 5.0)), float(getattr(v, "WIDTH", 2.0)),
             bool(getattr(v, "crashed", False)), v is ego, float(getattr(v, "speed", 0.0)))
            for v in road.vehicles]


class Recorder:
    """Records vehicle poses after every simulation sub-step of an episode."""

    def __init__(self, env):
        self.u = env.unwrapped
        self.frames = []
        self.marks = []       # (index of the last frame of the step, step event)
        self.geometry = None

    def attach(self):
        """Call right after env.reset(): hooks the new road and records the initial state."""
        road = self.u.road
        original = road.step

        def step(dt, _original=original):
            _original(dt)
            self._snap()

        road.step = step
        self.geometry = road_geometry(road)
        self._snap()

    def _snap(self):
        self.frames.append(snapshot(self.u.road, self.u.vehicle))

    def mark(self, event):
        if len(self.frames) - 1 == (self.marks[-1][0] if self.marks else 0):
            self._snap()      # the simulator never called road.step: keep one pose per env step
        self.marks.append((len(self.frames) - 1, event))

    def sim_hz(self):
        """Simulation frames per second of simulated time."""
        steps = max(len(self.marks), 1)
        per_step = (len(self.frames) - 1) / steps
        return max(per_step, 1.0) * float(self.u.config.get("policy_frequency", 1))


# ---------------------------------------------------------------------------------------
# Fonts and small helpers
# ---------------------------------------------------------------------------------------
_fonts = {}


def font(size, bold=True):
    key = (size, bold)
    if key not in _fonts:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        candidates = [name]
        try:
            import matplotlib
            candidates.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name))
        except Exception:
            pass
        loaded = None
        for c in candidates:
            try:
                loaded = ImageFont.truetype(c, size)
                break
            except Exception:
                continue
        if loaded is None:
            try:
                loaded = ImageFont.load_default(size)
            except TypeError:
                loaded = ImageFont.load_default()
        _fonts[key] = loaded
    return _fonts[key]


def _text(draw, xy, text, f, fill, anchor):
    try:
        draw.text(xy, text, font=f, fill=fill, anchor=anchor)
    except (ValueError, TypeError):  # bitmap fallback font has no anchors
        draw.text((xy[0] - draw.textlength(text, font=f) / 2, xy[1] - 6), text, font=f, fill=fill)


def _shade(color, k):
    return tuple(int(max(0, min(255, c * k))) for c in color)


# ---------------------------------------------------------------------------------------
# Car sprites
# ---------------------------------------------------------------------------------------
_sprites = {}


def car_sprite(color, length_m=5.0, width_m=2.0, crashed=False, blink=False, ego=False):
    """A top-down car facing +x, drawn CS times larger than its final size."""
    key = (color, round(length_m, 2), round(width_m, 2), crashed, blink, ego)
    if key in _sprites:
        return _sprites[key]
    k = SCALE * CS
    L, Wd = int(length_m * k), int(width_m * k)
    pad = int(1.4 * k)
    size = (L + 2 * pad, Wd + 2 * pad)
    img = Image.new("RGBA", size, (0, 0, 0, 0))

    if ego:  # soft green halo under the car
        halo = Image.new("L", size, 0)
        ImageDraw.Draw(halo).rounded_rectangle((pad - 0.5 * k, pad - 0.45 * k, pad + L + 0.5 * k, pad + Wd + 0.45 * k),
                                               radius=int(0.9 * k), fill=150)
        halo = halo.filter(ImageFilter.GaussianBlur(0.35 * k))
        img.paste(Image.new("RGBA", size, EGO_COLOR + (255,)), (0, 0), halo)

    shadow = Image.new("L", size, 0)
    off = int(0.12 * k)
    ImageDraw.Draw(shadow).rounded_rectangle((pad + off, pad + 2 * off, pad + L + off, pad + Wd + 2 * off),
                                             radius=int(0.5 * k), fill=120)
    shadow = shadow.filter(ImageFilter.GaussianBlur(0.12 * k))
    img.paste(Image.new("RGBA", size, (0, 0, 0, 255)), (0, 0), shadow)

    body_color = CRASH_COLOR if crashed else color
    d = ImageDraw.Draw(img)
    # wheels, partly hidden under the body
    for wx in (0.14, 0.72):
        for wy in (-0.06, 0.94):
            d.rounded_rectangle((pad + wx * L, pad + wy * Wd, pad + (wx + 0.16) * L, pad + (wy + 0.12) * Wd),
                                radius=int(0.08 * k), fill=(18, 18, 20, 255))
    # body with a light-to-dark gradient across the width
    body = Image.new("L", size, 0)
    ImageDraw.Draw(body).rounded_rectangle((pad, pad, pad + L, pad + Wd), radius=int(0.55 * k), fill=255)
    grad = np.linspace(1.18, 0.78, size[1], dtype=np.float32)[:, None, None]
    arr = np.clip(np.array(body_color, dtype=np.float32)[None, None, :] * grad, 0, 255).astype(np.uint8)
    arr = np.broadcast_to(arr, (size[1], size[0], 3)).copy()
    img.paste(Image.fromarray(arr), (0, 0), body)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((pad, pad, pad + L, pad + Wd), radius=int(0.55 * k), outline=_shade(body_color, 0.55) + (255,),
                        width=max(2, int(0.05 * k)))
    # cabin glass, then roof on top of it
    d.rounded_rectangle((pad + 0.20 * L, pad + 0.12 * Wd, pad + 0.70 * L, pad + 0.88 * Wd), radius=int(0.35 * k),
                        fill=(26, 34, 46, 255))
    d.rounded_rectangle((pad + 0.31 * L, pad + 0.18 * Wd, pad + 0.58 * L, pad + 0.82 * Wd), radius=int(0.25 * k),
                        fill=_shade(body_color, 1.08) + (255,))
    # bonnet and boot lines
    d.line((pad + 0.72 * L, pad + 0.14 * Wd, pad + 0.72 * L, pad + 0.86 * Wd), fill=_shade(body_color, 0.7) + (255,),
           width=max(1, int(0.03 * k)))
    # lights
    head = (255, 246, 205, 255)
    tail = (230, 30, 30, 255) if not crashed else (150, 20, 20, 255)
    for wy in (0.10, 0.70):
        d.rounded_rectangle((pad + 0.94 * L, pad + wy * Wd, pad + 0.995 * L, pad + (wy + 0.20) * Wd),
                            radius=int(0.06 * k), fill=head)
        d.rounded_rectangle((pad + 0.005 * L, pad + wy * Wd, pad + 0.05 * L, pad + (wy + 0.20) * Wd),
                            radius=int(0.06 * k), fill=tail)
    if crashed and blink:  # hazard lights
        for cx in (0.03, 0.97):
            for cy in (0.12, 0.88):
                r = 0.16 * k
                d.ellipse((pad + cx * L - r, pad + cy * Wd - r, pad + cx * L + r, pad + cy * Wd + r),
                          fill=(255, 150, 0, 255))
    _sprites[key] = img
    return img


# ---------------------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------------------
class Scene:
    """The static world (road, grass) plus the code that draws one frame."""

    def __init__(self, geometry, title=""):
        self.geometry = geometry
        self.title = title
        pts = np.vstack([np.vstack([ln["left"], ln["right"]]) for ln in geometry["lanes"]])
        margin = W / SCALE
        self.x0 = float(pts[:, 0].min()) - margin
        self.x1 = float(pts[:, 0].max()) + margin
        self.yc = float((pts[:, 1].min() + pts[:, 1].max()) / 2.0)
        self.bg = self._build_background()
        self._colors = {}

    def _px(self, xy):
        k = SCALE * SS
        return [((x - self.x0) * k, (y - self.yc) * k + H * SS / 2.0) for x, y in xy]

    def _build_background(self):
        w, h = int((self.x1 - self.x0) * SCALE * SS), H * SS
        rng = np.random.default_rng(1)

        def noise(sd, cell):
            small = rng.normal(0, 1, (h // cell + 2, w // cell + 2)).astype(np.float32)
            return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC)) * sd

        mask = Image.new("L", (w, h), 0)
        md = ImageDraw.Draw(mask)
        for ln in self.geometry["lanes"]:
            poly = self._px(np.vstack([ln["left"], ln["right"][::-1]]))
            md.polygon(poly, fill=255, outline=255)
        m = np.asarray(mask, dtype=np.float32)[:, :, None] / 255.0
        verge = np.asarray(mask.filter(ImageFilter.GaussianBlur(7 * SS)), dtype=np.float32)[:, :, None] / 255.0

        tint = np.array([0.8, 1.0, 0.7], dtype=np.float32)
        grass = np.array(GRASS, dtype=np.float32) + (noise(6.0, 24) + noise(3.0, 2))[:, :, None] * tint
        grass = grass * (1.0 - 0.32 * verge * (1.0 - m))
        asphalt = np.array(ASPHALT, dtype=np.float32) + (noise(2.5, 40) + noise(3.0, 1))[:, :, None]
        img = Image.fromarray(np.clip(grass * (1 - m) + asphalt * m, 0, 255).astype(np.uint8))

        d = ImageDraw.Draw(img)
        white = (232, 232, 228)
        solid_w, dash_w = max(2, int(0.22 * SCALE * SS)), max(2, int(0.17 * SCALE * SS))
        for ln in self.geometry["lanes"]:
            for side, key in enumerate(("left", "right")):
                kind = ln["types"][side] if side < len(ln["types"]) else 0
                pts = ln[key]
                if kind == 1:
                    self._dashed(d, pts, white, dash_w)
                elif kind in (2, 3):
                    d.line(self._px(pts), fill=white, width=solid_w, joint="curve")
        for x, y, length, width, heading in self.geometry["objects"]:
            c, s = math.cos(heading), math.sin(heading)
            corners = [(x + c * dx - s * dy, y + s * dx + c * dy)
                       for dx, dy in ((-length / 2, -width / 2), (length / 2, -width / 2),
                                      (length / 2, width / 2), (-length / 2, width / 2))]
            d.polygon(self._px(corners), fill=(214, 96, 28), outline=(40, 40, 40))
        return img

    def _dashed(self, draw, pts, color, width, dash=3.0, period=12.0):
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        for start in np.arange(0.0, cum[-1], period):
            t = np.linspace(start, min(start + dash, cum[-1]), 4)
            xy = list(zip(np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])))
            draw.line(self._px(xy), fill=color, width=width)

    # -- drawing ----------------------------------------------------------------------
    def color_for(self, vid):
        if vid not in self._colors:
            self._colors[vid] = CAR_COLORS[len(self._colors) % len(CAR_COLORS)]
        return self._colors[vid]

    def draw_frame(self, vehicles, hud=None, blink=False, banner=None):
        ego = next((v for v in vehicles if v[7]), vehicles[0] if vehicles else None)
        cam_x = (ego[1] if ego else self.x0) - EGO_FRAC * W / SCALE
        left = int(round((cam_x - self.x0) * SCALE * SS))
        left = max(0, min(left, self.bg.width - W * SS))
        frame = self.bg.crop((left, 0, left + W * SS, H * SS)).resize((W, H), Image.BOX)

        tags = []
        for v in sorted(vehicles, key=lambda t: t[7]):  # ego is drawn last
            vid, x, y, heading, length, width, crashed, is_ego, _speed = v
            cx, cy = (x - cam_x) * SCALE, (y - self.yc) * SCALE + H / 2.0
            if cx < -80 or cx > W + 80:
                continue
            color = EGO_COLOR if is_ego else self.color_for(vid)
            sprite = car_sprite(color, length, width, crashed, blink, is_ego)
            rot = sprite.rotate(-math.degrees(heading), resample=Image.BICUBIC, expand=True)
            tx, ty = cx * CS - rot.width / 2.0, cy * CS - rot.height / 2.0
            ix, iy = math.floor(tx / CS), math.floor(ty / CS)
            fx, fy = int(round(tx - ix * CS)), int(round(ty - iy * CS))   # sub-pixel position
            cw, ch = -(-(rot.width + fx) // CS) * CS, -(-(rot.height + fy) // CS) * CS
            canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            canvas.paste(rot, (fx, fy))
            small = canvas.resize((cw // CS, ch // CS), Image.BOX)
            frame.paste(small, (ix, iy), small)
            if is_ego:
                tags.append((cx, cy - 2.4 * SCALE, "YOU"))
        frame = frame.convert("RGBA")
        self._overlay(frame, hud, banner, tags)
        return frame.convert("RGB")

    def _overlay(self, frame, hud, banner, tags=()):
        layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for cx, cy, text in tags:
            f = font(13)
            w = d.textlength(text, font=f)
            d.rounded_rectangle((cx - w / 2 - 7, cy - 10, cx + w / 2 + 7, cy + 10), radius=10, fill=EGO_COLOR + (235,))
            _text(d, (cx, cy), text, f, (255, 255, 255, 255), "mm")
        if hud:
            d.rounded_rectangle((12, 10, 262, 88), radius=12, fill=(10, 12, 16, 165))
            d.text((26, 18), f"{hud['speed']:.1f}", font=font(30), fill=(255, 255, 255, 255))
            d.text((26 + d.textlength(f"{hud['speed']:.1f}", font=font(30)) + 6, 33), "m/s", font=font(14, False),
                   fill=(200, 205, 212, 255))
            d.text((26, 58), hud["line"], font=font(13, False), fill=hud.get("color", (225, 228, 233, 255)))
            d.text((150, 22), f"t = {hud['t']:.1f} s", font=font(13, False), fill=(200, 205, 212, 255))
        if self.title:
            f = font(13, False)
            w = d.textlength(self.title, font=f)
            d.rounded_rectangle((W - w - 34, 10, W - 12, 38), radius=12, fill=(10, 12, 16, 165))
            _text(d, (W - 23, 24), self.title, f, (235, 238, 242, 255), "rm")
        if banner:
            text, color = banner
            f = font(26)
            w = d.textlength(text, font=f)
            d.rounded_rectangle((W / 2 - w / 2 - 30, H - 78, W / 2 + w / 2 + 30, H - 26), radius=16,
                                fill=color + (225,))
            _text(d, (W / 2, H - 52), text, f, (255, 255, 255, 255), "mm")
        frame.alpha_composite(layer)


_scenes = {}


def get_scene(geometry, title=""):
    """A Scene for this road. The road is the same in every episode, so the (slow) background
    is built once and reused."""
    key = hash(b"".join(np.ascontiguousarray(ln[k]).tobytes() + bytes(ln["types"])
                        for ln in geometry["lanes"] for k in ("left", "right")))
    if key not in _scenes:
        _scenes.clear()
        _scenes[key] = Scene(geometry, title)
    scene = _scenes[key]
    scene.title, scene._colors, scene.geometry = title, {}, geometry
    return scene


# ---------------------------------------------------------------------------------------
# Clip
# ---------------------------------------------------------------------------------------
def _blend(fa, fb, a):
    """Interpolate the poses of two recorded frames (matched by vehicle id)."""
    nb = {v[0]: v for v in fb}
    out = []
    for va in fa:
        vb = nb.get(va[0], va)
        mix = lambda i: va[i] + (vb[i] - va[i]) * a  # noqa: E731
        out.append((va[0], mix(1), mix(2), mix(3), va[4], va[5], va[6] if a < 0.5 else vb[6], va[7], mix(8)))
    return out


def render_clip(scene, frames, marks, sim_hz, speed=1.0, banner=None, action_names=None, on_frame=None):
    """Return (list of PIL frames, list of durations in ms).

    on_frame(done, total), if given, is called after each frame is drawn (from the drawing threads)."""
    from .shield import ACTION_NAMES
    names = action_names or ACTION_NAMES
    ends = [m[0] for m in marks]
    per_out = sim_hz / FPS * float(speed)
    n_out = int(math.ceil((len(frames) - 1) / per_out)) + 1 if len(frames) > 1 else 1
    jobs = []
    for k in range(n_out):
        f = min(k * per_out, len(frames) - 1)
        i0 = int(math.floor(f))
        i1 = min(i0 + 1, len(frames) - 1)
        poses = _blend(frames[i0], frames[i1], f - i0)
        idx = bisect_idx(ends, int(math.ceil(f - 1e-9)))
        ego = next((p for p in poses if p[7]), None)
        hud = {"speed": ego[8] if ego else 0.0, "t": f / sim_hz, "line": "start", "color": (225, 228, 233, 255)}
        if idx is not None:
            ev = marks[idx][1]
            prop, act = names[ev["proposed"]], names[ev["action"]]
            if ev["shield_changed"]:
                hud["line"], hud["color"] = f"{prop} -> {act} (shield)", (255, 170, 60, 255)
            else:
                hud["line"] = act
        jobs.append((poses, hud, (k // 5) % 2 == 0))
    for poses, _h, _b in jobs:       # fix every car's colour before drawing in threads
        for v in poses:
            scene.color_for(v[0])
    import threading
    from concurrent.futures import ThreadPoolExecutor
    total = len(jobs) + (1 if banner is not None else 0)
    done, lock = [0], threading.Lock()

    def draw(job):
        img = scene.draw_frame(*job)
        if on_frame is not None:
            with lock:
                done[0] += 1
                n = done[0]
            on_frame(n, total)
        return img

    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        out = list(pool.map(draw, jobs))
    durations = [int(round(1000.0 / FPS))] * len(out)
    hud = jobs[-1][1]
    if banner is not None:
        out.append(scene.draw_frame(frames[-1], hud, True, banner))
        durations.append(2200)
        if on_frame is not None:
            on_frame(total, total)
    else:
        durations[-1] = 1500
    return out, durations


def bisect_idx(ends, frame_index):
    """Index of the step that frame_index belongs to, or None before the first step."""
    if frame_index <= 0 or not ends:
        return None
    return min(bisect.bisect_left(ends, frame_index), len(ends) - 1)


def ffmpeg_exe():
    """Path of an ffmpeg program, or None. Set MERGE_RL_VIDEO=webp to skip video and use WebP."""
    if os.environ.get("MERGE_RL_VIDEO", "").lower() == "webp":
        return None
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil
        return shutil.which("ffmpeg")


def _save_mp4(frames, durations, path, on_frame=None):
    """H.264 video, about three times faster to write than an animated WebP and much smaller.
    on_frame(done, total), if given, is called after each frame is written."""
    import subprocess
    exe = ffmpeg_exe()
    step = 1000.0 / FPS
    w, h = frames[0].size
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        for i, (fr, d) in enumerate(zip(frames, durations)):
            raw = fr.convert("RGB").tobytes()
            for _ in range(max(1, int(round(d / step)))):      # the banner frame is held for 1.5-2 s
                proc.stdin.write(raw)
            if on_frame is not None:
                on_frame(i + 1, len(frames))
        proc.stdin.close()
    except Exception:
        proc.kill()
        raise
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return path


def clip_format(size=(W, H)):
    """'mp4' if save_clip will write an H.264 video for frames of this size, else 'webp'."""
    return "mp4" if ffmpeg_exe() and size[0] % 2 == 0 and size[1] % 2 == 0 else "webp"


def save_clip(frames, durations, path, on_frame=None):
    """Write the clip: an H.264 .mp4 if ffmpeg is available, else an animated WebP (full colour),
    else a GIF. on_frame(done, total) reports progress (mp4 only; WebP is written in one call)."""
    path = str(path)
    if clip_format(frames[0].size) == "mp4":
        try:
            return _save_mp4(frames, durations, os.path.splitext(path)[0] + ".mp4", on_frame)
        except Exception:
            pass
    try:
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=1,
                       quality=60, method=0)
        return path
    except Exception:
        path = os.path.splitext(path)[0] + ".gif"
        pal = [f.convert("P", palette=Image.ADAPTIVE, colors=256) for f in frames]
        pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, optimize=False)
        return path