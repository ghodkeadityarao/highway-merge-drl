"""A small fake highway with a merge ramp, used to test and preview the renderer."""
import math
from types import SimpleNamespace

import numpy as np


class FLane:
    def __init__(self, fn, length, width=4.0, line_types=(0, 0)):
        self.fn, self.length, self.width, self.line_types = fn, length, width, line_types

    def position(self, s, lat):
        x, y, h = self.fn(s)
        return np.array([x - math.sin(h) * lat, y + math.cos(h) * lat])

    def width_at(self, s):
        return self.width


def straight(x0, y, length, **kw):
    return FLane(lambda s: (x0 + s, y, 0.0), length, **kw)


def ramp(x0, y0, x1, y1, **kw):
    """S-shaped merge from (x0, y0) to (x1, y1)."""
    length = x1 - x0

    def fn(s):
        t = s / length
        y = y0 + (y1 - y0) * (3 * t * t - 2 * t ** 3)
        dy = (y1 - y0) * (6 * t - 6 * t * t) / length
        return x0 + s, y, math.atan(dy)

    return FLane(fn, length, **kw)


class FRoad:
    def __init__(self):
        self.vehicles = []

    def step(self, dt):
        pass


def make_road():
    g = {
        "a": {"b": [straight(0, 0, 420, line_types=(2, 1)), straight(0, 4, 420, line_types=(1, 2))]},
        "j": {"k": [straight(0, 8.5, 160, line_types=(2, 2))]},
        "k": {"b": [ramp(160, 8.5, 260, 4.0, line_types=(2, 0))]},
    }
    road = FRoad()
    road.network = SimpleNamespace(graph=g)
    road.objects = [SimpleNamespace(position=np.array([262.0, 8.5]), LENGTH=2.0, WIDTH=4.0, heading=0.0)]
    return road


class FVeh:
    LENGTH, WIDTH = 5.0, 2.0

    def __init__(self, x, y, speed, heading=0.0):
        self.position = np.array([x, y], dtype=float)
        self.speed, self.heading, self.crashed = speed, heading, False
