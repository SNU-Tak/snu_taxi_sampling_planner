"""Drivable area: a boolean grid of the offline map's lanes (centreline +- width / 2)."""
import math
import os

import numpy as np

DEFAULT_TYPES = ("Driving", "Shoulder", "Parking")


class DrivableGrid:
    def __init__(self, lanes, res=0.25, margin=20.0):
        """lanes: iterable of (points (n, 2), width)."""
        from PIL import Image, ImageDraw

        lanes = [(np.asarray(p, dtype=np.float64).reshape(-1, 2), float(w)) for p, w in lanes]
        lanes = [(p, w) for p, w in lanes if len(p) >= 1]
        if not lanes:
            raise ValueError("no lanes for the drivable grid")
        allp = np.concatenate([p for p, _ in lanes])
        self.res = float(res)
        self.x0, self.y0 = allp.min(0) - margin
        x1, y1 = allp.max(0) + margin
        self.w = int(math.ceil((x1 - self.x0) / self.res))
        self.h = int(math.ceil((y1 - self.y0) / self.res))
        img = Image.new("L", (self.w, self.h), 0)
        draw = ImageDraw.Draw(img)

        def pix(q):
            return ((q[0] - self.x0) / self.res, (q[1] - self.y0) / self.res)

        for p, width in lanes:
            half = 0.5 * width
            for a, b in zip(p[:-1], p[1:]):
                t = b - a
                n = math.hypot(t[0], t[1])
                if n < 1e-6:
                    continue
                off = np.array([-t[1], t[0]]) / n * half
                draw.polygon([pix(a + off), pix(b + off), pix(b - off), pix(a - off)], fill=1)
            r = half / self.res
            for q in p:                                   # round joins between segments
                cx, cy = pix(q)
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=1)
        self.grid = np.asarray(img, dtype=bool)          # [row = y, col = x]

    @classmethod
    def from_map_dir(cls, map_dir, lane_types=DEFAULT_TYPES, **kw):
        import yaml

        with open(os.path.join(map_dir, "lanes", "graph.yaml"), encoding="utf-8") as f:
            graph = yaml.safe_load(f)
        lanes = [(lane["points"], lane.get("width", 3.5)) for lane in graph["lanes"]
                 if lane.get("lane_type", "Driving") in lane_types]
        return cls(lanes, **kw)

    def contains(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        c = np.floor((x - self.x0) / self.res).astype(np.int64)
        r = np.floor((y - self.y0) / self.res).astype(np.int64)
        inside = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        out = np.zeros(x.shape, dtype=bool)
        out[inside] = self.grid[r[inside], c[inside]]
        return out
