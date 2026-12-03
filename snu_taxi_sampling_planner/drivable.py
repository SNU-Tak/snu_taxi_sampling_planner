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
        self._lanes = lanes                              # for the exact centre mask (clearance)

    @classmethod
    def from_map_dir(cls, map_dir, lane_types=DEFAULT_TYPES, **kw):
        import yaml

        with open(os.path.join(map_dir, "lanes", "graph.yaml"), encoding="utf-8") as f:
            graph = yaml.safe_load(f)
        lanes = [(lane["points"], lane.get("width", 3.5)) for lane in graph["lanes"]
                 if lane.get("lane_type", "Driving") in lane_types]
        return cls(lanes, **kw)

    def _clearance_grid(self, max_m):
        """Distance [m] from each drivable cell to the nearest non-drivable one, capped at max_m
        (0 outside). Lanes of every drivable type are one area, so only the outer road edge
        (curb, sidewalk, grass) counts, not the line between a driving and a parking lane."""
        if getattr(self, "_clear_max", None) == max_m:
            return self._clear
        n = int(math.ceil(max_m / self.res))
        inside = self._centre_mask()
        out = ~inside
        clear = np.where(inside, np.float32(max_m), np.float32(0.0))
        h, w = self.grid.shape
        for di in range(-n, n + 1):
            for dj in range(-n, n + 1):
                dist = (math.hypot(di, dj) - 0.5) * self.res    # centre to the cell's edge
                if (di == 0 and dj == 0) or dist >= max_m:
                    continue
                shifted = np.zeros_like(out)        # shifted[r, c] = out[r + di, c + dj]
                r0, r1 = max(0, -di), min(h, h - di)
                c0, c1 = max(0, -dj), min(w, w - dj)
                shifted[r0:r1, c0:c1] = out[r0 + di:r1 + di, c0 + dj:c1 + dj]
                np.minimum(clear, np.where(shifted, np.float32(max(dist, 0.0)), np.float32(max_m)),
                           out=clear)
        self._clear, self._clear_max = clear, max_m
        return clear

    def _centre_mask(self):
        """Cells whose centre lies within half a lane width of a lane centreline (exact; the
        polygon raster in self.grid takes boundary pixels and is up to a cell wider)."""
        mask = np.zeros_like(self.grid)
        for p, width in self._lanes:
            half = 0.5 * width
            for a, b in zip(p[:-1] if len(p) > 1 else p, p[1:] if len(p) > 1 else p):
                lo = np.minimum(a, b) - half
                hi = np.maximum(a, b) + half
                c0, c1 = int((lo[0] - self.x0) / self.res), int((hi[0] - self.x0) / self.res) + 1
                r0, r1 = int((lo[1] - self.y0) / self.res), int((hi[1] - self.y0) / self.res) + 1
                c0, r0 = max(c0, 0), max(r0, 0)
                c1, r1 = min(c1, self.w), min(r1, self.h)
                if c1 <= c0 or r1 <= r0:
                    continue
                cx = self.x0 + (np.arange(c0, c1) + 0.5) * self.res
                cy = self.y0 + (np.arange(r0, r1) + 0.5) * self.res
                px, py = np.meshgrid(cx, cy)
                t = b - a
                tt = float(t @ t)
                u = np.zeros_like(px) if tt < 1e-12 else \
                    np.clip(((px - a[0]) * t[0] + (py - a[1]) * t[1]) / tt, 0.0, 1.0)
                dist2 = (px - a[0] - u * t[0]) ** 2 + (py - a[1] - u * t[1]) ** 2
                mask[r0:r1, c0:c1] |= dist2 <= half * half
        return mask

    def clearance(self, x, y, max_m=1.25):
        """Distance [m] to the drivable area's edge at points x, y (0 outside, capped at max_m)."""
        clear = self._clearance_grid(max_m)
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        # bilinear between cell centres (the raw cells step by 0.25 m)
        fc = (x - self.x0) / self.res - 0.5
        fr = (y - self.y0) / self.res - 0.5
        c0 = np.floor(fc).astype(np.int64)
        r0 = np.floor(fr).astype(np.int64)
        tc, tr = fc - c0, fr - r0

        def at(r, c):
            ok = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
            v = np.zeros(x.shape, dtype=np.float64)
            v[ok] = clear[r[ok], c[ok]]
            return v

        val = ((1 - tr) * ((1 - tc) * at(r0, c0) + tc * at(r0, c0 + 1))
               + tr * ((1 - tc) * at(r0 + 1, c0) + tc * at(r0 + 1, c0 + 1)))
        return np.where(self.contains(x, y), val, 0.0)

    def contains(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        c = np.floor((x - self.x0) / self.res).astype(np.int64)
        r = np.floor((y - self.y0) / self.res).astype(np.int64)
        inside = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        out = np.zeros(x.shape, dtype=bool)
        out[inside] = self.grid[r[inside], c[inside]]
        return out
