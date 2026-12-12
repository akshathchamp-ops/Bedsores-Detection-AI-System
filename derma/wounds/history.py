"""Wound measurement history per body site, and healing trend.

Stores numbers only (no images): time, area, length, width, PUSH, tissue mix.
Trend uses a least-squares fit of area over time, expressed as % of the first
area per week. Guidance often expects about 30-50 % area reduction in 2-4 weeks;
a wound that is not shrinking should be reassessed by a clinician.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

WEEK_S = 7 * 24 * 3600


class WoundHistory:
    def __init__(self, path: str | Path = "logs/wound_history.json", clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self.records: dict[str, list[dict]] = {}
        if self.path.exists():
            self.records = json.loads(self.path.read_text())

    def add(self, site: str, label: str, measures: dict, at: float | None = None) -> dict:
        rec = {"time": at if at is not None else self.clock(), "label": label}
        for k in ("area_cm2", "length_cm", "width_cm", "area_px", "erythema_index"):
            if k in measures:
                rec[k] = round(float(measures[k]), 3)
        if "push" in measures:
            rec["push"] = measures["push"]["total"]
        if "tissue" in measures:
            rec["tissue"] = {k: round(v, 3) for k, v in measures["tissue"].items()}
        self.records.setdefault(site, []).append(rec)
        self.save()
        return rec

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.records, indent=1))

    def trend(self, site: str) -> dict:
        recs = self.records.get(site, [])
        key = "area_cm2" if recs and all("area_cm2" in r for r in recs) else "area_px"
        pts = [(r["time"], r[key]) for r in recs if key in r]
        if len(pts) < 2 or pts[-1][0] - pts[0][0] < 24 * 3600:
            return {"status": "insufficient data", "n": len(pts)}
        t = np.array([p[0] for p in pts]) / WEEK_S
        a = np.array([p[1] for p in pts], np.float64)
        slope = np.polyfit(t - t[0], a, 1)[0]
        pct_week = float(100 * slope / a[0]) if a[0] > 0 else 0.0
        status = "improving" if pct_week <= -5 else "deteriorating" if pct_week >= 5 else "stalled"
        out = {"status": status, "n": len(pts), "area_change_pct_per_week": round(pct_week, 1),
               "first": a[0], "latest": a[-1], "unit": key}
        pushes = [r["push"] for r in recs if "push" in r]
        if len(pushes) >= 2:
            out["push_change"] = pushes[-1] - pushes[0]
        return out
