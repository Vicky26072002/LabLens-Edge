"""Turn several clean reports (from different labs and years) into a per-test lifetime trend."""

from __future__ import annotations

from .schema import TESTS, flag, normalise


def build(records: list[dict]) -> dict[str, list[tuple[str, float]]]:
    series: dict[str, list[tuple[str, float]]] = {}
    for rec in records:
        clean = normalise(rec)
        for t in clean["tests"]:
            series.setdefault(t["test"], []).append((clean["date"] or "unknown", t["value"]))
    for k in series:
        series[k].sort()
    return series


def summary(records: list[dict]) -> list[str]:
    lines = []
    for test, points in build(records).items():
        spec = TESTS[test]
        vals = " -> ".join(f"{v:g}" for _, v in points)
        latest = points[-1][1]
        trend = ""
        if len(points) >= 2:
            change = latest - points[0][1]
            if abs(change) > 0.05 * max(abs(points[0][1]), 1e-9):
                trend = "rising" if change > 0 else "falling"
            else:
                trend = "stable"
        f = flag(test, latest)
        note = f"{spec['label']}: {vals} {spec['unit']}"
        note += f" ({points[0][0]} to {points[-1][0]}, {trend}; latest {f})" if trend else f" (latest {f})"
        lines.append(note)
    return lines
