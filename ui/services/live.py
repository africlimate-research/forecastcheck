"""Show new scores without restarting the dashboard (change P, the live run).

The menu and the loaders are cached for the life of the process. When the operational
runner logs a scored event (a new row in ``<data root>/<country>/ops/timeline.csv``),
every cache is dropped once, so the next page load sees the new weeks. Without an ops
folder (an ordinary deployment) nothing happens.
"""
from __future__ import annotations

from pathlib import Path

_seen: dict[str, float] = {}


def timeline_path() -> Path:
    from verification import config
    return config.data_root() / config.domain() / "ops" / "timeline.csv"


def refresh_if_new_scores(path: Path | None = None) -> bool:
    """Clear Streamlit's caches when the timeline changed since the last call.
    Returns True when it cleared them."""
    import streamlit as st
    p = path or timeline_path()
    try:
        stamp = p.stat().st_mtime
    except OSError:
        return False
    key = str(p)
    last = _seen.get(key)
    _seen[key] = stamp
    if last is None or stamp == last:
        return False
    st.cache_resource.clear()
    st.cache_data.clear()
    return True


def banner_text(ops_dir: Path | None = None) -> str | None:
    """One line for the top of the page during a live run: the simulated date, the
    truth days held, the last event. None outside a live run (no ops/clock.json)."""
    import csv
    import json
    ops = ops_dir or timeline_path().parent
    clock = ops / "clock.json"
    if not clock.exists():
        return None
    try:
        c = json.loads(clock.read_text())
    except (OSError, ValueError):
        return None
    if c.get("moving_to"):                  # a step is running: say where it is going
        when = f"**{c.get('clock') or 'go-live'} → {c['moving_to']}** (step running)"
    else:
        when = f"**{c.get('clock') or '-'}**"
    parts = [f"**Live replay** · simulated date {when}"]
    steps = ops / "steps.csv"
    if steps.exists():
        rows = list(csv.DictReader(steps.open()))
        if rows:
            r = rows[-1]
            held = [f"{k[:-8].upper()} to {v}" for k, v in r.items()
                    if k.endswith("_held_to") and v]
            if held:
                parts.append("truth downloaded: " + ", ".join(held))
    status = ops / "status.json"
    if status.exists():
        try:
            parts.append("last: " + json.loads(status.read_text()).get("last", ""))
        except ValueError:
            pass
    if c.get("next_events"):
        parts.append("next: " + c["next_events"][0])
    return " · ".join(parts)
