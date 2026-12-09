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
    if c.get("moving_to"):
        now = running_text(ops, c.get("started_utc"))
        if now:
            parts.append(now)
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


def running_text(ops: Path, started_utc: str | None) -> str | None:
    """What the running step is doing, read from its logs: ``ops/logs/<day>_<truth>_<kind>.log``
    is written when an event starts, and ``<that>.<model>`` while each model calibrates
    (its last progress bar gives the share of cells done). None when no event log was
    touched since the step started (the step is only downloading)."""
    import re
    from datetime import datetime
    logs = ops / "logs"
    if not logs.is_dir():
        return None
    try:
        since = datetime.fromisoformat(started_utc).timestamp() if started_utc else 0.0
    except ValueError:
        since = 0.0
    fresh = [f for f in logs.glob("*.log*") if f.stat().st_mtime >= since]
    if not fresh:
        return None
    newest = max(fresh, key=lambda f: f.stat().st_mtime)
    stem = newest.name.split(".log")[0]                     # 2025-01-06_chirts_backfill
    day, _, rest = stem.partition("_")
    truth, _, kind = rest.partition("_")
    try:                                     # the year it scores: its first command's --year
        with (logs / f"{stem}.log").open() as fh:
            years = re.findall(r"--(?:test-)?year (\d{4})", fh.read(4000))
    except OSError:
        years = []
    what = f"{truth.upper()} {kind}" + (f" of {years[0]}" if years else "")
    text = f"now: **{what}** (due {day} on the simulated calendar)"
    done = []
    for f in sorted(logs.glob(f"{stem}.log.*")):
        if f.stat().st_mtime < since:
            continue
        try:
            with f.open("rb") as fh:
                fh.seek(max(0, f.stat().st_size - 600))
                tail = fh.read().decode("utf-8", "replace")
        except OSError:
            continue
        pct = re.findall(r"(\d+)%\|", tail)
        done.append(f"{f.name.rsplit('.', 1)[1]} {pct[-1]} %" if pct else f.name.rsplit('.', 1)[1])
    if done:
        text += ", calibrating " + ", ".join(done)
    return text

