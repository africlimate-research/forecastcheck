"""The runner's memory: one stamp per truth, a status file, and a timeline.

Everything lives under ``<data_root>/<country>/ops/``:

- ``state.json``: per truth, the last event run, the last truth day scored, the last
  training year fitted, and the windows frozen so far. A second run of the same events
  finds them done and does nothing.
- ``status.json``: a short human-readable summary, rewritten after every event.
- ``timeline.csv``: one row per event, appended.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path


@dataclass
class TruthStamp:
    last_event: str | None = None        # ISO date of the last event run for this truth
    last_day: str | None = None          # ISO date of the last truth day scored
    train_end: int | None = None         # last training year of the current fit
    frozen: list[str] = field(default_factory=list)   # windows frozen, e.g. train2016-2024


class State:
    def __init__(self, ops_dir: Path):
        self.dir = Path(ops_dir)
        self.path = self.dir / "state.json"
        self.truths: dict[str, TruthStamp] = {}
        if self.path.exists():
            raw = json.loads(self.path.read_text())
            self.truths = {k: TruthStamp(**v) for k, v in raw.get("truths", {}).items()}

    def stamp(self, truth: str) -> TruthStamp:
        return self.truths.setdefault(truth, TruthStamp())

    def done(self, truth: str, when: date) -> bool:
        """True when an event of this truth on or after ``when`` already ran."""
        last = self.stamp(truth).last_event
        return last is not None and date.fromisoformat(last) >= when

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(
            {"truths": {k: asdict(v) for k, v in self.truths.items()}}, indent=1))
        os.replace(tmp, self.path)

    def write_status(self, sim_date: date, note: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        status = {
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "clock": sim_date.isoformat(),
            "last": note,
            "truths": {k: asdict(v) for k, v in self.truths.items()},
        }
        (self.dir / "status.json").write_text(json.dumps(status, indent=1))


def append_row(path: Path, row: dict) -> None:
    """Append one row to a CSV, writing the header when the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
