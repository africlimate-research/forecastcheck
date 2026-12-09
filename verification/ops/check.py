"""Check that this machine can download the truths the live runner needs.

    python -m verification.ops.check                       # data under ./data/tanzania
    python -m verification.ops.check --data /path/to/data/tanzania

Three checks, each printed as ok / FAIL with what to do:

1. the Earthdata login in ~/.netrc (needed for IMERG): the entry exists and the file is
   private. The password is never printed or sent anywhere but NASA's login server;
2. the network: each provider's server answers within 15 s;
3. one real day from each source, cut to this country's grid exactly as the runner does
   it (IMERG Late from NASA GES DISC, CHIRTS-ERA5 Tmax from UCSB CHC). Nothing is
   written to the data folder: the day is read into a temporary folder and discarded.

Exit code 0 when every check passes. docs/live_downloads.md explains each step.
"""
from __future__ import annotations

import argparse
import netrc
import os
import stat
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

from verification.ops import calendar as cal
from verification.ops import fetch

EARTHDATA = "urs.earthdata.nasa.gov"
HOSTS = {
    "NASA Earthdata login": f"https://{EARTHDATA}/",
    "NASA GES DISC (IMERG)": f"{fetch.IMERG_HOST}/data/GPM_L3/",
    "UCSB CHC (CHIRTS)": "https://data.chc.ucsb.edu/experimental/CHIRTS-ERA5/",
}
#: where the handed-over archive keeps each truth (its newest year is the template)
ARCHIVE = {"imerg": "truth/imerg/gridded/precipitation",
           "chirts": "truth/chirts/gridded/temperature_max"}

HINTS = {
    "netrc-missing": (
        "create ~/.netrc with the line\n"
        f"    machine {EARTHDATA} login <your Earthdata user> password <your password>\n"
        "  then: chmod 600 ~/.netrc   (docs/live_downloads.md, step 2)"),
    "netrc-entry": (
        f"~/.netrc has no 'machine {EARTHDATA}' line: add it (docs/live_downloads.md, step 2)"),
    "netrc-mode": "~/.netrc can be read by other users: run  chmod 600 ~/.netrc",
    "network": (
        "this machine cannot open a connection to it. Ask IT to allow outgoing HTTPS (port "
        "443) to that host, or set HTTPS_PROXY if the site uses a proxy "
        "(docs/live_downloads.md, step 3)"),
    "login": (
        "NASA refused the login. Check the user and password in ~/.netrc by signing in at "
        f"https://{EARTHDATA}, and that the application 'NASA GESDISC DATA ARCHIVE' is "
        "authorized in your Earthdata profile (docs/live_downloads.md, step 1)"),
}


def ok(what: str, detail: str = "") -> None:
    print(f"  ok    {what}" + (f": {detail}" if detail else ""))


def fail(what: str, detail: str, hint: str) -> None:
    print(f"  FAIL  {what}: {detail}\n        → {hint}")


def check_netrc() -> bool:
    path = Path(os.environ.get("NETRC", Path.home() / ".netrc"))
    if not path.exists():
        fail("~/.netrc", "not found", HINTS["netrc-missing"])
        return False
    good = True
    if path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        fail("~/.netrc", "readable by others", HINTS["netrc-mode"])
        good = False
    try:
        entry = netrc.netrc(str(path)).authenticators(EARTHDATA)
    except (netrc.NetrcParseError, OSError) as e:
        fail("~/.netrc", f"cannot be read ({e.__class__.__name__})", HINTS["netrc-missing"])
        return False
    if not entry or not entry[0] or not entry[2]:
        fail("~/.netrc", f"no login for {EARTHDATA}", HINTS["netrc-entry"])
        return False
    if good:
        ok("~/.netrc", f"Earthdata login for user '{entry[0]}', private file")
    return good


def check_hosts(http) -> bool:
    good = True
    for name, url in HOSTS.items():
        try:
            r = http.get(url, timeout=(15, 30), allow_redirects=True)
            ok(name, f"HTTP {r.status_code}")
        except Exception as e:                                   # noqa: BLE001
            fail(name, f"{url}: {e.__class__.__name__}", HINTS["network"])
            good = False
    return good


def _template(data: Path, truth: str) -> fetch.Template | None:
    files = sorted((data / ARCHIVE[truth]).glob("[0-9][0-9][0-9][0-9].nc"))
    return fetch.Template.from_file(files[-1]) if files else None


def check_download(data: Path, truth: str, day: date, http) -> bool:
    name = fetch.SOURCES[truth]
    tpl = _template(data, truth)
    if tpl is None:
        fail(name, f"no archive year under {data / ARCHIVE[truth]}",
             "pass --data <the country's data folder>, the one the handover filled")
        return False
    with tempfile.TemporaryDirectory() as tmp:
        f = fetch.Fetcher(Path(tmp), http)
        try:
            v = f.day(truth, day, tpl)
        except PermissionError as e:
            fail(name, str(e).split(":")[0], HINTS["login"])
            return False
        except fetch.NotPublished:
            fail(name, f"{day} is not published yet", "try an earlier day with --day")
            return False
        except fetch.Unreachable as e:
            fail(name, str(e)[:120], HINTS["network"])
            return False
        except ValueError as e:                       # an HTML page instead of the file
            fail(name, str(e)[:120], HINTS["login"])
            return False
    valid = v[v == v]
    unit = "mm/day" if truth == "imerg" else "°C"
    mean = float(valid.mean()) * (24 if truth == "imerg" else 1) if valid.size else float("nan")
    ok(name, f"{day}: {v.shape[0]}×{v.shape[1]} cells, mean {mean:.2f} {unit}, "
             f"{f.bytes / 1e6:.2f} MB downloaded")
    return True


def default_days(today: date) -> dict[str, date]:
    """A day each provider has certainly published: IMERG Late three days back, and the
    first day of the newest CHIRTS month already posted."""
    y, m = today.year, today.month
    while cal.chirts_month_available(y, m) > today:
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    return {"imerg": today - timedelta(days=3), "chirts": date(y, m, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="data/tanzania", type=Path,
                    help="the country's data folder (default: data/tanzania)")
    ap.add_argument("--day", type=date.fromisoformat, default=None,
                    help="the day to download from both sources (default: a recent one)")
    a = ap.parse_args(argv)
    http = fetch.session()
    days = default_days(date.today())
    if a.day:
        days = {k: a.day for k in days}
    print("1. Earthdata login")
    r1 = check_netrc()
    print("2. Network")
    r2 = check_hosts(http)
    print("3. One day from each source")
    r3 = all([check_download(a.data, t, days[t], http) for t in ("imerg", "chirts")])
    good = r1 and r2 and r3
    print("\nall checks passed: the runner can download the truths" if good else
          "\nsome checks failed: fix them before starting the runner")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
