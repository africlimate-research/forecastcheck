"""The operational runner's pieces: when truths come out, when to run, and what it did.

Pure date arithmetic lives in :mod:`verification.ops.calendar`, the runner's memory in
:mod:`verification.ops.state`. Both are shared by ``scripts/simulate_operational.py``
(the replay of 2025 on a workstation) and the future ``scripts/operational.sh``.
"""
