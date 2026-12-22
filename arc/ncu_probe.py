"""Empirical Nsight Compute (ncu) hardware-counter probe and Option-2 roofline fallback.

Option 3 (primary): collects `dram__throughput.avg.pct_of_peak_sustained_elapsed` and
`sm__throughput.avg.pct_of_peak_sustained_elapsed` per kernel on a single representative step,
computing empirical recoverable time as `measured_ms * (1 - max(u_dram, u_sm))`.

Option 2 (automatic fallback): when `ncu` is absent or perf counters are blocked by host policy
(`RmProfilingAdminOnly != 0` or exclusive profiler lock), falls back to sanity-checked analytical
roofline floors (`0 < floor_ms < measured_ms`), failing safe to `measured_ms` with `floor_invalid=True`
whenever a floor formula violates physics (`floor_ms >= measured_ms`).
"""
from __future__ import annotations

import csv
import io
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

DEFAULT_NCU_GLOBS: tuple[str, ...] = (
    "/opt/nvidia/nsight-compute/*/ncu",
    "/usr/local/cuda*/bin/ncu",
    "/usr/local/cuda*/nsight-compute*/ncu",
)
NVIDIA_PARAMS = Path("/proc/driver/nvidia/params")
NCU_DRAM_METRIC = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
NCU_SM_METRIC = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
NCU_METRICS: tuple[str, str] = (NCU_DRAM_METRIC, NCU_SM_METRIC)
_VER_RE = re.compile(r"\d+")


@dataclass(frozen=True)
class NcuEnv:
    ncu_bin: Path
    version: str


def _ver_key(path: Path) -> tuple[int, ...]:
    nums = [int(x) for x in _VER_RE.findall(str(path))]
    return tuple(nums) if nums else (0,)


def find_ncu(globs: Sequence[str] = DEFAULT_NCU_GLOBS) -> Path | None:
    """Locate the newest executable `ncu` binary on this host."""
    found: list[Path] = []
    which = shutil.which("ncu")
    if which:
        found.append(Path(which))
    for pattern in globs:
        for p in sorted(Path("/").glob(pattern.lstrip("/"))):
            if p.is_file() and os.access(p, os.X_OK):
                found.append(p)
    if not found:
        return None
    return max(set(found), key=_ver_key)


def probe_ncu(
    *,
    globs: Sequence[str] = DEFAULT_NCU_GLOBS,
    params_path: Path = NVIDIA_PARAMS,
    run_fn=subprocess.run,
) -> tuple[NcuEnv | None, str]:
    """Return `(NcuEnv, "")` when Option 3 `ncu` counters are usable on this host, else `(None, reason)`."""
    ncu = find_ncu(globs)
    if ncu is None:
        return None, "ncu binary not found on host"
    if params_path.is_file():
        try:
            text = params_path.read_text(errors="replace")
        except OSError as exc:
            return None, f"cannot read {params_path}: {exc}"
        match = re.search(r"^RmProfilingAdminOnly:\s*(\d+)", text, re.MULTILINE)
        if match is not None and match.group(1) != "0":
            return None, f"{params_path} sets RmProfilingAdminOnly={match.group(1)} (admin required)"
    try:
        proc = run_fn([str(ncu), "--version"], capture_output=True, text=True, timeout=10)
    except Exception as exc:  # noqa: BLE001
        return None, f"ncu --version failed: {type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        return None, f"ncu --version exited rc={proc.returncode}"
    ver_line = next((ln.strip() for ln in (proc.stdout or "").splitlines() if "Version" in ln), "unknown")
    return NcuEnv(ncu_bin=ncu, version=ver_line), ""


def build_ncu_command(
    ncu_bin: Path | str,
    target_argv: Sequence[str],
    *,
    nvtx_include: str | None = None,
    launch_count: int | None = None,
    metrics: Sequence[str] = NCU_METRICS,
) -> list[str]:
    """Build a bounded, CSV-emitting `ncu` command for one representative step."""
    cmd = [
        str(ncu_bin),
        "--csv",
        "--target-processes",
        "all",
        "--metrics",
        ",".join(metrics),
    ]
    if nvtx_include:
        cmd += ["--nvtx", "--nvtx-include", nvtx_include]
    if launch_count is not None and launch_count > 0:
        cmd += ["--launch-count", str(int(launch_count))]
    cmd.extend(str(a) for a in target_argv)
    return cmd


def parse_ncu_csv(csv_text: str) -> list[dict[str, object]]:
    """Parse `ncu --csv` output into per-kernel utilization records.

    Returns a list of dicts: `{"kernel": str, "u_dram": float, "u_sm": float, "util": float, "nvtx": str}`.
    """
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("==")]
    header_idx = next((i for i, ln in enumerate(lines) if "Kernel Name" in ln and "Metric Name" in ln), None)
    if header_idx is None:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    by_id: dict[tuple[str, str], dict[str, object]] = {}
    for row in reader:
        kid = str(row.get("ID") or "0").strip()
        kname = str(row.get("Kernel Name") or "").strip()
        mname = str(row.get("Metric Name") or "").strip()
        raw_val = str(row.get("Metric Value") or "").replace(",", "").strip()
        if not kname or not mname:
            continue
        try:
            val = float(raw_val) / 100.0
        except ValueError:
            continue
        nvtx = str(row.get("NVTX") or row.get("NVTX Range") or "").strip()
        rec = by_id.setdefault((kid, kname), {"kernel": kname, "u_dram": 0.0, "u_sm": 0.0, "nvtx": nvtx})
        if mname == NCU_DRAM_METRIC:
            rec["u_dram"] = max(float(rec["u_dram"]), val)
        elif mname == NCU_SM_METRIC:
            rec["u_sm"] = max(float(rec["u_sm"]), val)
    out: list[dict[str, object]] = []
    for rec in by_id.values():
        util = min(1.0, max(0.0, max(float(rec["u_dram"]), float(rec["u_sm"]))))
        out.append({**rec, "util": round(util, 4)})
    return out


def empirical_recoverable_ms(
    kernels: Iterable[Mapping[str, object]],
    *,
    classify_fn=None,
) -> dict[str, dict[str, float]]:
    """Aggregate Option-3 `ncu` kernel records into per-subphase measured and recoverable milliseconds.

    Each input record supplies `measured_ms` (or `ms`) plus `util` (or `u_dram`/`u_sm`) and optional `subphase`.
    """
    buckets: dict[str, dict[str, float]] = {}
    for k in kernels:
        ms = float(k.get("measured_ms") if k.get("measured_ms") is not None else (k.get("ms") or 0.0))
        if ms <= 0.0:
            continue
        if k.get("util") is not None:
            util = min(1.0, max(0.0, float(k["util"])))
        else:
            util = min(1.0, max(0.0, max(float(k.get("u_dram") or 0.0), float(k.get("u_sm") or 0.0))))
        sub = str(k.get("subphase") or (classify_fn(str(k.get("kernel") or "")) if classify_fn else "other"))
        b = buckets.setdefault(sub, {"measured_ms": 0.0, "recoverable_ms": 0.0})
        b["measured_ms"] += ms
        b["recoverable_ms"] += ms * (1.0 - util)
    for b in buckets.values():
        b["measured_ms"] = round(b["measured_ms"], 4)
        b["recoverable_ms"] = round(b["recoverable_ms"], 4)
        b["eff_util"] = round(1.0 - (b["recoverable_ms"] / b["measured_ms"]) if b["measured_ms"] > 0 else 0.0, 4)
    return buckets


def option2_recoverable_ms(measured_ms: float, floor_ms: float | None) -> tuple[float, bool]:
    """Option-2 fallback: sanity-checked analytical roofline gap with fail-safe measured-time fallback.

    Returns `(recoverable_ms, floor_invalid)`:
    - Valid floor (`0 < floor_ms < measured_ms`): `(measured_ms - floor_ms, False)`.
    - Unmodeled (`floor_ms is None or floor_ms <= 0`): `(measured_ms, False)`.
    - Invalid floor (`floor_ms >= measured_ms`, e.g. dense floor on active MoE): `(measured_ms, True)`.
    """
    meas = max(0.0, float(measured_ms))
    if meas <= 0.0:
        return 0.0, False
    if floor_ms is None or float(floor_ms) <= 0.0:
        return meas, False
    fl = float(floor_ms)
    if fl >= meas:
        return meas, True  # fail safe: never silently zero out a real bottleneck
    return meas - fl, False
