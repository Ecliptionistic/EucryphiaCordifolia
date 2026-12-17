"""Normalize the Slurm and IBM Polus application logs."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
CPU = ("total", "loop")
HYBRID = CPU + ("calc", "pack", "mpi", "init", "max_err")
CUDA = CPU + ("kernel", "err", "pack", "d2h", "mpi", "h2d", "unpack",
              "full_d2h", "full_h2d", "init", "finalize", "max_err")
SOURCES = {
    "slurm_seq": ("seq", CPU, ("OpenMP/RES/omp_results_base.txt",)),
    "slurm_omp": ("omp", CPU, ("OpenMP/RES/omp_results_1.txt", "OpenMP/RES/omp_results_pi.txt")),
    "slurm_mpi": ("mpi", CPU, ("MPI/RES/mpi_results_1.txt", "MPI/RES/mpi_results_pi.txt")),
    "slurm_mpi_extra": ("mpi", CPU, ("MPI/Extra/mpi_results_1_multi.txt",
                                    "MPI/Extra/mpi_results_pi_multi.txt")),
    "slurm_hybrid": ("hybrid", HYBRID, ("OpenMP+MPI/RES/ompi_results_1.txt",
                                       "OpenMP+MPI/RES/ompi_results_pi.txt")),
    "mpi_legacy": ("mpi", CPU, ("MPI/RES/mpi_results.txt",)),
    "polus_seq": ("seq", CPU, ("Base/results/base_*.out",)),
    "polus_cuda": ("mpi", CUDA, ("CUDA/results/cuda_*.out",)),
}
METRICS = tuple(dict.fromkeys(HYBRID + CUDA))


@dataclass(frozen=True)
class Run:
    series: str
    key: tuple[int, int, int, str]
    values: dict[str, float]
    file: str
    line: int


def read_timings(path, root, series, mode, metrics):
    # A repeated LSF job can append failed attempts to a successful one.
    # Count application records, not LSF envelopes or scheduler CPU time.
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = [field.strip() for field in line.split("^")]
        if len(fields) < 2 or not fields[0].isdecimal():
            continue
        try:
            if mode == "hybrid":
                p, threads, size, length, *measurements = fields
            else:
                workers, size, length, *measurements = fields
                p, threads = (1, workers) if mode == "omp" else (workers, 1)
                if mode == "seq":
                    p = 1
            key = int(p), int(threads), int(size), length
            if min(key[:3]) < 1 or length not in {"1", "pi"}:
                raise ValueError("invalid configuration")
            values = dict(zip(metrics, map(float, measurements), strict=True))
            if any(not isfinite(value) or value < 0 for value in values.values()):
                raise ValueError("invalid measurement")
            if not 0 < values["loop"] <= values["total"]:
                raise ValueError("invalid total or loop time")
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        yield Run(series, key, values, path.relative_to(root).as_posix(), number)


def load_runs(root=ROOT):
    for series, (mode, metrics, patterns) in SOURCES.items():
        for pattern in patterns:
            paths = sorted(root.glob(pattern))
            if not paths:
                raise FileNotFoundError(root / pattern)
            for path in paths:
                rows = list(read_timings(path, root, series, mode, metrics))
                if not rows and not series.startswith("polus_"):
                    raise ValueError(f"{path}: application output missing")
                yield from rows


def trimmed_mean(values):
    ordered = sorted(values)
    return mean(ordered[:-1] if len(ordered) > 1 else ordered)


def aggregate(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[run.series, run.key].append(run.values)
    series = defaultdict(dict)
    for (name, key), samples in groups.items():
        values = {
            metric: (max if metric == "max_err" else trimmed_mean)(
                sample[metric] for sample in samples
            )
            for metric in samples[0]
        }
        series[name][key] = {
            **values,
            "repeats": len(samples),
            "total_min": min(sample["total"] for sample in samples),
            "total_max": max(sample["total"] for sample in samples),
        }
    for name, rows in series.items():
        if name == "mpi_legacy":
            continue
        base = series[f"{name.split('_')[0]}_seq"]
        for (p, threads, size, length), row in rows.items():
            row["speedup"] = base[1, 1, size, length]["total"] / row["total"]
            if name != "polus_cuda":
                row["efficiency"] = row["speedup"] / (p * threads)
    return series


def read_errors(path):
    samples = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            step, value = line.split("^")
            step, value = int(step), float(value)
            if step != len(samples) or not isfinite(value) or value < 0:
                raise ValueError("invalid step or error")
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        samples.append((step, value))
    if not samples:
        raise ValueError(f"{path}: no error records")
    return samples


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def export(output, runs, series):
    keys = ("series", "processes", "threads_per_process", "N", "L")
    write_csv(output / "runs.csv", keys + METRICS + ("file", "line"), (
        (run.series, *run.key, *(run.values.get(field) for field in METRICS), run.file, run.line)
        for run in runs
    ))
    metrics = ("repeats", "total_min", "total_max", "speedup", "efficiency") + METRICS
    write_csv(output / "timings.csv", keys + metrics, (
        (name, *key, *(values.get(field) for field in metrics))
        for name, rows in series.items() for key, values in sorted(rows.items())
    ))


if __name__ == "__main__":
    runs = list(load_runs())
    export(Path(__file__).parent, runs, aggregate(runs))
