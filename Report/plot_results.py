"""Build Matplotlib PNG/PDF plots, LaTeX tables and CSV files from the logs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from parse_results import ROOT, aggregate, export, load_runs, read_errors

SIZES = (128, 256, 512)
LENGTHS = ("1", "pi")
WORKERS = (1, 4, 8, 16, 32, 48)
HYBRID_LAYOUTS = ((1, 1), (1, 4), (2, 4), (4, 4), (8, 4), (12, 4))
SLURM = {
    "slurm_omp": ("OpenMP", "#0072B2", "o"),
    "slurm_mpi": ("MPI, 1 узел", "#D55E00", "s"),
    "slurm_mpi_extra": ("MPI, запрос 2 узлов", "#009E73", "^"),
    "slurm_hybrid": ("MPI+OpenMP", "#8E559C", "D"),
}


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=220)
    fig.savefig(output / f"{name}.pdf")
    plt.close(fig)


def plot_slurm(series, output):
    metrics = (("total", "Полное время, с"), ("speedup", "Ускорение"),
               ("efficiency", "Эффективность, %"))
    for metric, label in metrics:
        fig, axes = plt.subplots(2, 3, figsize=(10, 5.7), layout="constrained",
                                 sharex=True, sharey=True)
        for row, length in enumerate(LENGTHS):
            for col, size in enumerate(SIZES):
                ax = axes[row, col]
                for name, (legend, color, marker) in SLURM.items():
                    factor = 100 if metric == "efficiency" else 1
                    points = sorted((p * t, factor * result[metric])
                                    for (p, t, n, side), result in series[name].items()
                                    if (n, side) == (size, length))
                    ax.plot(*zip(*points), label=legend, color=color, marker=marker, ms=4)
                if metric == "total":
                    serial = series["slurm_seq"][1, 1, size, length]["total"]
                    ax.axhline(serial, color="0.45", linestyle="--", label="Последовательная")
                    ax.set_yscale("log")
                else:
                    ideal = WORKERS if metric == "speedup" else [100] * len(WORKERS)
                    ax.plot(WORKERS, ideal, "--", color="0.45", label="Идеал")
                    ax.set_ylim(bottom=0)
                ax.set_xscale("log", base=2)
                ax.set_xticks(WORKERS, labels=WORKERS)
                side = r"\pi" if length == "pi" else length
                ax.set_title(rf"$N={size},\quad L={side}$")
                ax.grid(axis="y", alpha=0.25)
                if col == 0:
                    ax.set_ylabel(label)
                if row == 1:
                    ax.set_xlabel("Процессы / нити, $p$")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=5, frameon=False)
        save_figure(fig, output, f"slurm_{metric}")


def plot_polus(series, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained")
    for length, color, label in (("1", "#0072B2", "L = 1"), ("pi", "#D55E00", "L = π")):
        seq = [series["polus_seq"][1, 1, n, length] for n in SIZES]
        cuda = [series["polus_cuda"][1, 1, n, length] for n in SIZES]
        axes[0].plot(SIZES, [row["total"] for row in seq], "s--", color=color,
                     label=f"Последовательная, {label}")
        axes[0].plot(SIZES, [row["total"] for row in cuda], "o-", color=color,
                     label=f"MPI+CUDA, {label}")
        axes[1].plot(SIZES, [row["speedup"] for row in cuda], "o-", color=color, label=label)
    axes[0].set(yscale="log", ylabel="Полное время, с")
    axes[1].set(ylabel="Ускорение MPI+CUDA, 1 GPU", ylim=(0, None))
    for ax in axes:
        ax.set(xlabel="Число интервалов N", xticks=SIZES)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    save_figure(fig, output, "polus")


def plot_errors(samples, output):
    fig, ax = plt.subplots(figsize=(7.1, 2.8), layout="constrained")
    ax.plot(*zip(*samples), color="#0072B2")
    ax.set(xlabel="Номер временного слоя", ylabel="Максимальная погрешность",
           xlim=(0, samples[-1][0]), ylim=(0, None))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax.grid(alpha=0.25)
    save_figure(fig, output, "error")


def plot_grid_errors(series, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained", sharey=True)
    for ax, length in zip(axes, LENGTHS):
        hybrid = [max(row["max_err"] for (_, _, n, side), row in series["slurm_hybrid"].items()
                      if (n, side) == (size, length)) for size in SIZES]
        cuda = [series["polus_cuda"][1, 1, n, length]["max_err"] for n in SIZES]
        ax.plot(SIZES, hybrid, "o-", ms=9, mfc="none", color="#0072B2", label="MPI+OpenMP (Slurm)")
        ax.plot(SIZES, cuda, "x", color="#D55E00", label="MPI+CUDA (Polus)")
        ax.set(title="L = 1" if length == "1" else "L = π", xlabel="Число интервалов N",
               yscale="log", xticks=SIZES)
        ax.grid(axis="y", which="both", alpha=0.25)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Максимальная погрешность")
    save_figure(fig, output, "error_by_grid")


def write_rows(output, name, rows):
    lines = [" & ".join(map(str, row)) + r" \\" for row in rows]
    lines.append(r"\bottomrule")
    (output / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(series, output):
    for length in LENGTHS:
        rows = []
        for size in SIZES:
            for workers in (0, *WORKERS):
                fields = [size if workers == 0 else "", workers or "--"]
                if workers == 0:
                    base = series["slurm_seq"][1, 1, size, length]
                    fields.extend([f'{base["total"]:.4f}', f'{base["loop"]:.4f}', "1.00"])
                    fields.extend(["--"] * 6)
                else:
                    for name in ("slurm_omp", "slurm_mpi", "slurm_mpi_extra"):
                        key = (1, workers) if name == "slurm_omp" else (workers, 1)
                        item = series[name][*key, size, length]
                        fields.extend((f'{item["total"]:.4f}', f'{item["loop"]:.4f}',
                                       f'{item["speedup"]:.2f}'))
                rows.append(fields)
        write_rows(output, f"slurm_{length}", rows)

        rows = []
        for (p, t, n, side), item in sorted(series["slurm_hybrid"].items(),
                                            key=lambda pair: (pair[0][2], *pair[0][:2])):
            if side == length:
                rows.append([n, p, t, *(f"{item[k]:.5f}" for k in ("total", "loop", "calc",
                             "pack", "mpi", "init")), f'{item["speedup"]:.2f}'])
        write_rows(output, f"hybrid_{length}", rows)

    rows = []
    labels = ("OpenMP", "MPI, 1 узел", "MPI, запрос 2 узлов", "MPI+OpenMP")
    layouts = ([(1, p) for p in WORKERS], [(p, 1) for p in WORKERS],
               [(p, 1) for p in WORKERS], HYBRID_LAYOUTS)
    for length in LENGTHS:
        for size in SIZES:
            for index, (name, label, layout) in enumerate(zip(SLURM, labels, layouts)):
                speeds = [f'{series[name][p, q, size, length]["speedup"]:.2f}' for p, q in layout]
                side = r"$\pi$" if length == "pi" else length
                rows.append([side if index == 0 else "", size if index == 0 else "", label, *speeds])
    write_rows(output, "slurm_summary", rows)

    rows = []
    for name, mode in (("polus_seq", "Seq"), ("polus_cuda", "MPI+CUDA")):
        for (p, t, n, side), item in sorted(series[name].items(),
                                            key=lambda pair: (pair[0][2], pair[0][3], pair[0][1])):
            err = f'{item["max_err"]:.6e}' if "max_err" in item else "--"
            rows.append([mode, n, r"$\pi$" if side == "pi" else side, item["repeats"],
                         f'{item["total"]:.4f}', f'{item["loop"]:.4f}',
                         f'{item["speedup"]:.2f}', err])
    write_rows(output, "polus", rows)

    labels = {
        "total": "Полное время",
        "init": "Инициализация",
        "loop": "Цикл по времени",
        "kernel": "Вычислительные ядра",
        "err": "Проверка погрешности",
        "pack": "Упаковка граней",
        "d2h": r"Грани, GPU $\to$ CPU",
        "mpi": "Вызовы MPI для обмена",
        "h2d": r"Грани, CPU $\to$ GPU",
        "unpack": "Распаковка граней",
        "full_d2h": r"Полный слой, GPU $\to$ CPU",
        "full_h2d": r"Полный слой, CPU $\to$ GPU",
        "finalize": "Освобождение буферов",
    }
    rows = []
    for metric, label in labels.items():
        values = [series["polus_cuda"][1, 1, n, side][metric]
                  for n in SIZES for side in LENGTHS]
        rows.append([label, *(f"{value:.6f}" for value in values)])
    rows.append([r"Обмен между GPU$^{*}$", *(["--"] * (len(SIZES) * len(LENGTHS)))])
    write_rows(output, "cuda_profile", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="workspace with original logs")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = list(load_runs(args.root))
    series = aggregate(runs)
    export(args.output.parent, runs, series)
    write_tables(series, args.output)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    plot_slurm(series, args.output)
    plot_polus(series, args.output)
    plot_grid_errors(series, args.output)
    plot_errors(read_errors(args.root / "MPI/step_err_128_1.txt"), args.output)


if __name__ == "__main__":
    main()
