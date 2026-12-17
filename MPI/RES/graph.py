import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

FILE = "mpi_ALL.txt"
OUT = "plots.png"
TIME_COLUMN = 4
SEQ_LABEL = "Последовательный вариант"
L_ORDER = ["1", "pi"]

data = {}   # data[L][N][threads] = время; threads = 0 -- последовательный вариант
with open(FILE, encoding="utf-8") as f:
    for line in f:
        p = line.strip().split("^")
        if len(p) < 5:
            continue
        data.setdefault(p[2], {}).setdefault(int(p[1]), {})[int(p[0])] = float(p[TIME_COLUMN])

Ls = [L for L in L_ORDER if L in data] + [L for L in data if L not in L_ORDER]
fig, axes = plt.subplots(3, len(Ls), figsize=(6.5 * len(Ls), 15), squeeze=False)

for ax in axes.flat:
    ax.set_xscale("log")
    ax.set_yscale("log")

for col, L in enumerate(Ls):
    by_n = data[L]
    Ns = sorted(by_n)
    par = sorted({t for n in Ns for t in by_n[n] if t > 0})
    has_seq = any(0 in by_n[n] for n in Ns)
    seq_x = par[0] / 2 if par else 1          # место последовательного варианта левее всех потоков
    xpos = lambda t: seq_x if t == 0 else t
    ticks = ([seq_x] if has_seq else []) + par
    tick_labels = ([SEQ_LABEL.replace(" ", "\n")] if has_seq else []) + [str(t) for t in par]

    ax = axes[0][col]
    for N in Ns:
        ts = sorted(by_n[N])
        ax.plot([xpos(t) for t in ts], [by_n[N][t] for t in ts], "o-", label=f"N={N}")
    ax.set(title=f"L={L}: время от числа потоков", ylabel="Время, с")

    ax = axes[1][col]
    for N in Ns:
        ts = sorted(by_n[N])
        base = by_n[N][0] if 0 in by_n[N] else by_n[N][ts[0]] * ts[0]
        ax.plot([xpos(t) for t in ts], [base / by_n[N][t] for t in ts], "o-", label=f"N={N}")
    ax.plot(par, par, "k--", label="идеал")
    ax.set(title=f"L={L}: ускорение", ylabel="Ускорение")

    for r in (0, 1):
        axes[r][col].set_xlabel("Потоки")
        axes[r][col].set_xticks(ticks)
        axes[r][col].set_xticklabels(tick_labels)

    ax = axes[2][col]
    for t in sorted({t for n in Ns for t in by_n[n]}):
        ns = [N for N in Ns if t in by_n[N]]
        ax.plot(ns, [by_n[N][t] for N in ns], "o-",
                label=SEQ_LABEL if t == 0 else f"потоков: {t}")
    ax.set(title=f"L={L}: время от размера сетки", xlabel="N", ylabel="Время, с")
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])

for row in axes:
    for ax in row:
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

fig.tight_layout()
fig.savefig(OUT, dpi=130)
print("Сохранено:", OUT)

