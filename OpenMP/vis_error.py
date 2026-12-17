import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.cm import ScalarMappable
from matplotlib.colors import SymLogNorm

N = 128
# N = 256
# N = 512

L = 1
# L = 'pi'

T = 0.01
K = 500

STEP = 2
DECADES = 3

files = sorted(glob.glob(f"frames/err_*_{N}_{L}.bin"))
if not files:
    print("Нет файлов для N =", N, "L =", L)
    sys.exit(1)

shape = (N + 1, N + 1, N + 1)

Lval = np.pi if L == "pi" else float(L)
h = Lval / N
tau = T / K

def load(i):
    mm = np.memmap(files[i], dtype=np.float64, mode="r", shape=shape)
    e = np.array(mm[::STEP, ::STEP, ::STEP])
    del mm
    return e

print("Поиск максимума ошибки по всем файлам...")
vmax = 0.0
for i in range(len(files)):
    vmax = max(vmax, np.abs(load(i)).max())
print(f"max|e| = {vmax:.3e}")

if vmax == 0:
    print("Все значения равны нулю, рисовать нечего")
    sys.exit(1)

lo = vmax * 10 ** (-DECADES)

cmap = plt.get_cmap("coolwarm")
norm = SymLogNorm(linthresh=lo, vmin=-vmax, vmax=vmax)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(projection="3d")

sm = ScalarMappable(norm=norm, cmap=cmap)
cbar = fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.1)
cbar.set_label("e = u_числ − u_аналит (логарифмическая шкала)")

params = (f"N   = {N}\n"
          f"L   = {L}\n"
          f"T   = {T}\n"
          f"K   = {K}\n"
          f"h   = {h:.4f}\n"
          f"tau = {tau:.4f}\n"
          f"max|e| = {vmax:.2e}\n"
          f"показано |e| > {lo:.1e}\n"
          f"шаг сетки при показе = {STEP}")
fig.text(0.02, 0.97, params, va="top", family="monospace",
         bbox=dict(facecolor="white", alpha=0.8))

def draw(t):
    print(f"\rКадр {t + 1} / {len(files)}", end="", flush=True)
    ax.clear()

    e = load(t)
    emax = np.abs(e).max()

    ax.set_xlim(0, N)
    ax.set_ylim(0, N)
    ax.set_zlim(0, N)

    i, j, k = np.nonzero(np.abs(e) > lo)
    if i.size > 0:
        ev = e[i, j, k]
        colors = cmap(norm(ev))
        colors[:, 3] = 0.15 + 0.7 * np.log10(np.abs(ev) / lo) / DECADES
        ax.scatter(i * STEP, j * STEP, k * STEP, c=colors, s=10, depthshade=False)

    ax.set_title(f"Шаг {t}, t = {t * tau:.3f}, max|e| = {emax:.2e}")

anim = FuncAnimation(fig, draw, frames=len(files))
anim.save(f"Err_{N}_{L}.gif", writer=PillowWriter(fps=20), dpi=80)

plt.close(fig)
print(f"\nГотово: Err_{N}_{L}.gif")
