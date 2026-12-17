import glob
import os
import re
import sys
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import SymLogNorm, Normalize
from PIL import Image

FIELD = "err"      # "err" - ошибка, "sol" - численное решение
N = 128
L = "1"           # "1", "pi" и т.п. (как в аргументе запуска программы)
T = 1.2
K = None
DIR = "/home/ecliptionist/Documents/Cunoniaceae/SPK/CUDA/frames"
STEP = 2           # прореживание сетки при показе (2 - в 8 раз меньше точек)
EVERY = 1          # брать каждый EVERY-й кадр
DECADES = 3
THR = 0.1
FPS = 20
OUT = "CUDA_Err.gif"
WORKERS = os.cpu_count() or 1   # число процессов отрисовки
MAX_POINTS = 1000000              # максимум точек на кадр (остаются самые большие по модулю)
DPI = 70
POINT_SIZE = 10

field = FIELD
pattern = os.path.join(DIR, f"{field}_*_{N:03d}_{L}.bin")
files = sorted(glob.glob(pattern))
if not files:
    print("Нет файлов:", pattern)
    sys.exit(1)

num = lambda fn: int(re.match(rf"{field}_(\d+)_", os.path.basename(fn)).group(1))
nums = [num(f) for f in files]
files = files[::EVERY]
nums = nums[::EVERY]

K = K if K else max(nums)
shape = (N + 1,) * 3
Lval = np.pi if L == "pi" else float(L)
h = Lval / N
tau = T / K
S = STEP


def load(i):
    mm = np.memmap(files[i], dtype=np.float64, mode="r", shape=shape)
    arr = np.array(mm[::S, ::S, ::S])
    del mm
    return arr


def frame_max(i):
    return float(np.abs(load(i)).max())


# ---- состояние, заполняется в main до создания Pool (fork копирует его в процессы) ----
vmax = lo = norm = cmap = None
_fig = _ax = None


def setup_fig():
    global _fig, _ax
    _fig = plt.figure(figsize=(8, 6))
    _ax = _fig.add_subplot(projection="3d")
    _fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=_ax, shrink=0.7, pad=0.1).set_label(label)
    params = (f"N   = {N}\nL   = {L}\nT   = {T}\nK   = {K}\n"
              f"h   = {h:.4f}\ntau = {tau:.4f}\nmax = {vmax:.2e}\n"
              f"{shown}\nшаг сетки при показе = {S}")
    _fig.text(0.02, 0.97, params, va="top", family="monospace",
              bbox=dict(facecolor="white", alpha=0.8))


def render(t):
    if _fig is None:
        setup_fig()
    ax = _ax
    ax.clear()
    v = load(t)
    ax.set_xlim(0, N); ax.set_ylim(0, N); ax.set_zlim(0, N)
    i, j, k = np.nonzero(np.abs(v) > lo)
    if i.size:
        vals = v[i, j, k]
        if i.size > MAX_POINTS:
            idx = np.argpartition(np.abs(vals), -MAX_POINTS)[-MAX_POINTS:]
            i, j, k, vals = i[idx], j[idx], k[idx], vals[idx]
        colors = cmap(norm(vals))
        if field == "err":
            colors[:, 3] = np.clip(0.15 + 0.7 * np.log10(np.abs(vals) / lo) / DECADES, 0.05, 0.85)
        else:
            colors[:, 3] = np.clip(0.15 + 0.7 * np.abs(vals) / vmax, 0.05, 0.85)
        ax.scatter(i * S, j * S, k * S, c=colors, s=POINT_SIZE, depthshade=False)
    n = nums[t]
    ax.set_title(f"Шаг {n}, t = {n * tau:.3f}, max|{field}| = {np.abs(v).max():.2e}")
    _fig.set_dpi(DPI)
    _fig.canvas.draw()
    return np.asarray(_fig.canvas.buffer_rgba())[:, :, :3].copy()


if __name__ == "__main__":
    print(f"Процессов: {WORKERS}, кадров: {len(files)}")
    with Pool(WORKERS) as pool:
        print("Поиск максимума по всем файлам...")
        vmax = max(pool.map(frame_max, range(len(files))))
    print(f"max|{field}| = {vmax:.3e}")
    if vmax == 0:
        print("Все значения равны нулю, рисовать нечего")
        sys.exit(1)

    if field == "err":
        lo = vmax * 10 ** (-DECADES)
        norm = SymLogNorm(linthresh=lo, vmin=-vmax, vmax=vmax)
        label = "e = u_числ − u_аналит (логарифмическая шкала)"
        shown = f"показано |e| > {lo:.1e}"
    else:
        lo = vmax * THR
        norm = Normalize(vmin=-vmax, vmax=vmax)
        label = "u (численное решение)"
        shown = f"показано |u| > {lo:.1e}"
    cmap = plt.get_cmap("coolwarm")

    # Pool создаётся после заполнения глобальных переменных: процессы наследуют их (fork)
    with Pool(WORKERS) as pool:
        imgs = []
        for c, arr in enumerate(pool.imap(render, range(len(files)))):
            print(f"\rКадр {c + 1} / {len(files)}", end="", flush=True)
            imgs.append(Image.fromarray(arr))

    imgs[0].save(OUT, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / FPS), loop=0)
    print(f"\nГотово: {OUT}")

