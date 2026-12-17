import sys
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

N = 128
# N = 256
# N = 512

# L = 1
L = 'pi'

T = 0.01
K = 200

files = sorted(glob.glob(f"frames/u_*_{N}_{L}.bin"))
if not files:
    print(f"frames/u_*_{N}_{L}.bin")
    print("Нет файлов для N =", N, "L =", L)
    sys.exit(1)

frames = [np.fromfile(f, dtype=np.float64).reshape(N + 1, N + 1, N + 1) for f in files]

Lval = np.pi if L == "pi" else float(L)
h = Lval / N
tau = T / K

idx = np.arange(0, N + 1, 1)
X, Y, Z = np.meshgrid(idx, idx, idx, indexing="ij")
X, Y, Z = X.ravel(), Y.ravel(), Z.ravel()

vmax = np.abs(frames[0]).max()
cmap = plt.get_cmap("coolwarm")
norm = Normalize(vmin=-vmax, vmax=vmax)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(projection="3d")

sm = ScalarMappable(norm=norm, cmap=cmap)
cbar = fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.1)
cbar.set_label("u")

params = (f"N   = {N}\n"
          f"L   = {L}\n"
          f"T   = {T}\n"
          f"K   = {K}\n"
          f"h   = {h:.4f}\n"
          f"tau = {tau:.4f}")
fig.text(0.02, 0.97, params, va="top", family="monospace",
         bbox=dict(facecolor="white", alpha=0.8))

def draw(t):
    ax.clear()
    u = frames[t].ravel()

    colors = cmap(norm(u))
    colors[:, 3] = np.abs(u) / vmax * 0.5
    mask = np.abs(u) > 0.05 * vmax
    ax.scatter(X[mask], Y[mask], Z[mask], c=colors[mask], s=15)

    ax.set_xlim(0, N)
    ax.set_ylim(0, N)
    ax.set_zlim(0, N)

    ax.set_title(f"Шаг {t}, t = {t * tau:.3f}")

anim = FuncAnimation(fig, draw, frames=len(frames))
anim.save(f"Wave_{N}_{L}.gif", writer=PillowWriter(fps=20))
