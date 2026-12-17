"""График максимальной ошибки по шагам.
Запуск: python plot_step_err.py (параметры - в блоке ПАРАМЕТРЫ)
Формат файла (его пишут программы *_vis): строки "шаг ^ ошибка".
"""
import matplotlib
import matplotlib.pyplot as plt

# ================= ПАРАМЕТРЫ (менять здесь) =================
PATH = "/home/ecliptionist/Documents/Cunoniaceae/SPK/OpenMP/frames/step_err_128_1.txt"
OUT = "OpenMP+MPI_step_err.png"
SHOW = False       # True - открыть окно, False - только сохранить
# =============================================================

if not SHOW:
    matplotlib.use("Agg")

steps, errs = [], []
with open(PATH) as f:
    for line in f:
        line = line.strip()
        if line:
            s, e = line.split("^")
            steps.append(int(s))
            errs.append(float(e))

plt.figure(figsize=(8, 5))
plt.plot(steps, errs)
plt.xlabel("Шаг по времени n")
plt.ylabel("Максимальная ошибка")
plt.title("OpenMP+MPI - Ошибка от шага. T = 1.2")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT, dpi=150)
print("Сохранено:", OUT)
if SHOW:
    plt.show()
