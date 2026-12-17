import sys
import matplotlib.pyplot as plt

path = "step_err_128_1.txt"

steps = []
errs = []

with open(path) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        a, b = line.split("^")
        steps.append(int(a))
        errs.append(float(b))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(steps, errs)
ax1.set_xlabel("Шаг по времени n")
ax1.set_ylabel("Максимальная ошибка")
ax1.set_title("Линейная шкала")
ax1.grid(True)

ax2.plot(steps[1:], errs[1:])
ax2.set_yscale("log")
ax2.set_xlabel("Шаг по времени n")
ax2.set_ylabel("Максимальная ошибка")
ax2.set_title("Логарифмическая шкала")
ax2.grid(True, which="both")

fig.suptitle(path)
plt.tight_layout()
plt.savefig("step_err.png", dpi=150)
plt.show()
