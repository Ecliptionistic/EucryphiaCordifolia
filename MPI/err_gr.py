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

plt.figure(figsize=(8, 5))
plt.plot(steps, errs)
plt.xlabel("Шаг по времени n")
plt.ylabel("Максимальная ошибка")
plt.title("Ошибка от шага: " + path)
plt.grid(True)
plt.tight_layout()
plt.savefig("step_err.png", dpi=150)
plt.show()
