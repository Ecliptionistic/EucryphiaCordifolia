FILES = [
    "omp_results_1.txt",
    "omp_results_pi.txt",
    "omp_results_base.txt"
]


'''
Строки вида: потоки^N^L^общее_время^время_расчёта
Для каждой тройки (столбцы 1-3) в столбцах 4 и 5 отбрасывается наибольшее значение.
Остальные усредняются. Если значение одно, оно берётся как есть.
'''

def average(values):
    if len(values) > 1:
        values = sorted(values)[:-1]
    return round(sum(values) / len(values), 4)


for name in FILES:
    groups = {}
    with open(name, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("^")
            if len(parts) < 5:
                continue
            key = tuple(parts[:3])
            groups.setdefault(key, ([], []))
            groups[key][0].append(float(parts[3]))
            groups[key][1].append(float(parts[4]))

    out_name = name.rsplit(".", 1)[0] + "_avg.txt"
    with open(out_name, "w", encoding="utf-8") as out:
        for key, (total, calc) in groups.items():
            out.write("^".join(key) + f"^{average(total):.4f}^{average(calc):.4f}\n")