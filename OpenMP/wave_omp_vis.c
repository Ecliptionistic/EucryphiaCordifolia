/*
Двоеглазов Роман Александрович 620 группа
Курс "Суперкомпьютерное моделирование и Технологии"

Задание 2. Вариант 1 (граничные условия 1-го рода по всем осям)
u = sin(pi*x/Lx) * sin(pi*y/Ly) * sin(pi*z/Lz) * cos(at * t)
at = pi * sqrt(1 / Lx^2 + 1 / Ly^2 + 1 / Lz^2)

Реализация: OpenMP. Расчёт + сохранение кадров для визуализации.
Переменные окружения не используются: параметры - #define ниже.

Запуск:
    OMP_NUM_THREADS=4 ./prog N L T
    OMP_NUM_THREADS=4 ./prog N Lx Ly Lz T
    (L = "pi" или число)

Файлы (папка frames/, читать: np.fromfile(name).reshape(N+1, N+1, N+1)):
    sol_<шаг>_<N>_<L>.bin  - численное решение
    err_<шаг>_<N>_<L>.bin  - ошибка (численное - аналитическое)
    step_err_<N>_<L>.txt   - максимум ошибки по шагам

Вывод (разделитель ^), секунды:
    threads ^ N ^ L ^ total ^ loop ^ init ^ dump ^ max_err
*/

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/stat.h>
#include <omp.h>

#define K_STEPS    500   // число шагов по времени
#define DUMP_EVERY 1     // сохранять каждые n шагов в frames/ (0 - не сохранять)
#define VERBOSE    1     // 1 - печатать подписи к строке с временами

#define PI 3.1415926535
#define u_an(x, y, z, t) (sin(PI * (x) / Lx) * sin(PI * (y) / Ly) * sin(PI * (z) / Lz) * cos(at * (t)))

static double wtime(void)
{
    struct timespec timey;
    clock_gettime(CLOCK_MONOTONIC_RAW, &timey);
    return (double)timey.tv_sec + timey.tv_nsec * 1e-9;
}

// запись одного кадра: решение и ошибка (на границе ошибка 0)
void dump_frame(const double *u, double *e, int n, double t, int N, const char *L,
                double Lx, double Ly, double Lz, double at)
{
    long sj = N + 1, si = sj * (N + 1), size = si * (N + 1);
    double hx = Lx / N, hy = Ly / N, hz = Lz / N;
    char name[128];
    FILE *f;

    // sprintf(name, "frames/sol_%03d_%03d_%s.bin", n, N, L);
    // f = fopen(name, "wb");
    // if (f == NULL) { printf("Не удалось открыть %s\n", name); exit(1); }
    // fwrite(u, sizeof(double), size, f);
    // fclose(f);

    for (int i = 0; i <= N; i++)
        for (int j = 0; j <= N; j++)
            for (int k = 0; k <= N; k++) {
                long ijk = i * si + j * sj + k;
                if (i == 0 || i == N || j == 0 || j == N || k == 0 || k == N)
                    e[ijk] = 0.0;
                else
                    e[ijk] = u[ijk] - u_an(i * hx, j * hy, k * hz, t);
            }

    // sprintf(name, "frames/err_%03d_%03d_%s.bin", n, N, L);
    // f = fopen(name, "wb");
    // if (f == NULL) { printf("Не удалось открыть %s\n", name); exit(1); }
    // fwrite(e, sizeof(double), size, f);
    // fclose(f);
}

void dump_step_err(const double *step_err, int K, int N, const char *L)
{
    char name[128];
    sprintf(name, "frames/step_err_%03d_%s.txt", N, L);
    FILE *f = fopen(name, "w");
    if (f == NULL) { printf("Не удалось открыть %s\n", name); return; }
    for (int n = 0; n <= K; n++)
        fprintf(f, "%d ^ %.16e\n", n, step_err[n]);
    fclose(f);
}

int main(int argc, char **argv)
{
    double overall_start = wtime();

    int N = 0;
    double Lx = 0, Ly = 0, Lz = 0;
    char L[16];
    double T = 0.01;

    if (argc == 4) {
        N = atoi(argv[1]);

        if (strcmp(argv[2], "pi") == 0) {
            Lx = PI; Ly = PI; Lz = PI;
        } else {
            Lx = atof(argv[2]); Ly = Lx; Lz = Lx;
        }

        snprintf(L, sizeof(L), "%s", argv[2]);
        T = atof(argv[3]);
    } else if (argc > 5) {
        N = atoi(argv[1]);

        if (strcmp(argv[2], "pi") == 0) Lx = PI;
        else Lx = atof(argv[2]);

        snprintf(L, sizeof(L), "%s", argv[2]);

        if (strcmp(argv[3], "pi") == 0) Ly = PI;
        else Ly = atof(argv[3]);

        if (strcmp(argv[4], "pi") == 0) Lz = PI;
        else Lz = atof(argv[4]);

        T = atof(argv[5]);
    } else {
        printf("Использование: %s N L T  или  %s N Lx Ly Lz T\n", argv[0], argv[0]);
        return -1;
    }

    int K = K_STEPS;
    double at = PI * sqrt(1.0 / (Lx * Lx) + 1.0 / (Ly * Ly) + 1.0 / (Lz * Lz));
    double hx = Lx / N, hy = Ly / N, hz = Lz / N;
    double kx = 1.0 / (hx * hx), ky = 1.0 / (hy * hy), kz = 1.0 / (hz * hz);
    double tau = T / K;

    long sj = N + 1;
    long si = sj * (N + 1);
    long size = si * (N + 1);

    double *u_prev = malloc(size * sizeof(double));
    double *u_n = malloc(size * sizeof(double));
    double *u_next = malloc(size * sizeof(double));
    double *e_arr = malloc(size * sizeof(double));
    double *step_err = calloc(K + 1, sizeof(double));
    mkdir("frames", 0777);

    double t_dump = 0.0, t;
    double init_start = wtime();

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i <= N; i++)
        for (int j = 0; j <= N; j++)
            for (int k = 0; k <= N; k++) {
                long ijk = i * si + j * sj + k;

                if (i == 0 || i == N || j == 0 || j == N || k == 0 || k == N)
                    u_prev[ijk] = 0.0;
                else
                    u_prev[ijk] = u_an(i * hx, j * hy, k * hz, 0.0);

                u_n[ijk] = 0.0;
                u_next[ijk] = 0.0;
            }

    double t_init = wtime() - init_start;

    if (DUMP_EVERY > 0) {
        t = wtime();
        dump_frame(u_prev, e_arr, 0, 0.0, N, L, Lx, Ly, Lz, at);
        t_dump += wtime() - t;
    }

    double err = 0.0;
    double loop_start = wtime();

    // первый шаг
    #pragma omp parallel for collapse(2) schedule(static) reduction(max:err)
    for (int i = 1; i < N; i++)
        for (int j = 1; j < N; j++)
            for (int k = 1; k < N; k++) {
                long ijk = i * si + j * sj + k;

                double lap = (u_prev[ijk - si] - 2 * u_prev[ijk] + u_prev[ijk + si]) * kx
                           + (u_prev[ijk - sj] - 2 * u_prev[ijk] + u_prev[ijk + sj]) * ky
                           + (u_prev[ijk - 1]  - 2 * u_prev[ijk] + u_prev[ijk + 1])  * kz;

                u_n[ijk] = u_prev[ijk] + tau * tau * lap / 2;

                double e = fabs(u_n[ijk] - u_an(i * hx, j * hy, k * hz, tau));
                if (e > err) err = e;
            }

    double max_err = err;
    step_err[1] = err;

    if (DUMP_EVERY > 0 && (1 % DUMP_EVERY == 0 || K == 1)) {
        t = wtime();
        dump_frame(u_n, e_arr, 1, tau, N, L, Lx, Ly, Lz, at);
        t_dump += wtime() - t;
    }

    for (int n = 1; n < K; n++) {
        double tt = (n + 1) * tau;
        err = 0.0;

        #pragma omp parallel for collapse(2) schedule(static) reduction(max:err)
        for (int i = 1; i < N; i++)
            for (int j = 1; j < N; j++)
                for (int k = 1; k < N; k++) {
                    long ijk = i * si + j * sj + k;

                    double lap = (u_n[ijk - si] - 2 * u_n[ijk] + u_n[ijk + si]) * kx
                               + (u_n[ijk - sj] - 2 * u_n[ijk] + u_n[ijk + sj]) * ky
                               + (u_n[ijk - 1]  - 2 * u_n[ijk] + u_n[ijk + 1])  * kz;

                    u_next[ijk] = 2 * u_n[ijk] - u_prev[ijk] + tau * tau * lap;

                    double e = fabs(u_next[ijk] - u_an(i * hx, j * hy, k * hz, tt));
                    if (e > err) err = e;
                }

        if (err > max_err) max_err = err;
        step_err[n + 1] = err;

        double *tmp = u_prev;
        u_prev = u_n;
        u_n = u_next;
        u_next = tmp;

        if (DUMP_EVERY > 0 && ((n + 1) % DUMP_EVERY == 0 || n + 1 == K)) {
            t = wtime();
            dump_frame(u_n, e_arr, n + 1, tt, N, L, Lx, Ly, Lz, at);
            t_dump += wtime() - t;
        }
    }

    double loop_end = wtime();

    if (DUMP_EVERY > 0)
        dump_step_err(step_err, K, N, L);
    free(e_arr);
    free(step_err);

    free(u_prev);
    free(u_n);
    free(u_next);

    double overall_end = wtime();
    int threads = omp_get_max_threads();

    if (VERBOSE)
        printf("threads^N^L^total^loop^init^dump^max_err\n");
    printf("%d^%d^%s^%.9f^%.9f^%.9f^%.9f^%.8e\n", threads, N, L,
           overall_end - overall_start, loop_end - loop_start - t_dump, t_init, t_dump, max_err);

    return 0;
}
