/*
Двоеглазов Роман Александрович 620 группа
Курс "Суперкомпьютерное моделирование и Технологии"

Задание 2. Вариант 1
at = pi * sqrt(1 / Lx ** 2 + 1 / Ly ** 2 + 1 / Lz ** 2)
u = sin(pi*x/Lx) * sin(pi*y/Ly) * sin(pi*z/Lz) * cos(at * t)

Реализация на OpenMP
*/

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

// Вариант 1.
// at = pi * sqrt(1 / Lx ** 2 + 1 / Ly ** 2 + 1 / Lz ** 2)
// u = sin(pi*x/Lx) * sin(pi*y/Ly) * sin(pi*z/Lz) * cos(at * t)

// argv:
// 1: N
// 2: Lx0
// 3: Ly0 (если введено пять и более параметра)
// 4: Lz0
// 5 (или 3): T0

#define PI 3.1415926535

#define u_an(x, y, z, t) (sin(PI * (x) / Lx) * sin(PI * (y) / Ly) * sin(PI * (z) / Lz) * cos(at * (t)))

// void save_frame(double *u, long size, int n, int N, char* L)
// {
//     char name[128];
//     sprintf(name, "frames/err_%03d_%03d_%s.bin", n, N, L);

//     FILE *f = fopen(name, "wb");

//     fwrite(u, sizeof(double), size, f);
//     fclose(f);
// }

// void save_step_err(double *step_err, int K, int N, char* L)
// {
//     char name[128];
//     sprintf(name, "frames/step_err_%03d_%s.txt", N, L);

//     FILE *f = fopen(name, "w");

//     for (int n = 0; n <= K; n++)
//         fprintf(f, "%d ^ %.16e\n", n, step_err[n]);
//     fclose(f);
// }

static double wtime(void) {
    struct timespec timey;
    clock_gettime(CLOCK_MONOTONIC_RAW, &timey);
    return (long long)timey.tv_sec * 1e+9 + timey.tv_nsec;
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

        strcpy(L, argv[2]);

        T = atof(argv[3]);
    } else if (argc > 5) {
        N = atoi(argv[1]);

        if (strcmp(argv[2], "pi") == 0) {
            Lx = PI;
        } else {
            Lx = atof(argv[2]);
        }

        strcpy(L, argv[2]);

        if (strcmp(argv[3], "pi") == 0) {
            Ly = PI;
        } else {
            Ly = atof(argv[3]);
        }

        if (strcmp(argv[4], "pi") == 0) {
            Lz = PI;
        } else {
            Lz = atof(argv[4]);
        }

        T = atof(argv[5]);
    } else {
        return -1;
    }

    double at = PI * sqrt(1.0 / (Lx * Lx) + 1.0 / (Ly * Ly) + 1.0 / (Lz * Lz));

    int K = 20;

    double hx = Lx / N, hy = Ly / N, hz = Lz / N;
    double kx = 1.0 / (hx * hx), ky = 1.0 / (hy * hy), kz = 1.0 / (hz * hz);

    double tau = T / K;

    long sj = N + 1;
    long si = sj * (N + 1);
    long size = si * (N + 1);

    double *u_prev = malloc(size * sizeof(double));
    double *u_n = malloc(size * sizeof(double));
    double *u_next = malloc(size * sizeof(double));
    double *e_arr = calloc(size, sizeof(double));
    double *step_err = calloc(K + 1, sizeof(double));
    
    double parallel_start = wtime();

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i <= N; i++)
        for (int j = 0; j <= N; j++)
            for (int k = 0; k <= N; k++) {
                long ijk = i * si + j * sj + k;

                if (i == 0 || i == N || j == 0 || j == N || k == 0 || k == N) {
                    u_prev[ijk] = 0.0;
                } else {
                    u_prev[ijk] = u_an(i * hx, j * hy, k * hz, 0.0);
                }
                
                u_n[ijk] = 0.0;
                u_next[ijk] = 0.0;
            }

    // save_frame(e_arr, size, 0, N, L);

    double err = 0.0;

    #pragma omp parallel for collapse(2) schedule(static) reduction(max:err)
    for (int i = 1; i < N; i++)
        for (int j = 1; j < N; j++)
            for (int k = 1; k < N; k++) {
                long ijk = i * si + j * sj + k;

                double lap = (u_prev[ijk - si] - 2 * u_prev[ijk] + u_prev[ijk + si]) * kx  //
                           + (u_prev[ijk - sj] - 2 * u_prev[ijk] + u_prev[ijk + sj]) * ky  //
                           + (u_prev[ijk - 1]  - 2 * u_prev[ijk] + u_prev[ijk + 1])  * kz; //

                u_n[ijk] = u_prev[ijk] + tau * tau * lap / 2;

                double e = u_n[ijk] - u_an(i * hx, j * hy, k * hz, tau);
                e_arr[ijk] = e;

                if (fabs(e) > err) {
                    err = fabs(e);
                }
            }
    
    // save_frame(e_arr, size, 1, N, L);

    step_err[1] = err;

    double max_err = err;

    for (int n = 1; n < K; n++) {
        double t = (n + 1) * tau;
        err = 0.0;

        #pragma omp parallel for collapse(2) schedule(static) reduction(max:err)
        for (int i = 1; i < N; i++)
            for (int j = 1; j < N; j++)
                for (int k = 1; k < N; k++) {
                    long ijk = i * si + j * sj + k;

                    double lap = (u_n[ijk - si] - 2 * u_n[ijk] + u_n[ijk + si]) * kx  //
                               + (u_n[ijk - sj] - 2 * u_n[ijk] + u_n[ijk + sj]) * ky  //
                               + (u_n[ijk - 1]  - 2 * u_n[ijk] + u_n[ijk + 1])  * kz; //

                    u_next[ijk] = 2 * u_n[ijk] - u_prev[ijk] + tau * tau * lap;
                    // double e = fabs(u_next[ijk] - u_an(i * hx, j * hy, k * hz, t));
                    double e = u_next[ijk] - u_an(i * hx, j * hy, k * hz, t);
                    e_arr[ijk] = e;

                    if (fabs(e) > err) {
                        err = fabs(e);
                    }
                }

        step_err[n + 1] = err;

        if (err > max_err) {
            max_err = err;
        }

        double *tmp = u_prev;
        u_prev = u_n;
        u_n = u_next;
        u_next = tmp;

        // save_frame(e_arr, size, n + 1, N, L);
    }

    double parallel_end = wtime();

    // save_step_err(step_err, K, N, L);

    free(u_prev);
    free(u_n);
    free(u_next);
    free(e_arr);
    free(step_err);

    double overall_end = wtime();

    double parallel_time = parallel_end - parallel_start;
    double t_total = overall_end - overall_start;

    printf("%d^%d^%s^%.9f^%.9f\n", omp_get_max_threads(), N, L, t_total / 1e+9, parallel_time / 1e+9);

    // printf("Общее время работы программы: %.6f c @%.6f@\n", t_total / 1e+9, t_total / 1e+9);
    // printf("Время расчёта: %.6f c / $%.6f$\n", parallel_time / 1e+9, parallel_time / 1e+9);
    // printf("Максимальная ошибка: %.8e ^%.8e^\n", max_err, max_err);

    return 0;
}
