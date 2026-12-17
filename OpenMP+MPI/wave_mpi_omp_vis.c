/*
Двоеглазов Роман Александрович 620 группа
Курс "Суперкомпьютерное моделирование и Технологии"

Задание 2. Вариант 1 (граничные условия 1-го рода по всем осям)
at = pi * sqrt(1 / Lx ** 2 + 1 / Ly ** 2 + 1 / Lz ** 2)
u = sin(pi*x/Lx) * sin(pi*y/Ly) * sin(pi*z/Lz) * cos(at * t)

Реализация на MPI + OpenMP

Запуск:
    OMP_NUM_THREADS=4 mpirun -np 8 ./wave_mpi_omp N L T
    OMP_NUM_THREADS=4 mpirun -np 8 ./wave_mpi_omp N Lx Ly Lz T
    (L = "pi" или число)

Параметры K, DUMP_EVERY, VERBOSE задаются константами #define ниже
(переменные окружения не используются).

Вывод (разделитель ^):
    procs ^ threads ^ N ^ L ^ total ^ loop ^ calc ^ pack ^ mpi ^ init ^ dump ^ max_err
*/

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/stat.h>
#include <mpi.h>
#include <omp.h>

#define K_STEPS    400   // число шагов по времени
#define DUMP_EVERY 1     // сохранять каждые n шагов в frames/ (0 - не сохранять)

#define PI 3.1415926535
#define ID(i, j, k) (((i) * (ny + 2) + (j)) * (nz + 2) + (k))
#define u_an(x, y, z, t) (sin(PI * (x) / Lx) * sin(PI * (y) / Ly) * sin(PI * (z) / Lz) * cos(at * (t)))

double Lx, Ly, Lz, at;

int nx, ny, nz;
int ig, jg, kg;
int lo[3], hi[3];
int dims[3];
MPI_Comm cart_comm;
double *sbuf, *rbuf;

// накопленные времена, секунды
double t_pack = 0.0, t_mpi = 0.0;

static double wtime(void)
{
    struct timespec timey;
    clock_gettime(CLOCK_MONOTONIC_RAW, &timey);
    return (double)timey.tv_sec + timey.tv_nsec * 1e-9;
}

void split(int n, int p, int c, int *start, int *count)
{
    int base = n / p, rem = n % p;

    if (c < rem) {
        *count = base + 1;
        *start = c * base + c;
    } else {
        *count = base;
        *start = c * base + rem;
    }
}

// pack = 1: грань -> буфер, pack = 0: буфер -> грань
void face(double *u, int d, int plane, double *buf, int pack)
{
    int a[3] = {1, 1, 1};
    int b[3] = {nx, ny, nz};
    a[d] = plane;
    b[d] = plane;
    int nj = b[1] - a[1] + 1;
    int nk = b[2] - a[2] + 1;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = a[0]; i <= b[0]; i++)
        for (int j = a[1]; j <= b[1]; j++)
            for (int k = a[2]; k <= b[2]; k++) {
                int m = ((i - a[0]) * nj + (j - a[1])) * nk + (k - a[2]);
                if (pack)
                    buf[m] = u[ID(i, j, k)];
                else
                    u[ID(i, j, k)] = buf[m];
            }
}

void exchange(double *u)
{
    int n[3] = {nx, ny, nz};
    int d, cnt;
    double t;

    for (d = 0; d < 3; d++) {
        cnt = nx * ny * nz / n[d];

        t = wtime();
        face(u, d, n[d], sbuf, 1);
        t_pack += wtime() - t;

        t = wtime();
        MPI_Sendrecv(sbuf, cnt, MPI_DOUBLE, hi[d], d,
                     rbuf, cnt, MPI_DOUBLE, lo[d], d,
                     cart_comm, MPI_STATUS_IGNORE);
        t_mpi += wtime() - t;

        if (lo[d] != MPI_PROC_NULL) {
            t = wtime();
            face(u, d, 0, rbuf, 0);
            t_pack += wtime() - t;
        }

        t = wtime();
        face(u, d, 1, sbuf, 1);
        t_pack += wtime() - t;

        t = wtime();
        MPI_Sendrecv(sbuf, cnt, MPI_DOUBLE, lo[d], d + 10,
                     rbuf, cnt, MPI_DOUBLE, hi[d], d + 10,
                     cart_comm, MPI_STATUS_IGNORE);
        t_mpi += wtime() - t;

        if (hi[d] != MPI_PROC_NULL) {
            t = wtime();
            face(u, d, n[d] + 1, rbuf, 0);
            t_pack += wtime() - t;
        }
    }
}

void dump_frame(double *u, double *glob, int n, double t, int N, char *L, int rank, int size)
{
    int i, j, k, r, m;
    long si = (long)(N + 1) * (N + 1);
    long sj = N + 1;
    char name[128];
    FILE *f;

    m = 0;
    for (i = 1; i <= nx; i++)
        for (j = 1; j <= ny; j++)
            for (k = 1; k <= nz; k++)
                sbuf[m++] = u[ID(i, j, k)];

    if (rank != 0) {
        MPI_Send(sbuf, nx * ny * nz, MPI_DOUBLE, 0, 100, cart_comm);
        return;
    }

    m = 0;
    for (i = 0; i < nx; i++)
        for (j = 0; j < ny; j++)
            for (k = 0; k < nz; k++)
                glob[(ig + i) * si + (jg + j) * sj + (kg + k)] = sbuf[m++];

    for (r = 1; r < size; r++) {
        int cr[3], s[3], c[3];

        MPI_Cart_coords(cart_comm, r, 3, cr);
        for (i = 0; i < 3; i++)
            split(N + 1, dims[i], cr[i], &s[i], &c[i]);

        MPI_Recv(rbuf, c[0] * c[1] * c[2], MPI_DOUBLE, r, 100, cart_comm, MPI_STATUS_IGNORE);

        m = 0;
        for (i = 0; i < c[0]; i++)
            for (j = 0; j < c[1]; j++)
                for (k = 0; k < c[2]; k++)
                    glob[(s[0] + i) * si + (s[1] + j) * sj + (s[2] + k)] = rbuf[m++];
    }

    sprintf(name, "frames/sol_%03d_%03d_%s.bin", n, N, L);
    f = fopen(name, "wb");
    if (f == NULL) {
        printf("Не удалось открыть %s\n", name);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    fwrite(glob, sizeof(double), si * (N + 1), f);
    fclose(f);

    // теперь в этом же массиве считаем ошибку; на границе она 0
    double hx = Lx / N, hy = Ly / N, hz = Lz / N;
    for (i = 0; i <= N; i++)
        for (j = 0; j <= N; j++)
            for (k = 0; k <= N; k++) {
                long ijk = i * si + j * sj + k;
                if (i == 0 || i == N || j == 0 || j == N || k == 0 || k == N)
                    glob[ijk] = 0.0;
                else
                    glob[ijk] -= u_an(i * hx, j * hy, k * hz, t);
            }

    sprintf(name, "frames/err_%03d_%03d_%s.bin", n, N, L);
    f = fopen(name, "wb");
    if (f == NULL) {
        printf("Не удалось открыть %s\n", name);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    fwrite(glob, sizeof(double), si * (N + 1), f);
    fclose(f);
}

void dump_step_err(double *step_err, int K, int N, char *L)
{
    char name[128];
    sprintf(name, "frames/step_err_%03d_%s.txt", N, L);

    FILE *f = fopen(name, "w");
    if (f == NULL) {
        printf("Не удалось открыть %s\n", name);
        return;
    }
    for (int n = 0; n <= K; n++)
        fprintf(f, "%d ^ %.16e\n", n, step_err[n]);
    fclose(f);
}

int main(int argc, char **argv)
{
    int rank, size, d, n;
    int provided;

    int N = 0;
    char L[16];

    double T = 0.01;

    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    double overall_start = wtime();

    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (argc == 4) {
        N = strtol(argv[1], NULL, 10);

        if (strcmp(argv[2], "pi") == 0) {
            Lx = PI; Ly = PI; Lz = PI;
        } else {
            Lx = strtod(argv[2], NULL); Ly = Lx; Lz = Lx;
        }

        strcpy(L, argv[2]);

        T = strtod(argv[3], NULL);
    } else if (argc > 5) {
        N = strtol(argv[1], NULL, 10);

        if (strcmp(argv[2], "pi") == 0) Lx = PI;
        else Lx = strtod(argv[2], NULL);

        strcpy(L, argv[2]);

        if (strcmp(argv[3], "pi") == 0) Ly = PI;
        else Ly = strtod(argv[3], NULL);

        if (strcmp(argv[4], "pi") == 0) Lz = PI;
        else Lz = strtod(argv[4], NULL);

        T = strtod(argv[5], NULL);
    } else {
        if (rank == 0)
            printf("Использование: %s N L T  или  %s N Lx Ly Lz T\n", argv[0], argv[0]);
        MPI_Finalize();
        return -1;
    }

    int K = K_STEPS;

    int dump_every = DUMP_EVERY;

    at = PI * sqrt(1.0 / (Lx * Lx) + 1.0 / (Ly * Ly) + 1.0 / (Lz * Lz));
    double hx = Lx / N, hy = Ly / N, hz = Lz / N;
    double kx = 1.0 / (hx * hx), ky = 1.0 / (hy * hy), kz = 1.0 / (hz * hz);

    double tau = T / K;

    int periods[3] = {0, 0, 0};
    int coords[3];

    dims[0] = 0; dims[1] = 0; dims[2] = 0;
    MPI_Dims_create(size, 3, dims);
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart_comm);
    MPI_Comm_rank(cart_comm, &rank);
    MPI_Cart_coords(cart_comm, rank, 3, coords);
    for (d = 0; d < 3; d++)
        MPI_Cart_shift(cart_comm, d, 1, &lo[d], &hi[d]);

    split(N + 1, dims[0], coords[0], &ig, &nx);
    split(N + 1, dims[1], coords[1], &jg, &ny);
    split(N + 1, dims[2], coords[2], &kg, &nz);

    if (dump_every > 0 && rank == 0)
        mkdir("frames", 0777);

    int total = (nx + 2) * (ny + 2) * (nz + 2);
    double *u_prev = calloc(total, sizeof(double));
    double *u_n = calloc(total, sizeof(double));
    double *u_next = calloc(total, sizeof(double));
    double *step_err = calloc(K + 1, sizeof(double));
    double *glob = NULL;
    sbuf = malloc(total * sizeof(double));
    rbuf = malloc(total * sizeof(double));

    if (dump_every > 0 && rank == 0)
        glob = malloc((long)(N + 1) * (N + 1) * (N + 1) * sizeof(double));

    // границы области (глобальные узлы 0 и N не считаем - там нули)
    int ilo, ihi, jlo, jhi, klo, khi;

    if (ig == 0) ilo = 2;
    else ilo = 1;
    if (ig + nx == N + 1) ihi = nx - 1;
    else ihi = nx;

    if (jg == 0) jlo = 2;
    else jlo = 1;
    if (jg + ny == N + 1) jhi = ny - 1;
    else jhi = ny;

    if (kg == 0) klo = 2;
    else klo = 1;
    if (kg + nz == N + 1) khi = nz - 1;
    else khi = nz;

    MPI_Barrier(cart_comm);
    double init_start = wtime();
    double loop_start;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = ilo; i <= ihi; i++)
        for (int j = jlo; j <= jhi; j++)
            for (int k = klo; k <= khi; k++)
                u_prev[ID(i, j, k)] = u_an((ig + i - 1) * hx, (jg + j - 1) * hy, (kg + k - 1) * hz, 0.0);

    double t_init = wtime() - init_start;
    double t_calc = 0.0, t_dump = 0.0, t;

    double err, max_err = 0.0;

    if (dump_every > 0) {
        t = wtime();
        dump_frame(u_prev, glob, 0, 0.0, N, L, rank, size);
        t_dump += wtime() - t;
    }

    loop_start = wtime();

    // первый шаг
    exchange(u_prev);
    err = 0.0;

    t = wtime();
    #pragma omp parallel for collapse(2) schedule(static) reduction(max:err)
    for (int i = ilo; i <= ihi; i++)
        for (int j = jlo; j <= jhi; j++)
            for (int k = klo; k <= khi; k++) {
                int c = ID(i, j, k);
                double lap = (u_prev[ID(i - 1, j, k)] - 2 * u_prev[c] + u_prev[ID(i + 1, j, k)]) * kx
                           + (u_prev[ID(i, j - 1, k)] - 2 * u_prev[c] + u_prev[ID(i, j + 1, k)]) * ky
                           + (u_prev[ID(i, j, k - 1)] - 2 * u_prev[c] + u_prev[ID(i, j, k + 1)]) * kz;
                u_n[c] = u_prev[c] + tau * tau * lap / 2;

                double e = fabs(u_n[c] - u_an((ig + i - 1) * hx, (jg + j - 1) * hy, (kg + k - 1) * hz, tau));
                if (e > err) err = e;
            }
    t_calc += wtime() - t;

    step_err[1] = err;
    if (err > max_err) max_err = err;

    if (dump_every > 0 && (1 % dump_every == 0 || K == 1)) {
        t = wtime();
        dump_frame(u_n, glob, 1, tau, N, L, rank, size);
        t_dump += wtime() - t;
    }

    for (n = 1; n < K; n++) {
        double tt = (n + 1) * tau;
        err = 0.0;

        exchange(u_n);

        t = wtime();
        #pragma omp parallel for collapse(2) schedule(static) reduction(max:err)
        for (int i = ilo; i <= ihi; i++)
            for (int j = jlo; j <= jhi; j++)
                for (int k = klo; k <= khi; k++) {
                    int c = ID(i, j, k);
                    double lap = (u_n[ID(i - 1, j, k)] - 2 * u_n[c] + u_n[ID(i + 1, j, k)]) * kx
                               + (u_n[ID(i, j - 1, k)] - 2 * u_n[c] + u_n[ID(i, j + 1, k)]) * ky
                               + (u_n[ID(i, j, k - 1)] - 2 * u_n[c] + u_n[ID(i, j, k + 1)]) * kz;
                    u_next[c] = 2 * u_n[c] - u_prev[c] + tau * tau * lap;

                    double e = fabs(u_next[c] - u_an((ig + i - 1) * hx, (jg + j - 1) * hy, (kg + k - 1) * hz, tt));
                    if (e > err) err = e;
                }
        t_calc += wtime() - t;

        step_err[n + 1] = err;
        if (err > max_err) max_err = err;

        double *tmp = u_prev;
        u_prev = u_n;
        u_n = u_next;
        u_next = tmp;

        if (dump_every > 0 && ((n + 1) % dump_every == 0 || n + 1 == K)) {
            t = wtime();
            dump_frame(u_n, glob, n + 1, tt, N, L, rank, size);
            t_dump += wtime() - t;
        }
    }

    double loop_end = wtime();

    // собираем максимум ошибки по шагам со всех процессов
    double *glob_step_err = calloc(K + 1, sizeof(double));
    MPI_Reduce(step_err, glob_step_err, K + 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
    if (dump_every > 0 && rank == 0)
        dump_step_err(glob_step_err, K, N, L);

    free(u_prev);
    free(u_n);
    free(u_next);
    free(step_err);
    free(glob_step_err);
    free(sbuf);
    free(rbuf);
    if (glob != NULL) free(glob);

    double overall_end = wtime();

    // времена: максимум по процессам
    double my[7] = {overall_end - overall_start, loop_end - loop_start - t_dump, t_calc,
                    t_pack, t_mpi, t_init, t_dump};
    double mx[7], global_err;
    MPI_Reduce(my, mx, 7, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
    MPI_Reduce(&max_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);

    if (rank == 0) {
        printf("%d^%d^%d^%s^%.8e\n", size, omp_get_max_threads(), N, L, global_err);
    }

    MPI_Finalize();
    return 0;
}

