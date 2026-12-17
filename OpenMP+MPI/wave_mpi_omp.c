/*
Двоеглазов Роман Александрович 620 группа
Курс "Суперкомпьютерное моделирование и Технологии"

Задание 2. Вариант 1 (граничные условия 1-го рода по всем осям)
u = sin(pi*x/Lx) * sin(pi*y/Ly) * sin(pi*z/Lz) * cos(at * t)
at = pi * sqrt(1 / Lx^2 + 1 / Ly^2 + 1 / Lz^2)

MPI + OpenMP. Версия только для расчёта и замера времени.

Запуск:
    OMP_NUM_THREADS=4 mpirun -np 8 ./wave_mpi_omp N L T
    OMP_NUM_THREADS=4 mpirun -np 8 ./wave_mpi_omp N Lx Ly Lz T
    (L = "pi" или число)

Вывод (разделитель ^), секунды:
    procs ^ threads ^ N ^ L ^ total ^ loop ^ calc ^ pack ^ mpi ^ init ^ max_err
*/

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpi.h>
#include <unistd.h>
#include <omp.h>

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
    int ni = b[0] - a[0] + 1;
    int nj = b[1] - a[1] + 1;
    int nk = b[2] - a[2] + 1;
    long cnt = (long)ni * nj * nk;

    // плоский цикл по всем точкам грани (раньше collapse(2) давал мало итераций
    // для граней по оси i); на маленьких гранях потоки не запускаем вообще
    #pragma omp parallel for schedule(static) if (cnt > 32768)
    for (long m = 0; m < cnt; m++) {
        int k = a[2] + (int)(m % nk);
        int j = a[1] + (int)((m / nk) % nj);
        int i = a[0] + (int)(m / ((long)nk * nj));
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

        snprintf(L, sizeof(L), "%s", argv[2]);
        T = strtod(argv[3], NULL);
    } else if (argc > 5) {
        N = strtol(argv[1], NULL, 10);

        if (strcmp(argv[2], "pi") == 0) Lx = PI;
        else Lx = strtod(argv[2], NULL);

        snprintf(L, sizeof(L), "%s", argv[2]);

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

    int K = 20;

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

    // Число потоков на процесс не должно превышать (ядра узла) / (процессов на узле),
    // иначе потоки разных процессов делят одни и те же ядра (oversubscription).
    {
        MPI_Comm node_comm;
        int node_size, hw = (int)sysconf(_SC_NPROCESSORS_ONLN);
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
        MPI_Comm_size(node_comm, &node_size);
        MPI_Comm_free(&node_comm);

        int per_proc = hw / node_size;
        if (per_proc < 1) per_proc = 1;
        if (omp_get_max_threads() > per_proc)
            omp_set_num_threads(per_proc);
    }

    int total = (nx + 2) * (ny + 2) * (nz + 2);
    double *u_prev = calloc(total, sizeof(double));
    double *u_n = calloc(total, sizeof(double));
    double *u_next = calloc(total, sizeof(double));
    sbuf = malloc(total * sizeof(double));
    rbuf = malloc(total * sizeof(double));

    // границы области (глобальные узлы 0 и N не считаем - там нули)
    int ilo, ihi, jlo, jhi, klo, khi;

    ilo = (ig == 0) ? 2 : 1;
    ihi = (ig + nx == N + 1) ? nx - 1 : nx;
    jlo = (jg == 0) ? 2 : 1;
    jhi = (jg + ny == N + 1) ? ny - 1 : ny;
    klo = (kg == 0) ? 2 : 1;
    khi = (kg + nz == N + 1) ? nz - 1 : nz;

    MPI_Barrier(cart_comm);
    double init_start = wtime();

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = ilo; i <= ihi; i++)
        for (int j = jlo; j <= jhi; j++)
            for (int k = klo; k <= khi; k++) {
                u_prev[ID(i, j, k)] = u_an((ig + i - 1) * hx, (jg + j - 1) * hy, (kg + k - 1) * hz, 0.0);
                u_n[ID(i, j, k)] = 0.0;      // first-touch: страницы массивов
                u_next[ID(i, j, k)] = 0.0;   // достаются тем же потокам, что их считают
            }

    double t_init = wtime() - init_start;
    double t_calc = 0.0, t;
    double err, max_err = 0.0;

    MPI_Barrier(cart_comm);
    double loop_start = wtime();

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
    if (err > max_err) max_err = err;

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
        if (err > max_err) max_err = err;

        double *tmp = u_prev;
        u_prev = u_n;
        u_n = u_next;
        u_next = tmp;
    }

    double loop_end = wtime();

    free(u_prev);
    free(u_n);
    free(u_next);
    free(sbuf);
    free(rbuf);

    double overall_end = wtime();

    double my[6] = {overall_end - overall_start, loop_end - loop_start, t_calc,
                    t_pack, t_mpi, t_init};
    double mx[6], global_err;
    MPI_Reduce(my, mx, 6, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
    MPI_Reduce(&max_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);

    if (rank == 0) {
        printf("procs^threads^N^L^total^loop^calc^pack^mpi^init^max_err\n");
        printf("%d^%d^%d^%s^%.9f^%.9f^%.9f^%.9f^%.9f^%.9f^%.8e\n", size, omp_get_max_threads(), N, L,
               mx[0], mx[1], mx[2], mx[3], mx[4], mx[5], global_err);
    }

    MPI_Finalize();
    return 0;
}


