/*
Двоеглазов Роман Александрович 620 группа
Курс "Суперкомпьютерное моделирование и Технологии"

Задание 2. Вариант 1 (граничные условия 1-го рода по всем осям)
u = sin(pi*x/Lx) * sin(pi*y/Ly) * sin(pi*z/Lz) * cos(at * t)

MPI + CUDA (1 процесс = 1 GPU, обмен границами через хост).
Версия только для расчёта и замера времени (без дампов/визуализации).

Запуск:
    mpirun -np 2 ./wave_mpi_cuda N L T
    mpirun -np 2 ./wave_mpi_cuda N Lx Ly Lz T
    (L = "pi" или число)

Вывод (разделитель ^), секунды:
    procs ^ N ^ L ^ total ^ loop ^ kernel ^ err ^ pack ^ d2h ^ mpi ^ h2d ^ unpack ^
    full_d2h ^ full_h2d ^ init ^ finalize ^ max_err

    d2h/h2d       - копирование граней в обмене с соседями
    full_d2h/h2d  - копирование всего массива решения GPU -> хост -> GPU
                    на каждом шаге (входит в loop)
*/

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpi.h>
#include <cuda_runtime.h>

#define VERBOSE 1   // 1 - печатать подписи к строке с временами

#define PI 3.1415926535
#define ID(i, j, k) (((i) * (ny + 2) + (j)) * (nz + 2) + (k))

#define CUDA(call) do {                                                  \
    cudaError_t e__ = (call);                                            \
    if (e__ != cudaSuccess) {                                            \
        printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__,             \
               cudaGetErrorString(e__));                                 \
        MPI_Abort(MPI_COMM_WORLD, 1);                                    \
    }                                                                    \
} while (0)

#define CALC_ERR(d_u, tt, result) do {                                              \
    double t1__ = wtime();                                                          \
    double ct__ = cos(at * (tt));                                                   \
    err_kernel<<<ERR_BLOCKS, ERR_THREADS>>>(d_u, d_phi, ct__, d_part, ny, nz,       \
                                            ilo, ihi, jlo, jhi, klo, khi);          \
    err_final_kernel<<<1, ERR_THREADS>>>(d_part, d_res, ERR_BLOCKS * ERR_THREADS);  \
    CUDA(cudaGetLastError());                                                       \
    CUDA(cudaMemcpy(h_res, d_res, sizeof(h_res), cudaMemcpyDeviceToHost));          \
    double m__ = 0.0;                                                               \
    for (int q__ = 0; q__ < ERR_THREADS; q__++)                                     \
        if (h_res[q__] > m__) m__ = h_res[q__];                                     \
    result = m__;                                                                   \
    t_err += wtime() - t1__;                                                        \
} while (0)

#define ERR_BLOCKS 256
#define ERR_THREADS 256

double Lx, Ly, Lz, at;

int nx, ny, nz;
int ig, jg, kg;
int lo[3], hi[3];
int dims[3];
MPI_Comm cart_comm;

double *h_sbuf, *h_rbuf;
double *d_sbuf, *d_rbuf;

double t_pack = 0.0, t_d2h = 0.0, t_mpi = 0.0, t_h2d = 0.0, t_unpack = 0.0;
double t_full_d2h = 0.0, t_full_h2d = 0.0;
double *h_full;   // pinned-буфер под весь массив решения


static double wtime(void)
{
    struct timespec timey;
    clock_gettime(CLOCK_MONOTONIC_RAW, &timey);
    return (double)timey.tv_sec + timey.tv_nsec * 1e-9;
}

// выгрузка всего массива с GPU на хост и загрузка обратно (с замером)
void roundtrip(double *d_u, size_t bytes)
{
    double t = wtime();
    CUDA(cudaMemcpy(h_full, d_u, bytes, cudaMemcpyDeviceToHost));
    t_full_d2h += wtime() - t;

    t = wtime();
    CUDA(cudaMemcpy(d_u, h_full, bytes, cudaMemcpyHostToDevice));
    t_full_h2d += wtime() - t;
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

__global__ void init_kernel(double *u, double *phi, int nx, int ny, int nz,
                            int ig, int jg, int kg,
                            int ilo, int ihi, int jlo, int jhi, int klo, int khi,
                            double hx, double hy, double hz,
                            double Lx, double Ly, double Lz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + klo;
    int j = blockIdx.y * blockDim.y + threadIdx.y + jlo;
    int i = blockIdx.z * blockDim.z + threadIdx.z + ilo;

    if (i > ihi || j > jhi || k > khi)
        return;

    double v = sin(PI * (ig + i - 1) * hx / Lx)
             * sin(PI * (jg + j - 1) * hy / Ly)
             * sin(PI * (kg + k - 1) * hz / Lz);
    phi[ID(i, j, k)] = v;
    u[ID(i, j, k)] = v;
}

__global__ void first_step_kernel(const double *u_prev, double *u_n, int nx, int ny, int nz,
                                  int ilo, int ihi, int jlo, int jhi, int klo, int khi,
                                  double kx, double ky, double kz, double tau)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + klo;
    int j = blockIdx.y * blockDim.y + threadIdx.y + jlo;
    int i = blockIdx.z * blockDim.z + threadIdx.z + ilo;

    if (i > ihi || j > jhi || k > khi)
        return;

    int c = ID(i, j, k);
    double lap = (u_prev[ID(i - 1, j, k)] - 2 * u_prev[c] + u_prev[ID(i + 1, j, k)]) * kx
               + (u_prev[ID(i, j - 1, k)] - 2 * u_prev[c] + u_prev[ID(i, j + 1, k)]) * ky
               + (u_prev[ID(i, j, k - 1)] - 2 * u_prev[c] + u_prev[ID(i, j, k + 1)]) * kz;
    u_n[c] = u_prev[c] + tau * tau * lap / 2;
}

__global__ void step_kernel(const double *u_prev, const double *u_n, double *u_next,
                            int nx, int ny, int nz,
                            int ilo, int ihi, int jlo, int jhi, int klo, int khi,
                            double kx, double ky, double kz, double tau)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + klo;
    int j = blockIdx.y * blockDim.y + threadIdx.y + jlo;
    int i = blockIdx.z * blockDim.z + threadIdx.z + ilo;

    if (i > ihi || j > jhi || k > khi)
        return;

    int c = ID(i, j, k);
    double lap = (u_n[ID(i - 1, j, k)] - 2 * u_n[c] + u_n[ID(i + 1, j, k)]) * kx
               + (u_n[ID(i, j - 1, k)] - 2 * u_n[c] + u_n[ID(i, j + 1, k)]) * ky
               + (u_n[ID(i, j, k - 1)] - 2 * u_n[c] + u_n[ID(i, j, k + 1)]) * kz;
    u_next[c] = 2 * u_n[c] - u_prev[c] + tau * tau * lap;
}

__global__ void face_kernel(double *u, double *buf, int d, int plane, int pack,
                            int nx, int ny, int nz)
{
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n[3] = {nx, ny, nz};
    int cnt = nx * ny * nz / n[d];
    int i, j, k;

    if (m >= cnt)
        return;

    if (d == 0) {
        i = plane; j = m / nz + 1; k = m % nz + 1;
    } else if (d == 1) {
        i = m / nz + 1; j = plane; k = m % nz + 1;
    } else {
        i = m / ny + 1; j = m % ny + 1; k = plane;
    }

    if (pack)
        buf[m] = u[ID(i, j, k)];
    else
        u[ID(i, j, k)] = buf[m];
}

__global__ void err_kernel(const double *u, const double *phi, double ct, double *part,
                           int ny, int nz,
                           int ilo, int ihi, int jlo, int jhi, int klo, int khi)
{
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    int ni = ihi - ilo + 1, nj = jhi - jlo + 1, nk = khi - klo + 1;
    long cnt = (long)ni * nj * nk;
    double m = 0.0;

    for (long p = tid; p < cnt; p += stride) {
        int k = p % nk + klo;
        int j = (p / nk) % nj + jlo;
        int i = p / ((long)nk * nj) + ilo;
        int c = ID(i, j, k);
        double e = fabs(u[c] - phi[c] * ct);
        if (e > m) m = e;
    }
    part[tid] = m;
}

__global__ void err_final_kernel(const double *part, double *res, int n)
{
    int tid = threadIdx.x;
    double m = 0.0;

    for (int p = tid; p < n; p += blockDim.x)
        if (part[p] > m) m = part[p];
    res[tid] = m;
}

void exchange(double *d_u)
{
    int n[3] = {nx, ny, nz};
    int d, cnt, side;
    double t;

    for (d = 0; d < 3; d++) {
        cnt = nx * ny * nz / n[d];
        int blocks = (cnt + 255) / 256;

        for (side = 0; side < 2; side++) {
            int send_plane = side == 0 ? n[d] : 1;
            int recv_plane = side == 0 ? 0 : n[d] + 1;
            int to   = side == 0 ? hi[d] : lo[d];
            int from = side == 0 ? lo[d] : hi[d];
            int tag  = side == 0 ? d : d + 10;

            t = wtime();
            face_kernel<<<blocks, 256>>>(d_u, d_sbuf, d, send_plane, 1, nx, ny, nz);
            CUDA(cudaGetLastError());
            CUDA(cudaDeviceSynchronize());
            t_pack += wtime() - t;

            t = wtime();
            CUDA(cudaMemcpy(h_sbuf, d_sbuf, cnt * sizeof(double), cudaMemcpyDeviceToHost));
            t_d2h += wtime() - t;

            t = wtime();
            MPI_Sendrecv(h_sbuf, cnt, MPI_DOUBLE, to, tag,
                         h_rbuf, cnt, MPI_DOUBLE, from, tag,
                         cart_comm, MPI_STATUS_IGNORE);
            t_mpi += wtime() - t;

            if (from != MPI_PROC_NULL) {
                t = wtime();
                CUDA(cudaMemcpy(d_rbuf, h_rbuf, cnt * sizeof(double), cudaMemcpyHostToDevice));
                t_h2d += wtime() - t;

                t = wtime();
                face_kernel<<<blocks, 256>>>(d_u, d_rbuf, d, recv_plane, 0, nx, ny, nz);
                CUDA(cudaGetLastError());
                CUDA(cudaDeviceSynchronize());
                t_unpack += wtime() - t;
            }
        }
    }
}

int main(int argc, char **argv)
{
    int rank, size, d, n;
    int N = 0;
    char L[16];
    double T = 0.01;

    MPI_Init(&argc, &argv);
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

    MPI_Comm node_comm;
    int node_rank, ngpu;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &node_rank);
    CUDA(cudaGetDeviceCount(&ngpu));
    CUDA(cudaSetDevice(node_rank % ngpu));

    MPI_Barrier(cart_comm);
    double init_start = wtime();

    CUDA(cudaFree(0));

    int total = (nx + 2) * (ny + 2) * (nz + 2);
    size_t bytes = (size_t)total * sizeof(double);

    double *d_prev, *d_n, *d_next, *d_phi;
    CUDA(cudaMalloc(&d_prev, bytes));
    CUDA(cudaMalloc(&d_n, bytes));
    CUDA(cudaMalloc(&d_next, bytes));
    CUDA(cudaMalloc(&d_phi, bytes));
    CUDA(cudaMemset(d_prev, 0, bytes));
    CUDA(cudaMemset(d_n, 0, bytes));
    CUDA(cudaMemset(d_next, 0, bytes));
    CUDA(cudaMemset(d_phi, 0, bytes));

    CUDA(cudaMalloc(&d_sbuf, bytes));
    CUDA(cudaMalloc(&d_rbuf, bytes));
    CUDA(cudaMallocHost(&h_sbuf, bytes));
    CUDA(cudaMallocHost(&h_rbuf, bytes));
    CUDA(cudaMallocHost(&h_full, bytes));

    double *d_part, *d_res;
    CUDA(cudaMalloc(&d_part, ERR_BLOCKS * ERR_THREADS * sizeof(double)));
    CUDA(cudaMalloc(&d_res, ERR_THREADS * sizeof(double)));
    double h_res[ERR_THREADS];

    int ilo, ihi, jlo, jhi, klo, khi;

    ilo = (ig == 0) ? 2 : 1;
    ihi = (ig + nx == N + 1) ? nx - 1 : nx;
    jlo = (jg == 0) ? 2 : 1;
    jhi = (jg + ny == N + 1) ? ny - 1 : ny;
    klo = (kg == 0) ? 2 : 1;
    khi = (kg + nz == N + 1) ? nz - 1 : nz;

    dim3 block(32, 4, 2);
    dim3 grid((khi - klo + 1 + block.x - 1) / block.x,
              (jhi - jlo + 1 + block.y - 1) / block.y,
              (ihi - ilo + 1 + block.z - 1) / block.z);

    double t, t_kernel = 0.0, t_err = 0.0;

    init_kernel<<<grid, block>>>(d_prev, d_phi, nx, ny, nz, ig, jg, kg,
                                 ilo, ihi, jlo, jhi, klo, khi, hx, hy, hz, Lx, Ly, Lz);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());

    double t_init = wtime() - init_start;

    MPI_Barrier(cart_comm);
    double loop_start = wtime();

    exchange(d_prev);

    t = wtime();
    first_step_kernel<<<grid, block>>>(d_prev, d_n, nx, ny, nz, ilo, ihi, jlo, jhi, klo, khi,
                                       kx, ky, kz, tau);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    t_kernel += wtime() - t;

    roundtrip(d_n, bytes);

    double err, max_err = 0.0;
    CALC_ERR(d_n, tau, err);
    if (err > max_err) max_err = err;

    for (n = 1; n < K; n++) {
        double tt = (n + 1) * tau;

        exchange(d_n);

        t = wtime();
        step_kernel<<<grid, block>>>(d_prev, d_n, d_next, nx, ny, nz, ilo, ihi, jlo, jhi, klo, khi,
                                     kx, ky, kz, tau);
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
        t_kernel += wtime() - t;

        roundtrip(d_next, bytes);

        CALC_ERR(d_next, tt, err);
        if (err > max_err) max_err = err;

        double *tmp = d_prev;
        d_prev = d_n;
        d_n = d_next;
        d_next = tmp;
    }

    double loop_end = wtime();
    double fin_start = wtime();

    CUDA(cudaFree(d_prev));
    CUDA(cudaFree(d_n));
    CUDA(cudaFree(d_next));
    CUDA(cudaFree(d_phi));
    CUDA(cudaFree(d_sbuf));
    CUDA(cudaFree(d_rbuf));
    CUDA(cudaFree(d_part));
    CUDA(cudaFree(d_res));
    CUDA(cudaFreeHost(h_sbuf));
    CUDA(cudaFreeHost(h_rbuf));
    CUDA(cudaFreeHost(h_full));

    double t_fin = wtime() - fin_start;
    double overall_end = wtime();

    double my[13] = {overall_end - overall_start, loop_end - loop_start, t_kernel, t_err,
                     t_pack, t_d2h, t_mpi, t_h2d, t_unpack, t_full_d2h, t_full_h2d, t_init, t_fin};
    double mx[13], global_err;
    MPI_Reduce(my, mx, 13, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
    MPI_Reduce(&max_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);

    if (rank == 0) {
        if (VERBOSE)
            printf("procs^N^L^total^loop^kernel^err^pack^d2h^mpi^h2d^unpack^full_d2h^full_h2d^init^finalize^max_err\n");
        printf("%d^%d^%s^%.9f^%.9f^%.9f^%.9f^%.9f^%.9f^%.9f^%.9f^%.9f^%.9f^%.9f^%.9f^%.9f^%.8e\n",
               size, N, L, mx[0], mx[1], mx[2], mx[3], mx[4], mx[5], mx[6], mx[7], mx[8],
               mx[9], mx[10], mx[11], mx[12], global_err);
    }

    MPI_Comm_free(&node_comm);
    MPI_Finalize();
    return 0;
}
