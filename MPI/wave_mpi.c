#define _GNU_SOURCE   // нужен для clock_gettime при -std=c11
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpi.h>

#define PI 3.1415926535
#define ID(i, j, k) (((i) * (ny + 2) + (j)) * (nz + 2) + (k))
#define u_an(x, y, z, t) (sin(PI * (x) / Lx) * sin(PI * (y) / Ly) * sin(PI * (z) / Lz) * cos(at * (t)))

double Lx, Ly, Lz, at;

int nx, ny, nz;
int ig, jg, kg;
int lo[3], hi[3];
MPI_Comm cart_comm;
double *sbuf, *rbuf;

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

void face(double *u, int d, int plane, double *buf, int pack)
{
    int a[3] = {1, 1, 1};
    int b[3] = {nx, ny, nz};
    int i, j, m = 0;
    int k;
    a[d] = plane;
    b[d] = plane;
    for (i = a[0]; i <= b[0]; i++)
        for (j = a[1]; j <= b[1]; j++)
            for (k = a[2]; k <= b[2]; k++) {
                if (pack) 
                    buf[m] = u[ID(i, j, k)];
                else 
                    u[ID(i, j, k)] = buf[m];
                m++;
            }
}

void exchange(double *u)
{
    int n[3] = {nx, ny, nz};
    int d, cnt;

    for (d = 0; d < 3; d++) {
        cnt = nx * ny * nz / n[d];

        face(u, d, n[d], sbuf, 1);
        MPI_Sendrecv(sbuf, cnt, MPI_DOUBLE, hi[d], d,
                     rbuf, cnt, MPI_DOUBLE, lo[d], d,
                     cart_comm, MPI_STATUS_IGNORE);
        if (lo[d] != MPI_PROC_NULL)
            face(u, d, 0, rbuf, 0);

        face(u, d, 1, sbuf, 1);
        MPI_Sendrecv(sbuf, cnt, MPI_DOUBLE, lo[d], d + 10,
                     rbuf, cnt, MPI_DOUBLE, hi[d], d + 10,
                     cart_comm, MPI_STATUS_IGNORE);
        if (hi[d] != MPI_PROC_NULL)
            face(u, d, n[d] + 1, rbuf, 0);
    }
}

static double wtime(void) {
    struct timespec timey;
    clock_gettime(CLOCK_MONOTONIC_RAW, &timey);
    return (long long)timey.tv_sec * 1e+9 + timey.tv_nsec;
}

int main(int argc, char **argv)
{
    int rank, size, i, j, k, d, n;

    int N = 0;
    char L[16];

    double T = 0.01;

    MPI_Init(&argc, &argv);
    // double overall_start = MPI_Wtime();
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

        if (strcmp(argv[2], "pi") == 0) {
            Lx = PI;
        } else {
            Lx = strtod(argv[2], NULL);
        }

        strcpy(L, argv[2]);

        if (strcmp(argv[3], "pi") == 0) {
            Ly = PI;
        } else {
            Ly = strtod(argv[3], NULL);
        }

        if (strcmp(argv[4], "pi") == 0) {
            Lz = PI;
        } else {
            Lz = strtod(argv[4], NULL);
        }

        T = strtod(argv[5], NULL);
    } else {
        MPI_Finalize();
        return -1;
    }

    at = PI * sqrt(1.0 / (Lx * Lx) + 1.0 / (Ly * Ly) + 1.0 / (Lz * Lz));
    int K = 20;
    double hx = Lx / N, hy = Ly / N, hz = Lz / N;
    double kx = 1.0 / (hx * hx), ky = 1.0 / (hy * hy), kz = 1.0 / (hz * hz);

    double tau = T / K;

    int dims[3] = {0, 0, 0};
    int periods[3] = {0, 0, 0};
    int coords[3];

    MPI_Dims_create(size, 3, dims);
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart_comm);
    MPI_Comm_rank(cart_comm, &rank);
    MPI_Cart_coords(cart_comm, rank, 3, coords);
    for (d = 0; d < 3; d++)
        MPI_Cart_shift(cart_comm, d, 1, &lo[d], &hi[d]);

    split(N + 1, dims[0], coords[0], &ig, &nx);
    split(N + 1, dims[1], coords[1], &jg, &ny);
    split(N + 1, dims[2], coords[2], &kg, &nz);

    int total = (nx + 2) * (ny + 2) * (nz + 2);
    double *u_prev = calloc(total, sizeof(double));
    double *u_n = calloc(total, sizeof(double));
    double *u_next = calloc(total, sizeof(double));
    sbuf = malloc(total * sizeof(double));
    rbuf = malloc(total * sizeof(double));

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
    // double parallel_start = MPI_Wtime();
    double parallel_start = wtime();

    for (i = ilo; i <= ihi; i++)
        for (j = jlo; j <= jhi; j++)
            for (k = klo; k <= khi; k++)
                u_prev[ID(i, j, k)] = u_an((ig + i - 1) * hx, (jg + j - 1) * hy, (kg + k - 1) * hz, 0.0);

    double err, max_err = 0.0;

    exchange(u_prev);
    err = 0.0;

    for (i = ilo; i <= ihi; i++)
        for (j = jlo; j <= jhi; j++)
            for (k = klo; k <= khi; k++) {
                int c = ID(i, j, k);
                double lap = (u_prev[ID(i - 1, j, k)] - 2 * u_prev[c] + u_prev[ID(i + 1, j, k)]) * kx
                           + (u_prev[ID(i, j - 1, k)] - 2 * u_prev[c] + u_prev[ID(i, j + 1, k)]) * ky
                           + (u_prev[ID(i, j, k - 1)] - 2 * u_prev[c] + u_prev[ID(i, j, k + 1)]) * kz;
                u_n[c] = u_prev[c] + tau * tau * lap / 2;

                double e = fabs(u_n[c] - u_an((ig + i - 1) * hx, (jg + j - 1) * hy, (kg + k - 1) * hz, tau));
                if (e > err) err = e;
            }
    if (err > max_err) max_err = err;

    for (n = 1; n < K; n++) {
        double t = (n + 1) * tau;
        err = 0.0;

        exchange(u_n);

        for (i = ilo; i <= ihi; i++)
            for (j = jlo; j <= jhi; j++)
                for (k = klo; k <= khi; k++) {
                    int c = ID(i, j, k);
                    double lap = (u_n[ID(i - 1, j, k)] - 2 * u_n[c] + u_n[ID(i + 1, j, k)]) * kx
                               + (u_n[ID(i, j - 1, k)] - 2 * u_n[c] + u_n[ID(i, j + 1, k)]) * ky
                               + (u_n[ID(i, j, k - 1)] - 2 * u_n[c] + u_n[ID(i, j, k + 1)]) * kz;
                    u_next[c] = 2 * u_n[c] - u_prev[c] + tau * tau * lap;

                    double e = fabs(u_next[c] - u_an((ig + i - 1) * hx, (jg + j - 1) * hy, (kg + k - 1) * hz, t));
                    if (e > err) err = e;
                }
        if (err > max_err) max_err = err;

        double *tmp = u_prev;
        u_prev = u_n;
        u_n = u_next;
        u_next = tmp;
    }

    // double parallel_end = MPI_Wtime();
    double parallel_end = wtime();

    free(u_prev);
    free(u_n);
    free(u_next);
    free(sbuf);
    free(rbuf);

    // double overall_end = MPI_Wtime();
    double overall_end = wtime();

    double my_parallel = parallel_end - parallel_start;
    double my_total = overall_end - overall_start;

    double parallel_time, t_total, global_err;
    MPI_Reduce(&my_parallel, &parallel_time, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
    MPI_Reduce(&my_total, &t_total, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
    MPI_Reduce(&max_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);

    if (rank == 0) {
        printf("%d^%d^%s^%.9f^%.9f\n", size, N, L, t_total/1e+9, parallel_time/1e+9);
        // printf("Максимальная ошибка: %.8e ^%.8e^\n", global_err, global_err);
    }

    MPI_Finalize();
    return 0;
}

