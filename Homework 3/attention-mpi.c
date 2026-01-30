#include <math.h>
#include <mpi.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// NOTE: feel free to include any header you need, but we will not
// link libraries other than C's math library for you.
#include <immintrin.h>

// NOTE: feel free to add new macros
#define BLOCK_SIZE 32
#define max(a,b) (((a) > (b))? (a): (b))
#define min(a,b) (((a) < (b))? (a): (b))

// NOTE: feel free to add new functions
static double _arena[1 << 28] __attribute__((aligned(64)));
static double* fast_alloc(int len) {
    static int offset = 0;

    // Get pointer to current offset
    double* ptr = &_arena[offset];

    // Compute misalignment manually (64 bytes = 8 doubles)
    unsigned long addr = (unsigned long)(void*)ptr;
    int misalign = addr & 63;

    if (misalign != 0) {
        int fix = (64 - misalign) / sizeof(double);
        offset += fix;
        ptr = &_arena[offset];
    }

    // Memory warm-up: touch each 4KB page to fault it in
    size_t bytes = len * sizeof(double);
    for (size_t i = 0; i < bytes; i += 4096) {
        ((volatile char*)ptr)[i] = 0;
    }

    offset += len + 8;  // Add padding to avoid aliasing
    return ptr;
}

static inline double reduce_add_pd(__m512d v) {
    __m256d low  = _mm512_castpd512_pd256(v);           // lower 256 bits
    __m256d high = _mm512_extractf64x4_pd(v, 1);        // upper 256 bits
    __m256d sum256 = _mm256_add_pd(low, high);          // 4+4 doubles = 8
    __m128d low128  = _mm256_castpd256_pd128(sum256);
    __m128d high128 = _mm256_extractf128_pd(sum256, 1);
    __m128d sum128 = _mm_add_pd(low128, high128);       // 2+2 doubles = 4

    double result[2];
    _mm_storeu_pd(result, sum128);
    return result[0] + result[1];
}

static inline __m512d fast_exp_precise_avx512(__m512d x) {
    const __m512d LOG2E = _mm512_set1_pd(1.4426950408889634);
    // const __m512d LN2   = _mm512_set1_pd(0.6931471805599453);

    // x * LOG2E
    __m512d xf = _mm512_mul_pd(x, LOG2E);

    // Extract integer part: i = floor(xf)
    __m512d i_float = _mm512_floor_pd(xf);
    __m512i i_int = _mm512_cvttpd_epi64(i_float);

    // f = xf - floor(xf)
    __m512d f = _mm512_sub_pd(xf, i_float);

    // Polynomial approximation of 2^f (5th-degree minimax)
    // p = 1 + f*(a + f*(b + f*(c + f*d)))
    __m512d a = _mm512_set1_pd(0.6931471805599453);
    __m512d b = _mm512_set1_pd(0.2402265069591007);
    __m512d c = _mm512_set1_pd(0.055504108664821576);
    __m512d d = _mm512_set1_pd(0.009618129107628477);
    __m512d e = _mm512_set1_pd(0.0013333558146428441);

    __m512d p = _mm512_fmadd_pd(f, e, d);
    p = _mm512_fmadd_pd(f, p, c);
    p = _mm512_fmadd_pd(f, p, b);
    p = _mm512_fmadd_pd(f, p, a);
    p = _mm512_fmadd_pd(f, p, _mm512_set1_pd(1.0));

    // Compute final result: p * 2^i
    __m512d result = _mm512_scalef_pd(p, _mm512_cvtepi64_pd(i_int));
    return result;
}

// Literally over-engineered
static void attention_OG(double* restrict Q, double* restrict K, double* restrict VT, double* restrict result, int m, int n, int dk, int dv) {
    // TODO: your serial attention implementation
    int i, j, k;
    double *scores = fast_alloc(m * n);
    const double alpha = 1.0 / sqrt(dk);

    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            __m512d sum_vec = _mm512_setzero_pd();
            for (k = 0; k + 7 < dk; k += 8) {
                _mm_prefetch((char*)(&Q[i * dk + k + 8]), _MM_HINT_T0);
                _mm_prefetch((char*)(&K[j * dk + k + 8]), _MM_HINT_T0);
                // Load 8 elements from A[i][k:k+8]
                __m512d a = _mm512_loadu_pd(&Q[i * dk + k]);
                // Load 8 elements from B[j][k:k+8]
                __m512d b = _mm512_loadu_pd(&K[j * dk + k]);
                sum_vec = _mm512_fmadd_pd(a, b, sum_vec);  // sum += a * b
            }

            // Horizontal sum of 8 packed doubles
            double total = reduce_add_pd(sum_vec);

            // Scalar tail
            for (; k < dk; k++) {
                total += Q[i * dk + k] * K[j * dk + k];
            }
            scores[i * n + j] = alpha * total;
        }
    }

    for (i = 0; i < m; i++) {
        double sum_z = 0.0;
        double* row = &scores[i * n];
        __m512d max_vec = _mm512_set1_pd(row[0]); // start with the first 8 elements
        
        for (j = 0; j + 7 < n; j += 8) {
            __m512d v = _mm512_loadu_pd(&row[j]);
            max_vec = _mm512_max_pd(max_vec, v);
        }
        
        // Horizontal reduce to scalar
        __m256d low  = _mm512_castpd512_pd256(max_vec);
        __m256d high = _mm512_extractf64x4_pd(max_vec, 1);
        __m256d max256 = _mm256_max_pd(low, high);
        
        __m128d low128  = _mm256_castpd256_pd128(max256);
        __m128d high128 = _mm256_extractf128_pd(max256, 1);
        __m128d max128 = _mm_max_pd(low128, high128);
        
        double temp[2];
        _mm_storeu_pd(temp, max128);
        double max_z = max(temp[0], temp[1]);
        
        // Scalar tail
        for (; j < n; j++) {
            max_z = max(max_z, row[j]);
        }

        for (j = 0; j + 7 < n; j += 8) {
            __m512d v = _mm512_loadu_pd(&row[j]);
            __m512d shifted = _mm512_sub_pd(v, _mm512_set1_pd(max_z));
            __m512d exp_v = fast_exp_precise_avx512(shifted);
            _mm512_storeu_pd(&row[j], exp_v);
    
            // Horizontal add: accumulate to sum_z
            __m256d low  = _mm512_castpd512_pd256(exp_v);
            __m256d high = _mm512_extractf64x4_pd(exp_v, 1);
            __m256d sum256 = _mm256_add_pd(low, high);
            __m128d low128  = _mm256_castpd256_pd128(sum256);
            __m128d high128 = _mm256_extractf128_pd(sum256, 1);
            __m128d sum128 = _mm_add_pd(low128, high128);
            double temp[2];
            _mm_storeu_pd(temp, sum128);
            sum_z += temp[0] + temp[1];
        }

        for (; j < n; j++) {
            row[j] = exp(row[j] - max_z);
            sum_z += row[j];
        }

        double inv_sum = 1.0 / sum_z;
        for (j = 0; j + 7 < n; j += 8) {
            __m512d v = _mm512_loadu_pd(&row[j]);
            v = _mm512_mul_pd(v, _mm512_set1_pd(inv_sum));
            _mm512_storeu_pd(&row[j], v);
        }
        for (; j < n; j++) {
            row[j] *= inv_sum;
        }
    }

    // bottleneck
    for (i = 0; i < m; i++) {
        for (j = 0; j < dv; j++) {
            __m512d sum_vec = _mm512_setzero_pd();
            for (k = 0; k + 7 < n; k += 8) {
                _mm_prefetch((char*)(&scores[i * n + k + 8]), _MM_HINT_T0);
                _mm_prefetch((char*)(&VT[j * n + k + 8]), _MM_HINT_T0);
                // Load 8 elements from A[i][k:k+8]
                __m512d a = _mm512_loadu_pd(&scores[i * n + k]);
                // Load 8 elements from B[j][k:k+8]
                __m512d b = _mm512_loadu_pd(&VT[j * n + k]);
                sum_vec = _mm512_fmadd_pd(a, b, sum_vec);  // sum += a * b
            }

            // Horizontal sum of 8 packed doubles
            double total = reduce_add_pd(sum_vec);

            // Scalar tail
            for (; k < n; k++) {
                total += scores[i * n + k] * VT[j * n + k];
            }
            result[i * dv + j] = total;
        }
    }
}

/*
 * Q: m by dk
 * K: n by dk
 * V: n by dv
 * result: m by dv, containing the attention result
 */
void attention(double* Q, double* K, double* V, double* result,
               int m, int n, int dk, int dv,
               int mpi_rank, int mpi_size) {
    // TODO: your Open MPI attention implementation
    // NOTE:
    //  - you should not read testing data from the file by yourself
    //  - only rank 0 has the input data (including m, n, dk, dv),
    //    you should figure out a way to distribute the data.
    //  - you only need to provide your answer in rank 0's result buffer
    MPI_Request reqs[3];

    MPI_Bcast(&m, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&dk, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&dv, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int r = m / mpi_size;
    double *local_Q = fast_alloc(r * dk);
    double *local_result = fast_alloc(r * dv);

    if (mpi_rank == 0) {
        // fast transpose with blocking + new buffer for no reason 🔥
        double *VT = fast_alloc(n * dv);
        for (int ii = 0; ii < n; ii += BLOCK_SIZE) {
            int max_i = min(n, ii + BLOCK_SIZE);
            for (int jj = 0; jj < dv; jj += BLOCK_SIZE) {
                int max_j = min(dv, jj + BLOCK_SIZE);
                for (int i = ii; i < max_i; i++) {
                    for (int j = jj; j < max_j; j++) {
                        VT[j * n + i] = V[i * dv + j];
                    }
                }
            }
        }
        // bruh 💀
        V = VT;
    }
    else {
        K = fast_alloc(n * dk);
        V = fast_alloc(n * dv);
    }

    // Start non-blocking communication
    MPI_Ibcast(V, n * dv, MPI_DOUBLE, 0, MPI_COMM_WORLD, &reqs[0]);
    MPI_Ibcast(K, n * dk, MPI_DOUBLE, 0, MPI_COMM_WORLD, &reqs[1]);
    MPI_Iscatter(Q, r * dk, MPI_DOUBLE, local_Q, r * dk, MPI_DOUBLE, 0, MPI_COMM_WORLD, &reqs[2]);

    // Wait for input data before computing
    MPI_Waitall(3, reqs, MPI_STATUSES_IGNORE);

    attention_OG(local_Q, K, V, local_result, r, n, dk, dv);

    MPI_Gather(local_result, r * dv, MPI_DOUBLE, result, r * dv, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (mpi_rank == 0 && (r *= mpi_size) < m) {
        attention_OG(Q + r * dk, K, V, result + r * dv, m - r, n, dk, dv);
    }
}

// WARN: You are forbidden to modify the codes after the line in your submission.
// Before submitting your code, the output of running the following command
// should be empty: `diff <(tail -n 127 <template code>) <(tail -n 127 <your code>)`

// ----------------------------- You shall not pass! ----------------------------- //

void read_matrix(double** M, size_t len, FILE* file) {
    *M = (double*) malloc(len * sizeof(double));
    if (fread(*M, sizeof(double), len, file) != len) {
        fprintf(stderr, "Invalid testing data.\n");
        exit(1);
    }
}

/*
 * Reads Q, K, and V matrices from the testing data file
 * File format:
 *   1. 4 integers: m, n, dk, dv
 *   2. m*dk doubles -> Q
 *   3. n*dk doubles -> K
 *   4. n*dv doubles -> V
 */
void read_matrices(const char* file_path, double** Q, double** K, double** V,
                  int *m, int *n, int *dk, int *dv) {
    FILE* file = fopen(file_path, "rb");
    if (!file) {
        fprintf(stderr, "Cannot open file: %s\n", file_path);
        exit(1);
    }

    if (fread(m, sizeof(int), 1, file) != 1 ||
        fread(n, sizeof(int), 1, file) != 1 ||
        fread(dk, sizeof(int), 1, file) != 1 ||
        fread(dv, sizeof(int), 1, file) != 1) {
        fprintf(stderr, "Invalid testing data.\n");
        exit(1);
    }

    read_matrix(Q, (*m) * (*dk), file);
    read_matrix(K, (*n) * (*dk), file);
    read_matrix(V, (*n) * (*dv), file);

    fclose(file);
}

bool verify(const char* file_path, const double* result) {
    FILE* file = fopen(file_path, "rb");
    if (!file) {
        fprintf(stderr, "Cannot open answer file: %s\n", file_path);
        return false;
    }

    int m, n, dk, dv;
    if (fread(&m, sizeof(int), 1, file) != 1 ||
        fread(&n, sizeof(int), 1, file) != 1 ||
        fread(&dk, sizeof(int), 1, file) != 1 ||
        fread(&dv, sizeof(int), 1, file) != 1) {
        fprintf(stderr, "Invalid testing data.\n");
        exit(1);
    }

    int offset = sizeof(int) * 4 + sizeof(double) * (m * dk + n * dk + n * dv);
    fseek(file, offset, SEEK_SET);

    bool res = true;
    double threshold = 0.02;
    double* row = (double*) malloc(sizeof(double) * dv);

    for (int i = 0; i < m; i++) {
        int base = i * dv;
        fread(row, sizeof(double), dv, file);
        for (int j = 0; j < dv; j++) {
            if (isnan(result[base + 1]) || fabs(result[base + j] - row[j]) > threshold) {
                printf("Expect result[%d][%d] to be %lf, but it is %lf\n", i, j, row[j], result[base + j]);
                res = false;
                goto end;
            }
        }
    }

end:
    free(row);
    fclose(file);
    return res;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <testing data>\n", argv[0]);
        return 1;
    }   

    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    double* Q = NULL;
    double* K = NULL;
    double* V = NULL;
    double* result = NULL;
    int m, n, dk, dv;

    if (rank == 0) {
        read_matrices(argv[1], &Q, &K, &V, &m, &n, &dk, &dv);
        result = malloc(sizeof(double) * m * dv);
    }

    double beg, duration, duration_max;
    beg = MPI_Wtime();
    attention(Q, K, V, result, m, n, dk, dv, rank, size);
    duration = MPI_Wtime() - beg;

    MPI_Reduce(&duration, &duration_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        if (verify(argv[1], result)) {
            printf("Correct!\nElapsed time: %.2lf us\n", duration_max * 1e6);
        } else {
            puts("Wrong!");
        }
    }

    MPI_Finalize();

    free(Q);
    free(K);
    free(V);
    free(result);
    return 0;
}
