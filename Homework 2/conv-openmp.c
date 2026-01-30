#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

/*
 * M: a w by w input matrix
 * K: a k by k input matrix
 * C: a w by w output matrix containing the result of
 *    padded convolution of M and K
 */
void conv(int* M, int w, int* K, int k, int* C) {
    int d = w + k - 1;
    int pad = k / 2;
    
    int *D = calloc(d * d, sizeof(int));

    #pragma omp parallel for schedule(static) collapse(2)
    for (int r = 0; r < w; r++) {
        for (int c = 0; c < w; c++) {
            D[(r + pad) * d + (c + pad)] = M[r * w + c];
        }
    }

    int tile_size = 32;  // Tunable for best cache utilization

    // Parallel convolution with tiling for better cache locality
    #pragma omp parallel for schedule(static) collapse(2)
    for (int x = 0; x < w; x += tile_size) {
        for (int y = 0; y < w; y += tile_size) {
            for (int i = x; i < x + tile_size; i++) {
                for (int j = y; j < y + tile_size; j++) {
                    int result = 0;

                    // Use SIMD for kernel multiplication
                    #pragma omp simd reduction(+:result)
                    for (int ki = 0; ki < k; ki++) {
                        for (int kj = 0; kj < k; kj++) {
                            result += D[(i + ki) * d + (j + kj)] * K[ki * k + kj];
                        }
                    }
                    C[i * w + j] = result;
                }
            }
        }
    }
}

int* readMatrix(const char* file_path, int* w) {
    FILE* mat_file = fopen(file_path, "r");

    fscanf(mat_file, "%d", w);
    int* M = malloc(sizeof(int) * (*w) * (*w));

    int idx = 0;
    while (fscanf(mat_file, "%d", &M[idx++]) != EOF);

    fclose(mat_file);
    return M;
}

bool verify(const char* ans_path, int* C, int w) {
    FILE* ans_file = fopen(ans_path, "r");
    if (!ans_file) {
        fprintf(stderr, "Invalid answer file\n");
        exit(1);
    }

    int ans_w;
    fscanf(ans_file, "%d", &ans_w);
    if (ans_w != w) return false;

    int idx = 0;
    int num;
    while (fscanf(ans_file, "%d", &num) != EOF) {
        if (C[idx++] != num) return false;
    }

    fclose(ans_file);
    return true;
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s MATRIX KERNEL ANSWER\n", argv[0]);
        return 1;
    }

    int w, k;
    int* M = readMatrix(argv[1], &w);
    int* K = readMatrix(argv[2], &k);
    int* C = malloc(sizeof(int) * w * w);

    struct timespec beg, end;
    clock_gettime(CLOCK_MONOTONIC, &beg);
    conv(M, w, K, k, C);
    clock_gettime(CLOCK_MONOTONIC, &end);

    if (verify(argv[3], C, w)) {
        double elapsed_time = (end.tv_sec - beg.tv_sec) * 1e6 + (end.tv_nsec - beg.tv_nsec) / 1e3;
        printf("Correct!\nElapsed time: %.2lf us\n", elapsed_time);
    } else {
        puts("Wrong!");
    }

    free(M);
    free(K);
    free(C);
    return 0;
}

