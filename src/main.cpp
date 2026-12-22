#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <cblas.h>

#include "benchmark.hpp"
#include "matrix.hpp"
#include "matmul/naive.hpp"
#include "matmul/optimized.hpp"
#include "matmul/parallel.hpp"

int main(int argc, char* argv[]){
    size_t A_rows, A_cols, B_cols;
    unsigned reps;

    if (argc >= 4) {
        A_rows = atoi(argv[1]);
        A_cols = atoi(argv[2]);
        B_cols = atoi(argv[3]);

        if (argc >= 5) {
            reps = atoi(argv[4]);
        } else {
            reps = 10;
        }
    } else {
        std::cout << "A rows: ";
        std::cin >> A_rows;
        std::cout << "A cols: ";
        std::cin >> A_cols;
        std::cout << "B cols: ";
        std::cin >> B_cols;
        std::cout << "reps: ";
        std::cin >> reps;
    }

    // constructing random A and B matrices
    Matrix A = Matrix<double>::random(A_rows, A_cols);
    Matrix B = Matrix<double>::random(A_cols, B_cols);

    Matrix res = Matrix<double>::zeros(A_rows, B_cols);

    //lambdas for easier benchmarking
    auto multiply_naive = [&] {
        matmul::naive(A, B, res);
    };

    auto multiply_SIMD = [&] {
        matmul::SIMD(A,B,res);
    };

    //same SIMD kernel, but parallel::mult splits the work among the OpenMP threads
    auto multiply_parallel_SIMD = [&] {
        matmul::parallel::mult(matmul::SIMD<double>, A, B, res);
    };

    //same idea as SIMD, with i and k unrolled (uses default 2x4)
    auto multiply_unrolled = [&] {
        matmul::unrolled(A, B, res);
    };

    auto multiply_parallel_unrolled = [&] {
        matmul::parallel::mult(matmul::unrolled<double>, A, B, res);
    };

    //cache-friendly versions (same inner loops on packed blocks of B)
    auto multiply_SIMD_blocked = [&] {
        matmul::SIMD_blocked(A, B, res);
    };

    auto multiply_parallel_SIMD_blocked = [&] {
        matmul::parallel::mult_blocked(matmul::detail::simd_block<double>, A, B, res);
    };

    auto multiply_unrolled_blocked = [&] {
        matmul::unrolled_blocked(A, B, res);
    };

    auto multiply_parallel_unrolled_blocked = [&] {
        matmul::parallel::mult_blocked(matmul::detail::unrolled_block<double>, A, B, res);
    };

    Matrix blas_res = Matrix<double>::zeros(A_rows, B_cols);

    auto multiply_blas = [&] {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, A_rows, B_cols, A_cols, 1.0, A.data(), A_cols, B.data(), B_cols, 0.0, blas_res.data(), B_cols);
    };

    //1e-12 was too strict: the rounding error grows with A_cols and big matrices failed for no reason
    const double tol = 1e-10;

    //OBLAS measured only once (with the same reps as the others) and reused in every check
    const double blas_ms = benchmark::time(multiply_blas, reps);

    std::cout << "Naive implementation: " << std::endl;
    benchmark::check(multiply_naive, res, blas_ms, blas_res, tol, reps);

    std::cout << "SIMD implementation (i-k-j order, vectorized j loop): " << std::endl;
    benchmark::check(multiply_SIMD, res, blas_ms, blas_res, tol, reps);

    std::cout << "Parallel SIMD implementation (SIMD + blocking + OpenMP): " << std::endl;
    benchmark::check(multiply_parallel_SIMD, res, blas_ms, blas_res, tol, reps);

    std::cout << "Unrolled implementation (SIMD + 2x4 unrolling of i and k): " << std::endl;
    benchmark::check(multiply_unrolled, res, blas_ms, blas_res, tol, reps);

    std::cout << "Parallel unrolled implementation (SIMD + 2x4 unrolling + blocking + OpenMP): " << std::endl;
    benchmark::check(multiply_parallel_unrolled, res, blas_ms, blas_res, tol, reps);

    std::cout << "SIMD blocked implementation (SIMD + packed kc x nc blocks of B): " << std::endl;
    benchmark::check(multiply_SIMD_blocked, res, blas_ms, blas_res, tol, reps);

    std::cout << "Parallel SIMD blocked implementation (SIMD blocked + OpenMP over tasks): " << std::endl;
    benchmark::check(multiply_parallel_SIMD_blocked, res, blas_ms, blas_res, tol, reps);

    std::cout << "Unrolled blocked implementation (2x4 unrolling + packed kc x nc blocks of B): " << std::endl;
    benchmark::check(multiply_unrolled_blocked, res, blas_ms, blas_res, tol, reps);

    std::cout << "Parallel unrolled blocked implementation (unrolled blocked + OpenMP over tasks): " << std::endl;
    benchmark::check(multiply_parallel_unrolled_blocked, res, blas_ms, blas_res, tol, reps);

    return 0;
}