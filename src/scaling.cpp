/*
Runs one kernel with OMP_NUM_THREADS threads and prints one CSV line.
Usage: ./scaling m n k [reps] [float|double] [kernel] [--header]
Kernels: simd, unrolled (parallel::mult), simd_blocked, unrolled_blocked (parallel::mult_blocked), blas.
*/
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <cblas.h>
#include <omp.h>

// OpenBLAS-specific, missing from the generic (Netlib) cblas.h some distros install
extern "C" void openblas_set_num_threads(int num_threads);

#include "matrix.hpp"
#include "matmul/optimized.hpp"
#include "matmul/parallel.hpp"

namespace {

    template<typename T>
    void blas_gemm(const Matrix<T>& A, const Matrix<T>& B, Matrix<T>& C) {
        const int M = A.rows(), K = A.cols(), N = B.cols();
        if constexpr (std::is_same_v<T, double>)
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                        1.0, A.data(), K, B.data(), N, 0.0, C.data(), N);
        else
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                        1.0f, A.data(), K, B.data(), N, 0.0f, C.data(), N);
    }

    template<typename T>
    int run(size_t m, size_t n, size_t k, unsigned reps,
            const std::string& type, const std::string& kernel) {

        const auto A = Matrix<T>::random(m, n);
        const auto B = Matrix<T>::random(n, k);
        auto C   = Matrix<T>::zeros(m, k);
        auto ref = Matrix<T>::zeros(m, k);

        auto f = [&] {
            if (kernel == "blas") blas_gemm(A, B, C);
            else if (kernel == "unrolled")
                matmul::parallel::mult(matmul::unrolled<T>, A, B, C);
            else if (kernel == "simd_blocked")
                matmul::parallel::mult_blocked(matmul::detail::simd_block<T>, A, B, C);
            else if (kernel == "unrolled_blocked")
                matmul::parallel::mult_blocked(matmul::detail::unrolled_block<T>, A, B, C);
            else                  matmul::parallel::mult(matmul::SIMD<T>, A, B, C);
        };

        // warm-up
        f();

        std::vector<double> ms(reps);
        for (unsigned r = 0; r < reps; ++r) {
            const double t0 = omp_get_wtime();
            f();
            ms[r] = (omp_get_wtime() - t0) * 1e3;
        }
        std::sort(ms.begin(), ms.end());
        const double median = ms[reps / 2];
        const double best   = ms.front();

        // correctness check against OpenBLAS
        blas_gemm(A, B, ref);
        double max_err = 0.0;
        for (size_t i = 0; i < m * k; ++i)
            max_err = std::max(max_err, double(std::abs(C.data()[i] - ref.data()[i])));

        const double tol = 4.0 * n * std::numeric_limits<T>::epsilon();
        if (!(max_err <= tol)) {
            std::cerr << "ERROR: max_abs_err " << max_err << " > tol " << tol << '\n';
            return 2;
        }

        const double gflops = 2.0 * m * n * k / (median * 1e6);

        std::cout << kernel << ',' << type << ',' << omp_get_max_threads() << ','
                  << m << ',' << n << ',' << k << ','
                  << median << ',' << best << ',' << gflops << ',' << max_err << '\n';
        return 0;
    }
}

int main(int argc, char* argv[]) {
    std::vector<std::string> args(argv + 1, argv + argc);

    const bool header = std::erase(args, "--header") > 0;
    if (header)
        std::cout << "kernel,type,threads,m,n,k,median_ms,min_ms,gflops,max_abs_err\n";
    if (args.size() < 3) {
        if (header && args.empty()) return 0;
        std::cerr << "usage: " << argv[0]
                  << " m n k [reps] [float|double] [simd|blas|unrolled|simd_blocked|unrolled_blocked] [--header]\n";
        return 1;
    }

    const size_t m = std::stoul(args[0]);
    const size_t n = std::stoul(args[1]);
    const size_t k = std::stoul(args[2]);
    const unsigned reps = args.size() > 3 ? std::max(1ul, std::stoul(args[3])) : 5;
    const std::string type   = args.size() > 4 ? args[4] : "double";
    const std::string kernel = args.size() > 5 ? args[5] : "simd";

    if (kernel != "simd" && kernel != "blas" &&
        kernel != "unrolled" && kernel != "simd_blocked" && kernel != "unrolled_blocked") {
        std::cerr << "unknown kernel: " << kernel << '\n';
        return 1;
    }

    // same number of threads for OpenBLAS
    openblas_set_num_threads(omp_get_max_threads());

    if (type == "float")  return run<float>(m, n, k, reps, type, kernel);
    if (type == "double") return run<double>(m, n, k, reps, type, kernel);

    std::cerr << "unknown type: " << type << '\n';
    return 1;
}
