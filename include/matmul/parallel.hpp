#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <omp.h>
#include "matrix.hpp"
#include "parallel_strategies.hpp"
#include "blocking.hpp"

namespace matmul::parallel {

    /*
    Parallelizes any serial kernel(A, B, res) with OpenMP, without modifying it
    The kernel must overwrite res and support concurrent calls on disjoint outputs and res must be a matrix distinct from both A and B
    Depending on the size:
    - small product: serial, starting the threads would cost more than the product
    - B fits in cache, or fewer than 2 tiles per thread: split of res by rows (by_rows)
    - otherwise: split of res in tiles (by_tiles)
    bn = B.cols() and bk = A.cols() turn the blocking off, to measure it apart from the parallelism
    */
    template<typename T, typename Kernel>
    void mult(Kernel&& kernel, const Matrix<T>& A, const Matrix<T>& B, Matrix<T>& res,
              size_t bm = 32, size_t bn = 64, size_t bk = 128) {

        const size_t M = A.rows();
        const size_t K = A.cols();
        const size_t N = B.cols();

        // checked here: an exception thrown inside a parallel region would end the program
        if (K != B.rows()) throw std::invalid_argument("A.cols != B.rows");

        if (res.rows() != M || res.cols() != N) throw std::invalid_argument("res has wrong shape");

        if (bm == 0 || bn == 0 || bk == 0) throw std::invalid_argument("tile size must be > 0");

        // empty product: res is all zeros
        if (M == 0 || N == 0 || K == 0) {
            std::fill_n(res.data(), M * N, T{});
            return;
        }

        const size_t tiles = detail::block_count(M, bm) * detail::block_count(N, bn);
        const size_t threads = omp_get_max_threads();

        // thresholds and tile sizes to be tuned
        if (M * N * K <= 64 * 64 * 64) {
            kernel(A, B, res);
        } else if (K * N * sizeof(T) <= 256 * 1024 || tiles < 2 * threads) {
            detail::by_rows(kernel, A, B, res);
        } else {
            detail::by_tiles(kernel, A, B, res, bm, bn, bk);
        }
    }

    /*
    Cache-friendly counterpart of mult: takes the block body of a kernel (optimized::detail::simd_block
    or unrolled_block) instead of the whole kernel.
    res is split in tasks of mc rows x nc columns, scheduled dynamically (E-cores are slower than P-cores).
    Each thread packs the kc x nc blocks of B for its task into its own buffer, so no barriers are needed.
    kc = nc = mc = 0: block sizes from the detected caches (blocking.hpp).
    */
    template<typename T, typename Body>
    void mult_blocked(Body&& body, const Matrix<T>& A, const Matrix<T>& B, Matrix<T>& res,
                      size_t kc = 0, size_t nc = 0, size_t mc = 0) {

        const size_t M = A.rows();
        const size_t K = A.cols();
        const size_t N = B.cols();

        // checked here: an exception thrown inside a parallel region would end the program
        if (K != B.rows()) throw std::invalid_argument("A.cols != B.rows");
        if (res.rows() != M || res.cols() != N) throw std::invalid_argument("res has wrong shape");
        kc = blocking::resolve_kc<T>(kc);
        nc = blocking::resolve_nc<T>(nc);
        if (mc == 0) mc = blocking::auto_mc<T>(M, N, nc, size_t(omp_get_max_threads()));

        // same rule as mult: for a small product starting the threads costs more than the product
        if (M * N * K <= 64 * 64 * 64) {
            blocking::serial(body, A, B, res, kc, nc);
            return;
        }

        const T* a = A.data();
        const T* b = B.data();
        T* c = res.data();

        const size_t ni = detail::block_count(M, mc);
        const size_t nj = detail::block_count(N, nc);

        #pragma omp parallel
        {
            // one packing buffer per thread, allocated once
            auto buf = blocking::aligned_buffer<T>(std::min(kc, K) * std::min(nc, N));

            #pragma omp for collapse(2) schedule(dynamic)
            for (size_t j = 0; j < nj; ++j) {
                for (size_t i = 0; i < ni; ++i) {

                    const size_t jc = j * nc;
                    const size_t ncur = std::min(nc, N - jc);
                    const size_t first = i * mc;
                    const size_t rows = std::min(mc, M - first);

                    // the body accumulates, so this task's piece of res starts from zero
                    for (size_t r = first; r < first + rows; ++r)
                        std::fill_n(c + r * N + jc, ncur, T{});

                    for (size_t pc = 0; pc < K; pc += kc) {

                        const size_t kcur = std::min(kc, K - pc);

                        blocking::pack_b(b, N, pc, jc, kcur, ncur, buf.get());

                        body(a + first * K + pc, K, buf.get(), ncur, c + first * N + jc, N, rows, kcur, ncur);
                    }
                }
            }
        }
    }
}
