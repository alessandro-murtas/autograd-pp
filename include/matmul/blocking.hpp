#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <unistd.h>
#include "matrix.hpp"

namespace matmul::blocking {

    /*
    Shared code for the cache-friendly kernels: cache sizes, block sizes, packing of B
    and the serial block loop. Each kernel only provides the body that multiplies one block:
        body(a, lda, b, ldb, c, ldc, rows, kc, nc):  c[rows x nc] += a[rows x kc] * b[kc x nc]
    Cache sizes are read with sysconf (the core the program starts on), with a small default
    if it reports nothing.
    */
    struct CacheSizes {
        size_t l2;     // bytes
        size_t line;   // bytes
    };

    inline CacheSizes detect_caches() {
        CacheSizes cs{256 * 1024, 64};
    #ifdef _SC_LEVEL2_CACHE_SIZE
        const long l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
        const long line = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
        if (l2 > 0) cs.l2 = size_t(l2);
        if (line > 0) cs.line = size_t(line);
    #endif
        return cs;
    }

    inline const CacheSizes caches = detect_caches();

    // nc: one packed row = 16 cache lines
    template<typename T>
    size_t auto_nc() {
        return std::max<size_t>(1, 16 * caches.line / sizeof(T));
    }

    // kc: the kc x nc block takes 1/24 of L2 (best in a sweep), multiple of 4
    template<typename T>
    size_t auto_kc() {
        const size_t kc = (caches.l2 / 24) / (auto_nc<T>() * sizeof(T));
        return std::max<size_t>(4, kc - kc % 4);
    }

    // mc (parallel only): at least 16 tasks per thread, tile of C in half of L2, even, at least 2
    template<typename T>
    size_t auto_mc(size_t M, size_t N, size_t nc, size_t threads) {
        const size_t col_panels = (N + nc - 1) / nc;
        size_t mc = M * col_panels / (16 * std::max<size_t>(1, threads));
        mc = std::min(mc, (caches.l2 / 2) / (std::max<size_t>(1, std::min(nc, N)) * sizeof(T)));
        mc -= mc % 2;
        return std::max<size_t>(2, mc);
    }

    // 0 = auto
    template<typename T> size_t resolve_kc(size_t kc) { return kc ? kc : auto_kc<T>(); }
    template<typename T> size_t resolve_nc(size_t nc) { return nc ? nc : auto_nc<T>(); }

    // packing buffer aligned to a cache line (std::vector only guarantees 16 bytes)
    template<typename T>
    std::unique_ptr<T[], decltype(&std::free)> aligned_buffer(size_t n) {
        const size_t bytes = (n * sizeof(T) + 63) / 64 * 64;   // aligned_alloc needs a multiple of 64
        return {static_cast<T*>(std::aligned_alloc(64, bytes)), &std::free};
    }

    /*
    Copies the kc x nc block of B at (row, col) into buf, contiguous.
    In B the rows of the block are N apart: for power-of-two N they all map to the same cache sets.
    */
    template<typename T>
    void pack_b(const T* b, size_t ldb, size_t row, size_t col, size_t kc, size_t nc, T* buf) {
        for (size_t k = 0; k < kc; ++k)
            std::copy_n(b + (row + k) * ldb + col, nc, buf + k * nc);
    }

    /*
    Serial block loop: for each kc x nc block of B, pack it once and let all rows of A use it,
    so B is not re-read from L3/RAM for every row of A.
    */
    template<typename T, typename Body>
    void serial(Body&& body, const Matrix<T>& A, const Matrix<T>& B, Matrix<T>& res,
                size_t kc = 0, size_t nc = 0) {

        if (A.cols() != B.rows()) throw std::invalid_argument("A.cols != B.rows");
        kc = resolve_kc<T>(kc);
        nc = resolve_nc<T>(nc);

        const size_t M = A.rows();
        const size_t K = A.cols();
        const size_t N = B.cols();

        const T* a = A.data();
        const T* b = B.data();
        T* c = res.data();

        //the bodies accumulate, so res starts from zero
        std::fill_n(c, M * N, T{});

        auto buf = aligned_buffer<T>(std::min(kc, K) * std::min(nc, N));

        for (size_t jc = 0; jc < N; jc += nc) {

            const size_t ncur = std::min(nc, N - jc);

            for (size_t pc = 0; pc < K; pc += kc) {

                const size_t kcur = std::min(kc, K - pc);

                pack_b(b, N, pc, jc, kcur, ncur, buf.get());

                body(a + pc, K, buf.get(), ncur, c + jc, N, M, kcur, ncur);
            }
        }
    }
}
