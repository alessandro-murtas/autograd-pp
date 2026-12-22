#pragma once

#include <algorithm>
#include <stdexcept>
#include "matrix.hpp"
#include "matmul/blocking.hpp"


namespace matmul{

    /*
    The result here is built row by row by adding the contribution of each element.
    In the inner loop (j), aik is fixed and is multiplied by the entire row of B.
    This gives the total contribution each iteration row by row.
    */
    template<typename T>
    void SIMD(const Matrix<T>& A, const Matrix<T>& B, Matrix<T>& res) {

        if (A.cols() != B.rows()) throw std::invalid_argument("A.cols != B.rows");

        const size_t M = A.rows();
        const size_t K = A.cols();
        const size_t N = B.cols();

        const T* a = A.data();
        const T* b = B.data();
        T* c = res.data();

        for (size_t i = 0; i < M; ++i) {

            const T ai0 = a[i * K];

            for (size_t j = 0; j < N; ++j) {
                c[i * N + j] = ai0 * b[j];
            }

            for (size_t k = 1; k < K; ++k) {

                const T aik = a[i * K + k];

                #pragma omp simd
                for (size_t j = 0; j < N; ++j) {
                    c[i * N + j] += aik * b[k * N + j];
                }
            }
        }
    }

    namespace detail {

        /*
        Computes MR rows of res at once (i .. i+MR-1), advancing k in steps of UK.
        This lets us reuse each loaded element of B across MR rows and avoid reloading C
        at every k. MR and UK are template parameters so the compiler can fully unroll
        the two inner loops while keeping the j loop vectorized.
        */
        template<typename T, size_t MR, size_t UK>
        void unrolled_rows(const T* a, const T* b, T* c, size_t i, size_t K, size_t N) {

            size_t k = 0;

            for (; k + UK <= K; k += UK) {

                T av[MR][UK];
                for (size_t r = 0; r < MR; ++r)
                    for (size_t u = 0; u < UK; ++u)
                        av[r][u] = a[(i + r) * K + k + u];

                #pragma omp simd
                for (size_t j = 0; j < N; ++j) {
                    for (size_t r = 0; r < MR; ++r) {
                        T acc = c[(i + r) * N + j];
                        for (size_t u = 0; u < UK; ++u)
                            acc += av[r][u] * b[(k + u) * N + j];
                        c[(i + r) * N + j] = acc;
                    }
                }
            }

            //remaining k steps if K is not a multiple of UK
            for (; k < K; ++k) {

                T av[MR];
                for (size_t r = 0; r < MR; ++r) av[r] = a[(i + r) * K + k];

                #pragma omp simd
                for (size_t j = 0; j < N; ++j) {
                    for (size_t r = 0; r < MR; ++r)
                        c[(i + r) * N + j] += av[r] * b[k * N + j];
                }
            }
        }
    }

    /*
    Same i-k-j approach as SIMD, but unrolling both i and k (MR rows and UK steps at a time).
    We picked 2x4 as the default after testing several combinations across AVX-512, AVX2 and SSE4,
    since it was the most consistent overall (see docs/unrolling_report.md). Going above MR * UK ~ 16
    hurts performance badly because of register pressure.
    */
    template<typename T, size_t MR = 2, size_t UK = 4>
    void unrolled(const Matrix<T>& A, const Matrix<T>& B, Matrix<T>& res) {

        if (A.cols() != B.rows()) throw std::invalid_argument("A.cols != B.rows");

        const size_t M = A.rows();
        const size_t K = A.cols();
        const size_t N = B.cols();

        //zero out res so unrolled_rows can just accumulate with += (also works for K == 0)
        std::fill_n(res.data(), M * N, T{});

        size_t i = 0;

        for (; i + MR <= M; i += MR)
            detail::unrolled_rows<T, MR, UK>(A.data(), B.data(), res.data(), i, K, N);

        //remaining rows if M is not a multiple of MR
        for (; i < M; ++i)
            detail::unrolled_rows<T, 1, UK>(A.data(), B.data(), res.data(), i, K, N);
    }

    namespace detail {

        /*
        Block body of SIMD: same i-k-j loop on a rows x kc block of A and a kc x nc block of B,
        accumulating into c. Also used by parallel::mult_blocked.
        */
        template<typename T>
        void simd_block(const T* a, size_t lda, const T* b, size_t ldb, T* c, size_t ldc,
                        size_t rows, size_t kc, size_t nc) {

            for (size_t i = 0; i < rows; ++i) {
                for (size_t k = 0; k < kc; ++k) {

                    const T aik = a[i * lda + k];

                    #pragma omp simd
                    for (size_t j = 0; j < nc; ++j) {
                        c[i * ldc + j] += aik * b[k * ldb + j];
                    }
                }
            }
        }

        /*
        Same as unrolled_rows, with row strides and kc / nc limits instead of K / N.
        */
        template<typename T, size_t MR, size_t UK>
        void unrolled_rows_block(const T* a, size_t lda, const T* b, size_t ldb, T* c, size_t ldc,
                                 size_t kc, size_t nc) {

            size_t k = 0;

            for (; k + UK <= kc; k += UK) {

                T av[MR][UK];
                for (size_t r = 0; r < MR; ++r)
                    for (size_t u = 0; u < UK; ++u)
                        av[r][u] = a[r * lda + k + u];

                #pragma omp simd
                for (size_t j = 0; j < nc; ++j) {
                    for (size_t r = 0; r < MR; ++r) {
                        T acc = c[r * ldc + j];
                        for (size_t u = 0; u < UK; ++u)
                            acc += av[r][u] * b[(k + u) * ldb + j];
                        c[r * ldc + j] = acc;
                    }
                }
            }

            //remaining k steps if kc is not a multiple of UK
            for (; k < kc; ++k) {

                T av[MR];
                for (size_t r = 0; r < MR; ++r) av[r] = a[r * lda + k];

                #pragma omp simd
                for (size_t j = 0; j < nc; ++j) {
                    for (size_t r = 0; r < MR; ++r)
                        c[r * ldc + j] += av[r] * b[k * ldb + j];
                }
            }
        }

        /*
        Block body of unrolled. Also used by parallel::mult_blocked.
        */
        template<typename T, size_t MR = 2, size_t UK = 4>
        void unrolled_block(const T* a, size_t lda, const T* b, size_t ldb, T* c, size_t ldc,
                            size_t rows, size_t kc, size_t nc) {

            size_t i = 0;

            for (; i + MR <= rows; i += MR)
                unrolled_rows_block<T, MR, UK>(a + i * lda, lda, b, ldb, c + i * ldc, ldc, kc, nc);

            for (; i < rows; ++i)
                unrolled_rows_block<T, 1, UK>(a + i * lda, lda, b, ldb, c + i * ldc, ldc, kc, nc);
        }
    }

    /*
    Cache-friendly SIMD: same loop, run on packed kc x nc blocks of B that stay in L2.
    kc = nc = 0: block sizes from the detected caches (blocking.hpp).
    */
    template<typename T>
    void SIMD_blocked(const Matrix<T>& A, const Matrix<T>& B, Matrix<T>& res,
                      size_t kc = 0, size_t nc = 0) {
        blocking::serial(detail::simd_block<T>, A, B, res, kc, nc);
    }

    /*
    Cache-friendly unrolled: same 2x4 body, run on packed kc x nc blocks of B.
    */
    template<typename T, size_t MR = 2, size_t UK = 4>
    void unrolled_blocked(const Matrix<T>& A, const Matrix<T>& B, Matrix<T>& res,
                          size_t kc = 0, size_t nc = 0) {
        blocking::serial(detail::unrolled_block<T, MR, UK>, A, B, res, kc, nc);
    }
}
