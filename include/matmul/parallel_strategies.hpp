#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>
#include <omp.h>
#include "matrix.hpp"

namespace matmul::parallel::detail {

    // number of blocks of length block_size needed to cover length (both must be > 0)
    inline size_t block_count(size_t length, size_t block_size) {
        return 1 + (length - 1) / block_size;
    }

    /*
    Cuts src in blocks of height x width (smaller on the last row and column of blocks)
    and copies each one into its own matrix: blocks[x] is the block in row x / across,
    column x % across. Called inside a parallel region, the loop is split among the
    threads and there is no barrier at the end.
    */
    template<typename T>
    void pack_blocks(const Matrix<T>& src, size_t height, size_t width, std::vector<Matrix<T>>& blocks) {

        const size_t across = block_count(src.cols(), width);

        #pragma omp for schedule(static) nowait
        for (size_t x = 0; x < blocks.size(); ++x) {

            const size_t row = (x / across) * height;
            const size_t col = (x % across) * width;

            Matrix<T> block(std::min(height, src.rows() - row), std::min(width, src.cols() - col));

            for (size_t r = 0; r < block.rows(); ++r) {
                std::copy_n(src.data() + (row + r) * src.cols() + col, block.cols(),
                            block.data() + r * block.cols());
            }

            blocks[x] = std::move(block);
        }
    }

    /*
    Each thread copies a contiguous block of rows of A, runs the kernel on it
    and copies the result back into its rows of res
    */
    template<typename T, typename Kernel>
    void by_rows(Kernel& kernel, const Matrix<T>& A, const Matrix<T>& B, Matrix<T>& res) {

        const size_t M = A.rows();
        const size_t K = A.cols();
        const size_t N = B.cols();

        #pragma omp parallel
        {
            const size_t thread = omp_get_thread_num();
            const size_t count = omp_get_num_threads();

            const size_t first = M * thread / count;
            const size_t rows = M * (thread + 1) / count - first;

            if (rows > 0) {

                Matrix<T> a(rows, K);
                Matrix<T> c(rows, N);

                std::copy_n(A.data() + first * K, rows * K, a.data());
                kernel(a, B, c);
                std::copy_n(c.data(), rows * N, res.data() + first * N);
            }
        }
    }

    /*
    res is cut in bm x bn tiles. Each tile is the sum over the k-blocks of
    kernel(block of A, block of B): with the default sizes a block of B (128 x 64)
    stays in cache while the kernel reuses it on all the rows of the tile,
    instead of reading the whole B from RAM for every row.
    The blocks are copied once, then the threads take the tiles one at a time
    (dynamic) so a thread that finishes early takes more of them and none sits idle
    */
    template<typename T, typename Kernel>
    void by_tiles(Kernel& kernel, const Matrix<T>& A, const Matrix<T>& B, Matrix<T>& res,
                  size_t bm, size_t bn, size_t bk) {

        const size_t ni = block_count(A.rows(), bm);
        const size_t nj = block_count(B.cols(), bn);
        const size_t nk = block_count(A.cols(), bk);

        // a_blocks[i * nk + k] is block (i, k) of A, b_blocks[k * nj + j] is block (k, j) of B
        std::vector<Matrix<T>> a_blocks(ni * nk, Matrix<T>(0, 0));
        std::vector<Matrix<T>> b_blocks(nk * nj, Matrix<T>(0, 0));

        #pragma omp parallel
        {
            pack_blocks(A, bm, bk, a_blocks);
            pack_blocks(B, bk, bn, b_blocks);

            // every block must be ready before any thread starts on the tiles
            #pragma omp barrier

            // each tile is computed by one thread only: no race on res
            #pragma omp for collapse(2) schedule(dynamic)
            for (size_t i = 0; i < ni; ++i) {
                for (size_t j = 0; j < nj; ++j) {

                    const size_t rows = a_blocks[i * nk].rows();
                    const size_t cols = b_blocks[j].cols();

                    Matrix<T> tile(rows, cols);
                    Matrix<T> part(rows, cols);

                    kernel(a_blocks[i * nk], b_blocks[j], tile);

                    // the kernel overwrites its result, so the other k-blocks go through part
                    for (size_t k = 1; k < nk; ++k) {

                        kernel(a_blocks[i * nk + k], b_blocks[k * nj + j], part);

                        for (size_t e = 0; e < rows * cols; ++e) {
                            tile.data()[e] += part.data()[e];
                        }
                    }

                    for (size_t r = 0; r < rows; ++r) {
                        std::copy_n(tile.data() + r * cols, cols,
                                    res.data() + (i * bm + r) * res.cols() + j * bn);
                    }
                }
            }
        }
    }
}
