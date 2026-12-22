#pragma once

#include <stdexcept>
#include "matrix.hpp"

namespace matmul{
    template<typename T>
    void naive(const Matrix<T>& A, const Matrix<T>& B, Matrix<T>& res) {
        if (A.cols() != B.rows()) throw std::invalid_argument("A.cols != B.rows");
        
        for(size_t i = 0; i < A.rows(); ++i){
            for(size_t j = 0; j < B.cols(); ++j){
                T sum{};

                for(size_t k = 0; k < A.cols(); ++k){
                    sum += A(i, k) * B(k, j);
                }

                res(i, j) = sum;
            }
        }
    }
}
