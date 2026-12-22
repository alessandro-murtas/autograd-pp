#pragma once

#include <cmath>
#include <cstddef>
#include "matrix.hpp"
#include "matmul/optimized.hpp"

// He init: uniform(-1,1) scaled by 1/sqrt(fan_in)
template<std::floating_point T>
Matrix<T> init_weights(size_t in, size_t out) {
    Matrix<T> M = Matrix<T>::random(in, out);
    const T s = T(1) / std::sqrt(T(in));
    T* d = M.data();
    for (size_t i = 0; i < in * out; ++i) d[i] *= s;
    return M;
}

template<std::floating_point T>
Matrix<T> ReLU(const Matrix<T>& A) {
    Matrix<T> B(A.rows(), A.cols());
    const T* d = A.data();
    T* j = B.data();
    const size_t n = A.rows() * A.cols();
    for (size_t i = 0; i < n; ++i)
        j[i] = d[i] < T(0) ? T(0) : d[i];
    return B;
}

template<std::floating_point T>
Matrix<T> ReLU_derivative(const Matrix<T>& A) {
    Matrix<T> B(A.rows(), A.cols());
    const T* d = A.data();
    T* j = B.data();
    const size_t n = A.rows() * A.cols();
    for (size_t i = 0; i < n; ++i)
        j[i] = d[i] < T(0) ? T(0) : T(1);
    return B;
}

template<std::floating_point T>
Matrix<T> rows_of(const Matrix<T>& A, size_t first, size_t count) {
    Matrix<T> rows(count, A.cols());
    const T* a = A.data();
    T* out = rows.data();
    for (size_t i = 0; i < count * A.cols(); ++i){
        out[i] = a[first * A.cols() + i];
    }
    return rows;
}

template<std::floating_point T>
Matrix<T> matmul_product(const Matrix<T>& A, const Matrix<T>& B) {
    Matrix<T> C(A.rows(), B.cols());
    matmul::unrolled(A, B, C);
    return C;
}

template<std::floating_point T>
Matrix<T> transpose(const Matrix<T>& A) {
    Matrix<T> M(A.cols(), A.rows());
    for (size_t r = 0; r < A.rows(); ++r)
        for (size_t c = 0; c < A.cols(); ++c)
            M(c, r) = A(r, c);
    return M;
}

template<std::floating_point T>
Matrix<T> add_bias(const Matrix<T>& A, const Matrix<T>& b) {
    Matrix<T> C(A.rows(), A.cols());
    for (size_t r = 0; r < A.rows(); ++r)
        for (size_t c = 0; c < A.cols(); ++c)
            C(r, c) = A(r, c) + b(0, c);
    return C;
}

template<std::floating_point T>
Matrix<T> sub(const Matrix<T>& A, const Matrix<T>& B) {
    Matrix<T> C(A.rows(), A.cols());
    const size_t n = A.rows() * A.cols();
    const T* a = A.data();
    const T* b = B.data();
    T* c = C.data();
    for (size_t i = 0; i < n; ++i) c[i] = a[i] - b[i];
    return C;
}

template<std::floating_point T>
Matrix<T> scale(T s, const Matrix<T>& A) {
    Matrix<T> C(A.rows(), A.cols());
    const size_t n = A.rows() * A.cols();
    const T* a = A.data();
    T* c = C.data();
    for (size_t i = 0; i < n; ++i) c[i] = s * a[i];
    return C;
}

template<std::floating_point T>
Matrix<T> sum_cols(const Matrix<T>& A) {
    Matrix<T> C(1, A.cols());
    const T* a = A.data();
    T* c = C.data();
    for(size_t j = 0; j < A.cols(); ++j){
        for (size_t i = 0; i < A.rows(); ++i){
            c[j] += a[i * A.cols() + j];
        }
    }
    return C;
}

template<std::floating_point T>
Matrix<T> hadamard(const Matrix<T>& A, const Matrix<T>& B) {
    Matrix<T> C(A.rows(), A.cols());
    const size_t n = A.rows() * A.cols();
    const T* a = A.data();
    const T* b = B.data();
    T* c = C.data();
    for (size_t i = 0; i < n; ++i) c[i] = a[i] * b[i];
    return C;
}

template<std::floating_point T>
void update(Matrix<T>& W, const Matrix<T>& dW, T lr) {
    const size_t n = W.rows() * W.cols();
    T* w = W.data();
    const T* g = dW.data();
    for (size_t i = 0; i < n; ++i)
        w[i] -= lr * g[i];
}

// out = X * W + b, row convention: one sample per row, W is (in x out)
template<std::floating_point T>
class MLP {
public:
    MLP(size_t inputs = 3) { W1 = init_weights<T>(inputs, 64); }

    Matrix<T> W1 = init_weights<T>(3, 64);
    Matrix<T> b1 = Matrix<T>::zeros(1, 64);
    Matrix<T> W2 = init_weights<T>(64, 64);
    Matrix<T> b2 = Matrix<T>::zeros(1, 64);
    Matrix<T> W3 = init_weights<T>(64, 1);
    Matrix<T> b3 = Matrix<T>::zeros(1, 1);

    // stochastic gradient descent, MSE loss
    void train(const Matrix<T>& X, const Matrix<T>& Y, unsigned epochs, T learning_rate, size_t batch_size = 64) {
        for (unsigned e = 0; e < epochs; ++e) {
            for (size_t first = 0; first < X.rows(); first += batch_size) {

                const size_t real_batch_size = std::min(batch_size, X.rows() - first);   // real rows

                auto x = rows_of(X, first, real_batch_size);
                auto y = rows_of(Y, first, real_batch_size);

                // forward
                auto Z1 = add_bias(matmul_product(x, W1), b1);
                auto A1 = ReLU(Z1);
                auto Z2 = add_bias(matmul_product(A1, W2), b2);
                auto A2 = ReLU(Z2);
                auto Z3 = add_bias(matmul_product(A2, W3), b3);
                auto out = Z3;                        // linear output for MSE

                // backward: delta propagation
                auto error  = sub(out, y);                              // (B×1)
                auto delta3 = scale(T(2), error);                       // (B×1)

                auto dW3 = scale(T(1)/T(real_batch_size), matmul_product(transpose(A2), delta3)); // (64×B)(B×1)/B
                auto d2  = hadamard(matmul_product(delta3, transpose(W3)), ReLU_derivative(Z2));   // (B×1)(1×64) = B×64
                auto dW2 = scale(T(1)/T(real_batch_size), matmul_product(transpose(A1), d2));     // (64×B)(B×64)/B
                auto d1  = hadamard(matmul_product(d2, transpose(W2)),  ReLU_derivative(Z1));
                auto dW1 = scale(T(1)/T(real_batch_size), matmul_product(transpose(x), d1));

                // gradient descent update
                update(W3, dW3, learning_rate);
                update(W2, dW2, learning_rate);
                update(W1, dW1, learning_rate);

                b3(0, 0) -= learning_rate * (sum_cols(delta3)(0, 0) / T(real_batch_size)); // b3 is updated with the average delta3
                update(b2, scale(T(1) / T(real_batch_size), sum_cols(d2)), learning_rate);
                update(b1, scale(T(1) / T(real_batch_size), sum_cols(d1)), learning_rate);
            }
        }
    }

    // forward pass on X (rows = samples), returns predictions (n x 1)
    Matrix<T> evaluate(const Matrix<T>& X) const {
        auto Z1 = add_bias(matmul_product(X, W1), b1);
        auto A1 = ReLU(Z1);
        auto Z2 = add_bias(matmul_product(A1, W2), b2);
        auto A2 = ReLU(Z2);
        auto Z3 = add_bias(matmul_product(A2, W3), b3);
        return Z3;                                    // linear output
    }
};