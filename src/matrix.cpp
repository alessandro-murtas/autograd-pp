#include "matrix.hpp"
#include <random>
#include <stdexcept>

template<std::floating_point T>
Matrix<T> Matrix<T>::random(unsigned rows, unsigned cols) {
    Matrix<T> A(rows, cols);

    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::uniform_real_distribution<T> dist(-1.0, 1.0);

    for (size_t r = 0; r < A.rows(); r++) {
        for (size_t c = 0; c < A.cols(); c++) {
            A(r, c) = dist(gen);
        }
    }

    return A;
}

template<std::floating_point T>
Matrix<T> Matrix<T>::zeros(unsigned rows, unsigned cols) {
    Matrix<T> A(rows, cols);

    return A;
}

template<std::floating_point T>
T Matrix<T>::operator() (size_t row, size_t col) const {
    if (row >= m_rows || col >= m_cols) {
        throw std::out_of_range("Out of bound access");
    }

    return m_data[row * m_cols + col];
}

template<std::floating_point T>
T& Matrix<T>::operator() (size_t row, size_t col) {
    if (row >= m_rows || col >= m_cols) {
        throw std::out_of_range("Out of bound access");
    }

    return m_data[row * m_cols + col];
}

template class Matrix<double>;
template class Matrix<float>;