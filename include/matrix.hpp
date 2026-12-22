#pragma once

#include <concepts>
#include <cstddef>
#include <vector>

template<std::floating_point T>
class Matrix {
private:
    size_t m_rows, m_cols;
    std::vector<T> m_data;

public:
    Matrix(unsigned rows, unsigned cols) : m_rows{rows}, m_cols{cols}, m_data(rows*cols) { }

    static Matrix<T> random(unsigned rows, unsigned cols);
    static Matrix<T> zeros(unsigned rows, unsigned cols);

    inline size_t cols() const { return m_cols; }
    inline size_t rows() const { return m_rows; }
    inline T* data() { return m_data.data(); }
    const T* data() const {return m_data.data();}


    T  operator() (size_t row, size_t col) const;
    T& operator() (size_t row, size_t col);
};