#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "matmul/naive.hpp"
#include "matmul/optimized.hpp"
#include "matmul/parallel.hpp"

namespace {

template<typename T>
void check_close(const Matrix<T>& actual, const Matrix<T>& expected, size_t k_dim) {
    REQUIRE(actual.rows() == expected.rows());
    REQUIRE(actual.cols() == expected.cols());

    const T tol = T(16) * T(std::max<size_t>(1, k_dim)) * std::numeric_limits<T>::epsilon();
    for (size_t i = 0; i < actual.rows(); ++i) {
        for (size_t j = 0; j < actual.cols(); ++j) {
            const T a = actual(i, j);
            const T e = expected(i, j);
            REQUIRE(std::isfinite(a));
            CHECK(std::abs(a - e) <= tol * std::max(T(1), std::abs(e)));
        }
    }
}

template<typename T>
void fill_nan(Matrix<T>& m) {
    std::fill_n(m.data(), m.rows() * m.cols(), std::numeric_limits<T>::quiet_NaN());
}

} // namespace

TEMPLATE_TEST_CASE("Naive matmul works correctly", "[matmul]", double, float) {
    auto [arows, acols, bcols] = GENERATE(table<std::size_t, std::size_t, std::size_t>({
        {1, 1, 1},
        {3, 5, 7},
        {5, 3, 2}
    }));

    auto a   = Matrix<TestType>::random(arows, acols);
    auto b   = Matrix<TestType>::random(acols, bcols);
    auto res = Matrix<TestType>::zeros(arows, bcols);
    fill_nan(res);

    matmul::naive(a, b, res);

    auto ref = Matrix<TestType>::zeros(arows, bcols);
    for (size_t i = 0; i < arows; ++i) {
        for (size_t j = 0; j < bcols; ++j) {
            TestType sum{};
            for (size_t k = 0; k < acols; ++k) {
                sum += a(i, k) * b(k, j);
            }
            ref(i, j) = sum;
        }
    }

    check_close(res, ref, acols);
}

TEMPLATE_TEST_CASE("Optimized and parallel matmul match naive", "[matmul]", double, float) {
    // Includes non-multiples of MR/UK and a >64^3 case to trigger parallel branches
    auto [m, k, n] = GENERATE(table<std::size_t, std::size_t, std::size_t>({
        {1, 1, 1},
        {5, 7, 3},
        {13, 17, 11},
        {70, 70, 70}
    }));

    const auto A = Matrix<TestType>::random(m, k);
    const auto B = Matrix<TestType>::random(k, n);

    auto ref = Matrix<TestType>::zeros(m, n);
    matmul::naive(A, B, ref);

    auto res = Matrix<TestType>::zeros(m, n);

    SECTION("SIMD") {
        fill_nan(res);
        matmul::SIMD(A, B, res);
        check_close(res, ref, k);
    }
    SECTION("unrolled") {
        fill_nan(res);
        matmul::unrolled(A, B, res);
        check_close(res, ref, k);
    }
    SECTION("SIMD_blocked") {
        fill_nan(res);
        matmul::SIMD_blocked(A, B, res);
        check_close(res, ref, k);
    }
    SECTION("unrolled_blocked") {
        fill_nan(res);
        matmul::unrolled_blocked(A, B, res);
        check_close(res, ref, k);
    }
    SECTION("parallel SIMD") {
        fill_nan(res);
        matmul::parallel::mult(matmul::SIMD<TestType>, A, B, res);
        check_close(res, ref, k);
    }
    SECTION("parallel unrolled") {
        fill_nan(res);
        matmul::parallel::mult(matmul::unrolled<TestType>, A, B, res);
        check_close(res, ref, k);
    }
    SECTION("parallel SIMD_blocked") {
        fill_nan(res);
        matmul::parallel::mult_blocked(matmul::detail::simd_block<TestType>, A, B, res);
        check_close(res, ref, k);
    }
    SECTION("parallel unrolled_blocked") {
        fill_nan(res);
        matmul::parallel::mult_blocked(matmul::detail::unrolled_block<TestType>, A, B, res);
        check_close(res, ref, k);
    }
}

TEST_CASE("Matmul throws on invalid dimensions", "[matmul]") {
    auto A = Matrix<double>::zeros(3, 4);
    auto B = Matrix<double>::zeros(5, 2);
    auto C = Matrix<double>::zeros(3, 2);

    CHECK_THROWS_AS(matmul::naive(A, B, C), std::invalid_argument);
    CHECK_THROWS_AS(matmul::SIMD(A, B, C), std::invalid_argument);
    CHECK_THROWS_AS(matmul::unrolled(A, B, C), std::invalid_argument);
    CHECK_THROWS_AS(matmul::SIMD_blocked(A, B, C), std::invalid_argument);
    CHECK_THROWS_AS(matmul::parallel::mult(matmul::SIMD<double>, A, B, C), std::invalid_argument);
    CHECK_THROWS_AS(matmul::parallel::mult_blocked(matmul::detail::simd_block<double>, A, B, C), std::invalid_argument);

    auto B_ok = Matrix<double>::zeros(4, 2);
    auto C_bad = Matrix<double>::zeros(2, 2);
    CHECK_THROWS_AS(matmul::parallel::mult(matmul::SIMD<double>, A, B_ok, C_bad), std::invalid_argument);
    CHECK_THROWS_AS(matmul::parallel::mult_blocked(matmul::detail::simd_block<double>, A, B_ok, C_bad), std::invalid_argument);
}
