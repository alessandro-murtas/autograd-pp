#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <random>

#include "mlp.hpp"

namespace {

// Utility function to compute mean square error
template<typename T>
T compute_mse(const MLP<T>& net, const Matrix<T>& X, const Matrix<T>& Y) {
    const auto pred = net.evaluate(X);
    T sum = T(0);
    for (size_t i = 0; i < X.rows(); ++i) {
        const T d = pred(i, 0) - Y(i, 0);
        sum += d * d;
    }
    return sum / T(X.rows());
}

} // namespace

TEMPLATE_TEST_CASE("MLP activation and matrix helpers", "[mlp]", double, float) {
    SECTION("ReLU and ReLU_derivative") {
        Matrix<TestType> A(1, 4);
        A(0, 0) = TestType(-2.5);
        A(0, 1) = TestType(0.0);
        A(0, 2) = TestType(1.5);
        A(0, 3) = TestType(-0.1);

        auto r = ReLU(A);
        CHECK(r(0, 0) == TestType(0));
        CHECK(r(0, 1) == TestType(0));
        CHECK(r(0, 2) == TestType(1.5));
        CHECK(r(0, 3) == TestType(0));

        auto d = ReLU_derivative(A);
        CHECK(d(0, 0) == TestType(0));
        CHECK(d(0, 1) == TestType(1));
        CHECK(d(0, 2) == TestType(1));
        CHECK(d(0, 3) == TestType(0));
    }

    SECTION("transpose, add_bias, sum_cols, rows_of") {
        Matrix<TestType> A(2, 3);
        A(0, 0) = 1; A(0, 1) = 2; A(0, 2) = 3;
        A(1, 0) = 4; A(1, 1) = 5; A(1, 2) = 6;

        auto At = transpose(A);
        REQUIRE(At.rows() == 3);
        REQUIRE(At.cols() == 2);
        CHECK(At(0, 1) == TestType(4));
        CHECK(At(2, 0) == TestType(3));

        Matrix<TestType> b(1, 3);
        b(0, 0) = 10; b(0, 1) = 20; b(0, 2) = 30;
        auto Ab = add_bias(A, b);
        CHECK(Ab(0, 0) == TestType(11));
        CHECK(Ab(1, 2) == TestType(36));

        auto s = sum_cols(A);
        REQUIRE(s.rows() == 1);
        REQUIRE(s.cols() == 3);
        CHECK(s(0, 0) == TestType(5));
        CHECK(s(0, 1) == TestType(7));
        CHECK(s(0, 2) == TestType(9));

        auto row1 = rows_of(A, 1, 1);
        REQUIRE(row1.rows() == 1);
        REQUIRE(row1.cols() == 3);
        CHECK(row1(0, 0) == TestType(4));
        CHECK(row1(0, 2) == TestType(6));
    }

    SECTION("sub, scale, hadamard, update") {
        Matrix<TestType> A(1, 2), B(1, 2);
        A(0, 0) = 3; A(0, 1) = 4;
        B(0, 0) = 1; B(0, 1) = 2;

        auto d = sub(A, B);
        CHECK(d(0, 0) == TestType(2));
        CHECK(d(0, 1) == TestType(2));

        auto sc = scale(TestType(2), A);
        CHECK(sc(0, 0) == TestType(6));
        CHECK(sc(0, 1) == TestType(8));

        auto h = hadamard(A, B);
        CHECK(h(0, 0) == TestType(3));
        CHECK(h(0, 1) == TestType(8));

        update(A, B, TestType(0.5));
        CHECK(std::abs(A(0, 0) - TestType(2.5)) < TestType(1e-6));
        CHECK(std::abs(A(0, 1) - TestType(3.0)) < TestType(1e-6));
    }
}

TEMPLATE_TEST_CASE("MLP evaluate returns expected shape and finite values", "[mlp]", double, float) {
    MLP<TestType> net(4);
    auto X = Matrix<TestType>::random(10, 4);

    auto pred = net.evaluate(X);
    REQUIRE(pred.rows() == 10);
    REQUIRE(pred.cols() == 1);

    for (size_t i = 0; i < pred.rows(); ++i) {
        CHECK(std::isfinite(pred(i, 0)));
    }
}
