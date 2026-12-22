#include <catch2/catch_template_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "matrix.hpp"

TEMPLATE_TEST_CASE("Zeroed matrix is initialized correctly", "[matrix]", double, float) {
    auto [rows, cols] = GENERATE(table<std::size_t, std::size_t>({
        {1, 1},
        {3, 5},
        {5, 3}
    }));
    
    auto m = Matrix<TestType>::zeros(rows, cols);

    REQUIRE(m.rows() == rows);
    REQUIRE(m.cols() == cols);

    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) {
            CHECK(m(i, j) == TestType{0});
        }
    }
}
