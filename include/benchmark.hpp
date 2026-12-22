#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include "matrix.hpp"

namespace benchmark{
    //timing a function, template is not necessary here
    template<typename T>
    double time(T func, unsigned reps = 50) {
        using std::chrono::steady_clock;
        using std::chrono::duration;

        //five calls for warmup:
        for(unsigned i = 0; i < 5; ++i) func();

        //keeping the best time instead of the mean: the slow runs are just the OS getting in the way
        double best = std::numeric_limits<double>::infinity();

        for(unsigned i = 0; i < reps; ++i){

            auto t1 = steady_clock::now();
            func();
            auto t2 = steady_clock::now();
            duration<double, std::milli> ms_double = t2 - t1;
            best = std::min(best, ms_double.count());
        }

        return best;
    }

    //benchmarking a custom function vs OBLAS solution, also gives time and speedup
    //control_ms is the OBLAS time measured once in main, so every check compares against the same number
    template<typename T, typename Custom>
    void check(Custom custom, Matrix<T>& custom_res, double control_ms, const Matrix<T>& control_res, double tol, unsigned reps = 50) {
        //all the versions write into the same res, so we fill it with NaN first:
        //if a function forgets to write some element, the NaN stays there and the check below fails
        std::fill_n(custom_res.data(), custom_res.rows() * custom_res.cols(), std::numeric_limits<T>::quiet_NaN());

        const double custom_ms = time(custom, reps);

        bool matches = true;

        //to optimize the loop performance, we check matches in the condition so that when the
        //break leaves the j loop, this stops the i loop too
        for (std::size_t i = 0; matches && i < custom_res.rows(); ++i) {
            for (std::size_t j = 0; j < custom_res.cols(); ++j) {
                const T actual = custom_res(i, j);
                const T expected = control_res(i, j);

                //tolerance is relative for big values and absolute with values near zero (max with 1):
                //different loop orders sum in a different order, so the rounding is never exactly the same
                if (!std::isfinite(actual) || !std::isfinite(expected) ||
                    std::abs(actual - expected) > tol * std::max(T(1), std::abs(expected))) {
                    matches = false;
                    break;
                }
            }
        }

        std::cout << std::setprecision(3);
        std::cout << "Custom: " << custom_ms << " ms" << std::endl
                << "Control: " << control_ms << " ms" << std::endl;

        if (matches && custom_ms > 0.0) {
            std::cout << "Speedup: " << control_ms / custom_ms << "x\n";
        } else {
            std::cout << "Speedup: function gives wrong output" << std::endl;
        }
    }
}
