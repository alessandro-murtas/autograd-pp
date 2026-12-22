// Trains the 16-64-64-1 network on a synthetic dataset.
// Usage: ./train [epochs] [learning_rate] [batch_size]   (defaults: 500, 0.05, 64)
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "mlp.hpp"

template<std::floating_point T>
T mse(const MLP<T>& net, const Matrix<T>& X, const Matrix<T>& Y) {
    const auto pred = net.evaluate(X);
    T sum = T(0);
    for (size_t i = 0; i < X.rows(); ++i) {
        const T d = pred(i, 0) - Y(i, 0);
        sum += d * d;
    }
    return sum / T(X.rows());
}

// synthetic target: mixes sines, cosines, products and squares of all 16 inputs
double target(const double* x) {
    return 1.5 * std::sin(2.0 * x[0])
         + std::cos(3.0 * x[1])
         + x[2] * x[3]
         + 0.7 * std::sin(3.0 * x[4])
         + 0.5 * x[5] * x[6] * x[7]
         - 0.4 * std::cos(2.0 * x[8])
         + 0.3 * x[9] * x[10]
         + 0.25 * std::sin(x[11] * x[12])
         - 0.2 * x[13] * x[14] * x[15]
         + 0.15 * x[0] * x[2]
         + 0.05 * x[4] * x[4] * x[9];
}

// synthetic dataset: n rows, 16 features in [-1,1], last column is the target
Matrix<double> synthetic_dataset(size_t n, size_t in) {
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    Matrix<double> data(n, in + 1);
    for (size_t r = 0; r < n; ++r) {
        double x[16];
        for (size_t c = 0; c < in; ++c) {
            x[c] = dist(gen);
            data(r, c) = x[c];
        }
        data(r, in) = target(x);
    }
    return data;
}

template<std::floating_point T>
void run(const Matrix<T>& data, unsigned epochs, T lr, size_t batch_size) {
    const size_t n  = data.rows();
    const size_t in = data.cols() - 1;

    Matrix<T> X(n, in), Y(n, 1);
    for (size_t r = 0; r < n; ++r) {
        for (size_t c = 0; c < in; ++c) X(r, c) = data(r, c);
        Y(r, 0) = data(r, in);
    }

    MLP<T> net(in);
    std::cout << "dataset: " << n << " samples, " << in << " inputs\n"
              << "initial mse: " << mse(net, X, Y) << '\n';

    const unsigned report = std::max(1u, epochs / 10);
    for (unsigned e = 1; e <= epochs; ++e) {
        net.train(X, Y, 1, lr, batch_size);
        if (e % report == 0)
            std::cout << "epoch " << e << "/" << epochs
                      << ": mse = " << mse(net, X, Y) << '\n';
    }

    const auto pred = net.evaluate(X);
    std::cout << "final predictions (first 5 rows):\n";
    for (size_t r = 0; r < 5; ++r)
        std::cout << "  target " << Y(r, 0) << "  pred " << pred(r, 0) << '\n';
}

int main(int argc, char* argv[]) {
    const unsigned epochs = argc > 1 ? std::atoi(argv[1]) : 500;
    const double   lr     = argc > 2 ? std::atof(argv[2]) : 0.05;
    const size_t   batch  = argc > 3 ? std::atoi(argv[3]) : 64;
    run<double>(synthetic_dataset(2000, 16), epochs, lr, batch);
    return 0;
}