// g++ -O2 -std=c++17 test.cpp -o test -larmadillo

// First generates random Hermitian matrices with known eigenvalues, then test

#include <armadillo>
#include <iostream>
#include <iomanip>
#include <cstdio>
#include <string>
#include <vector>
#include "Hermitian_QR.h"

using arma::cx_mat;
using arma::cx_double;

// Build a Hermitian matrix with the given eigenvalues
cx_mat random_hermitian(const arma::vec& lambda) {
    const arma::uword n = lambda.n_elem;
    cx_mat G = arma::randn<cx_mat>(n, n);
    cx_mat Q, R;
    arma::qr(Q, R, G);   // Q here is unitary
    cx_mat D(n, n, arma::fill::zeros);
    D.diag() = arma::conv_to<arma::cx_vec>::from(lambda);
    return Q * D * Q.t();
}

// max_i |lambda_exact_i - lambda_computed_i|, both sorted ascending.
double eigenvalue_error(const arma::vec& expected, const arma::vec& computed) {
    return arma::abs(arma::sort(expected) - arma::sort(computed)).max();
}

// ||A - V diag(values) V*||_inf  (small if (V, values) is a real decomposition).
double residual(const cx_mat& A, const arma::vec& values, const cx_mat& V) {
    cx_mat D(A.n_rows, A.n_cols, arma::fill::zeros);
    D.diag() = arma::conv_to<arma::cx_vec>::from(values);
    return arma::norm(A - V * D * V.t(), "inf");
}

struct Row {
    arma::uword n;
    double val_mine, val_arma;   // eigenvalue error vs exact
    double vec_mine, vec_arma;   // eigenvector residual
    double t_mine, t_arma;   // time it costs
};

Row run(arma::uword n) {
    arma::vec lambda = arma::randn<arma::vec>(n);
    cx_mat A = random_hermitian(lambda);

    arma::wall_clock timer;
    arma::vec arma_val; cx_mat arma_vec;
    timer.tic();
    arma::eig_sym(arma_val, arma_vec, A);
    double t_arma = timer.toc();

    timer.tic();
    auto r = heig::solve(A);
    double t_mine = timer.toc();

    return { n,
             eigenvalue_error(lambda, r.values), eigenvalue_error(lambda, arma_val),
             residual(A, r.values, r.vectors),   residual(A, arma_val, arma_vec),
             t_mine, t_arma };
}

void print_table(const std::vector<Row>& rows) {
    auto rule = [] { std::cout << std::string(76, '-') << "\n"; };

    rule();
    std::cout << std::left << std::setw(8) << "n"
              << std::right
              << std::setw(18) << "eigval error"
              << std::setw(18) << "eigvec residual"
              << std::setw(17) << "time (s)" << "\n";
    std::cout << std::left << std::setw(8) << ""
              << std::right
              << std::setw(18) << "ours / arma"
              << std::setw(18) << "ours / arma"
              << std::setw(17) << "ours / arma" << "\n";
    rule();

    for (const auto& r : rows) {
        char val[32], vec[32], tim[32];
        std::snprintf(val, sizeof val, "%.1e / %.1e", r.val_mine, r.val_arma);
        std::snprintf(vec, sizeof vec, "%.1e / %.1e", r.vec_mine, r.vec_arma);
        std::snprintf(tim, sizeof tim, "%.3f / %.3f", r.t_mine, r.t_arma);
        std::cout << std::left << std::setw(8) << r.n
                  << std::right
                  << std::setw(18) << val
                  << std::setw(18) << vec
                  << std::setw(17) << tim << "\n";
    }
    rule();
}

int main() {
    arma::arma_rng::set_seed_random();
    std::vector<Row> rows;
    for (arma::uword n : {10u, 100u, 300u}) rows.push_back(run(n));
    print_table(rows);
    return 0;
}