# Hermitian QR Eigensolver

A small eigensolver for Hermitian (and real symmetric) matrices by using Armadillo. It computes all eigenvalues and eigenvectors via Householder tridiagonalization followed by an implicit QR iteration with Wilkinson shift and deflation.

## Method

For a Hermitian matrix `A`, the solver reformulates the problem as the eigendecomposition
`A = Z Λ Z*`, where `Λ` is diagonal and `Z` is unitary, in three steps:

1. **Tridiagonalization.** Reduce `A` to a real symmetric tridiagonal matrix `T` with
   Householder reflectors, `U* A U = T`. The reflectors are built so that the resulting
   subdiagonal is real, so a complex Hermitian matrix reduces directly to a *real*
   tridiagonal one — the phases are absorbed into `U` rather than handled in a separate
   step.
2. **QR iteration.** Diagonalize `T` with the symmetric QR step using an implicit
   Wilkinson shift, `Qᵀ T Q = Λ`. The shift is written in a cancellation-free form for
   numerical stability.
3. **Deflation.** Each QR step runs only on the largest unreduced block. A subdiagonal
   entry is treated as zero once `|hᵢ,ᵢ₋₁| ≤ ε(|hᵢᵢ| + |hᵢ₋₁,ᵢ₋₁|)`.

Eigenvectors are obtained as `Z = U Q`. The matrix is scaled before the iteration and
the eigenvalues rescaled afterwards to avoid overflow.

## Build

```bash
g++ -O2 -std=c++17 test.cpp -o test -larmadillo
./test
```

## Usage

The solver is a single header. Include it and call `heig::solve`:

```cpp
#include "Hermitian_ev.h"

arma::cx_mat A = /* some Hermitian matrix */;

auto r = heig::solve(A);     // eigenvalues + eigenvectors
r.values;                    // arma::vec, ascending
r.vectors;                   // arma::cx_mat, columns are eigenvectors

auto e = heig::solve(A, false);   // eigenvalues only
```

It works for `arma::mat` and `arma::cx_mat` in both single and double precision.

## Accuracy and performance

`test.cpp` builds random Hermitian matrices with known eigenvalues and compares against
Armadillo's `eig_sym`. Two metrics are reported:

- **eigval error** — `max |λ_exact − λ_computed|` against the known spectrum
- **eigvec residual** — `‖A − VΛV*‖∞`, checking the decomposition is self-consistent

Results:

| n   | eigval err (ours / arma) | eigvec resid (ours / arma) | time s (ours / arma) |
|-----|--------------------------|----------------------------|----------------------|
| 10  | 1.8e-15 / 6.7e-16        | 1.0e-14 / 4.9e-15          | 0.000 / 0.001        |
| 100 | 3.4e-14 / 2.4e-15        | 1.6e-13 / 2.8e-14          | 0.011 / 0.004        |
| 300 | 1.2e-13 / 4.0e-15        | 6.5e-13 / 6.2e-14          | 0.224 / 0.034        |


## Files

```
HermitianEigenSolver.h   the solver
test.cpp                 accuracy/performance test against Armadillo
```