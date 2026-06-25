#ifndef HERMITIAN_QR_EIGEN
#define HERMITIAN_QR_EIGEN

#include <armadillo>
#include <vector>
#include <complex>
#include <limits>
#include <cmath>
#include <iostream>

namespace heig {

typedef std::ptrdiff_t Index;

// Rewrite conj that keeps the type: std::conj(double) returns std::complex.
inline float  conj_scalar(float  x) { return x; }
inline double conj_scalar(double x) { return x; }
template<typename T>
inline std::complex<T> conj_scalar(const std::complex<T>& x) { return std::conj(x); }

// Result
template<typename MatrixType>
struct Result {
    typedef typename arma::get_pod_type<typename MatrixType::elem_type>::result Real;
    arma::Col<Real> values;    // eigenvalues
    MatrixType      vectors;   // columns are the eigenvectors (let it empty if not needed)
};

// Householder reflector H = I - tau * u u*  with  H x = beta * e1,  u(0) = 1.
// beta is real, which is why a complex Hermitian matrix reduces to a real symmetric tridiagonal matrix (the phases end up in U, not in T).
template<typename Vec, typename Scalar, typename Real>
void make_householder(const Vec& x, arma::Col<Scalar>& u, Scalar& tau, Real& beta) {
    const Index m = x.n_elem;
    u.set_size(m);
    u(0) = Scalar(1);

    const Scalar c0 = x(0);
    Real tail2 = (m > 1) ? std::pow(arma::norm(x.subvec(1, m - 1)), 2) : Real(0);
    const Real tol = std::numeric_limits<Real>::min();

    if (tail2 <= tol && std::imag(c0) * std::imag(c0) <= tol) {
        // Already reduced.
        tau  = Scalar(0);
        beta = std::real(c0);
        if (m > 1) u.subvec(1, m - 1).zeros();
    } else {
        beta = std::sqrt(std::norm(c0) + tail2);   // std::norm = |c0|^2
        if (std::real(c0) >= Real(0)) beta = -beta;    // pick the safe sign
        if (m > 1) u.subvec(1, m - 1) = x.subvec(1, m - 1) / (c0 - beta);
        tau = conj_scalar((beta - c0) / beta);
    }
}

// Reduce Hermitian A to real tridiagonal form.
// If also want eigen vectors, could built U as the accumulated Householder product so that U* A U = T.
template<typename MatrixType, typename Real>
void tridiagonalize(MatrixType& A,
                    arma::Col<Real>& diag,
                    arma::Col<Real>& sub,
                    MatrixType& U,
                    bool want_vectors) {
    typedef typename MatrixType::elem_type Scalar;
    const Index n = A.n_rows;

    std::vector<arma::Col<Scalar>> us;
    std::vector<Scalar>            taus;
    if (want_vectors) { us.resize(n - 1); taus.resize(n - 1); }

    for (Index i = 0; i + 1 < n; ++i) {
        diag(i) = std::real(A(i, i));
        const Index m = n - i - 1;

        arma::Col<Scalar> u; Scalar tau; Real beta;
        make_householder(A.col(i).tail(m), u, tau, beta);
        sub(i) = beta;

        // Symmetric rank-2 update of the trailing block:
        // M <- M - u w* - w u*,  with  w = conj(tau) M u - (|tau|^2 (u*Mu)/2) u
        arma::subview<Scalar> M = A.submat(i + 1, i + 1, n - 1, n - 1);
        arma::Col<Scalar> p = M * u;
        Real gamma = std::real(arma::cdot(u, p));  // u* M u  (real)
        arma::Col<Scalar> w = conj_scalar(tau) * p
                            - (std::norm(tau) * gamma / Real(2)) * u;
        arma::Mat<Scalar> uw = u * w.t();    // u w*
        M -= uw + uw.t();   // + w u*

        if (want_vectors) { us[i] = u; taus[i] = tau; }
    }
    diag(n - 1) = std::real(A(n - 1, n - 1));

    if (want_vectors) {
        U = arma::eye<MatrixType>(n, n);
        for (Index i = n - 2; i >= 0; --i) {
            if (taus[i] == Scalar(0)) continue;
            arma::subview<Scalar> blk = U.rows(i + 1, n - 1);
            arma::Row<Scalar> tmp = us[i].t() * blk;
            blk -= conj_scalar(taus[i]) * us[i] * tmp; 
        }
    }
}


// Givens rotation
template<typename Real>
inline void make_givens(Real a, Real b, Real& c, Real& s) {
    if (b == Real(0)) {
        c = (a < Real(0)) ? Real(-1) : Real(1);
        s = Real(0);
    } else if (a == Real(0)) {
        c = Real(0);
        s = (b < Real(0)) ? Real(1) : Real(-1);
    } else if (std::abs(a) > std::abs(b)) {
        Real t = b / a, u = std::sqrt(Real(1) + t * t);
        if (a < Real(0)) u = -u;
        c = Real(1) / u;  s = -t * c;
    } else {
        Real t = a / b, u = std::sqrt(Real(1) + t * t);
        if (b < Real(0)) u = -u;
        s = -Real(1) / u; c = -t * s;
    }
}

// Right-multiply U by a Givens rotation acting on columns p, q
template<typename MatrixType, typename Real>
inline void apply_givens_right(MatrixType& U, Index p, Index q, Real c, Real s) {
    typedef typename MatrixType::elem_type Scalar;
    arma::Col<Scalar> cp = U.col(p);
    U.col(p) = c * cp - s * U.col(q);
    U.col(q) = s * cp + c * U.col(q);
}

// One implicit symmetric QR step with Wilkinson shift on the block [start, end].
template<typename MatrixType, typename Real>
void qr_step(arma::Col<Real>& diag, arma::Col<Real>& sub,
             Index start, Index end, MatrixType* U) {
    Real td = (diag(end - 1) - diag(end)) * Real(0.5);
    Real e  = sub(end - 1);
    Real mu = diag(end);
    if (td == Real(0)) {
        mu -= std::abs(e);
    } else if (e != Real(0)) {
        Real h = std::hypot(td, e);
        mu -= e * e / (td + (td > Real(0) ? h : -h));    // not use  d - sqrt(d^2+e^2) here to ensure numerical stability
    }

    Real x = diag(start) - mu;
    Real z = sub(start);
    for (Index k = start; k < end && z != Real(0); ++k) {
        Real c, s;
        make_givens(x, z, c, s);

        Real sdk  = s * diag(k)   + c * sub(k);
        Real dkp1 = s * sub(k)    + c * diag(k + 1);
        diag(k)     = c * (c * diag(k) - s * sub(k))
                    - s * (c * sub(k) - s * diag(k + 1));
        diag(k + 1) = s * sdk + c * dkp1;
        sub(k)      = c * sdk - s * dkp1;
        if (k > start) sub(k - 1) = c * sub(k - 1) - s * z;

        x = sub(k);   // chase the bulge
        if (k < end - 1) {
            z = -s * sub(k + 1);
            sub(k + 1) = c * sub(k + 1);
        }
        if (U) apply_givens_right(*U, k, k + 1, c, s);
    }
}

// QR iteration over the whole tridiagonal matrix, with deflation.
template<typename MatrixType, typename Real>
void eigen_tridiag(arma::Col<Real>& diag, arma::Col<Real>& sub,
                   MatrixType* U, Index max_sweeps = 30) {
    const Index n = diag.n_elem;
    const Real eps = std::numeric_limits<Real>::epsilon();
    Index end = n - 1, iter = 0;

    while (end > 0) {
        for (Index i = 0; i < end; ++i)  // set negligible number to exact zero
            if (std::abs(sub(i)) <= eps * (std::abs(diag(i)) + std::abs(diag(i + 1))))
                sub(i) = Real(0);

        while (end > 0 && sub(end - 1) == Real(0)) --end;  // shrink converged tail
        if (end == 0) break;
        Index start = end - 1;
        while (start > 0 && sub(start - 1) != Real(0)) --start;

        qr_step(diag, sub, start, end, U);

        if (++iter > max_sweeps * n) {
            std::cerr << "Warning: QR iteration did not converge\n";
            break;
        }
    }
}


template<typename MatrixType>
Result<MatrixType> solve(const MatrixType& A, bool want_vectors = true) {
    typedef typename MatrixType::elem_type Scalar;
    typedef typename arma::get_pod_type<Scalar>::result Real;

    const Index n = A.n_rows;
    Result<MatrixType> out;
    out.values.set_size(n);

    if (n == 1) {
        out.values(0) = std::real(A(0, 0));
        if (want_vectors) out.vectors = arma::ones<MatrixType>(1, 1);
        return out;
    }

    // Scale to avoid overflow or underflow, undo it on the eigenvalues at the end.
    MatrixType M = A;
    Real scale = arma::abs(M).max();
    if (scale == Real(0)) scale = Real(1);
    M /= scale;

    arma::Col<Real> diag(n), sub(n - 1);
    MatrixType U;
    tridiagonalize(M, diag, sub, U, want_vectors);
    eigen_tridiag(diag, sub, want_vectors ? &U : static_cast<MatrixType*>(nullptr));
    diag *= scale;

    // Sort ascending and reorder the eigenvectors to match the eigenvalues.
    arma::uvec order = arma::sort_index(diag);
    out.values = diag(order);
    if (want_vectors) out.vectors = U.cols(order);
    return out;
}

}

#endif