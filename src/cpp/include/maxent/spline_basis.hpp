/*
Copyright (c) 2026 Maxent Contributors

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/

#ifndef MAXENT_SPLINE_BASIS_HPP
#define MAXENT_SPLINE_BASIS_HPP

// =============================================================================
// B-spline basis (Cox–de Boor) and I-spline basis (Ramsay 1988) for monotone
// features.
//
// I-splines of degree d: cumulative sums (from the right) of B-splines of
// order d+2 (degree d+1) on a knot vector extended by d+1 repeated boundary
// knots on each side.  We drop the constant first I-spline so each basis
// function rises from 0 at vmin to 1 at vmax; count = K + d for K interior
// knots and degree d.
// =============================================================================

#include <vector>
#include <cstddef>

#include <Eigen/Dense>
#include <Eigen/QR>

namespace maxent {

/// B-spline basis on an arbitrary (nondecreasing) knot vector.
/// Order m means polynomial degree m-1.  Knot multiplicity m at each
/// endpoint gives the standard open knot vector.
struct BSplineBasis {
    std::vector<double> knots;   ///< full knot vector (length = nbasis + order)
    int                 order;   ///< B-spline order (degree + 1)

    /// Build with `order`-fold boundary knots at [vmin, vmax] and the given
    /// interior knots (sorted).
    static BSplineBasis make(int order, double vmin, double vmax,
                             const std::vector<double>& interior) {
        BSplineBasis b;
        b.order = order;
        b.knots.reserve(interior.size() + 2 * order);
        for (int i = 0; i < order; ++i) b.knots.push_back(vmin);
        for (double t : interior) b.knots.push_back(t);
        for (int i = 0; i < order; ++i) b.knots.push_back(vmax);
        return b;
    }

    int nbasis() const {
        return static_cast<int>(knots.size()) - order;
    }

    /// Evaluate all basis functions at x (x is clamped into [t_0, t_last]).
    /// Right-endpoint rule: x == vmax belongs to the last basis function.
    /// (Piegl's Cox–de Boor "basis-funs".)
    void eval(double x, double* out) const {
        const int m = order, nb = nbasis();
        const double lo = knots.front(), hi = knots.back();
        if (x <= lo) x = lo;
        if (x >= hi) x = hi;
        // knot span index i in [m-1, nb-1] with knots[i] <= x < knots[i+1]
        int i = m - 1;
        while (i < nb - 1 && knots[i + 1] <= x) ++i;
        if (x == hi)
            while (knots[i] == hi) --i;   // right end: last nonzero span
        // Piegl & Tiller, Algorithm A2.2 (Cox–de Boor, left/right form).
        std::vector<double> N(static_cast<std::size_t>(m), 0.0),
                            L(static_cast<std::size_t>(m + 1)),
                            R(static_cast<std::size_t>(m + 1));
        N[0] = 1.0;
        for (int j = 1; j < m; ++j) {
            L[j] = x - knots[i + 1 - j];
            R[j] = knots[i + j] - x;
            double saved = 0.0;
            for (int r = 0; r < j; ++r) {
                const double den = R[r + 1] + L[j - r];
                const double tmp = den > 0.0 ? N[r] / den : 0.0;
                N[r] = saved + R[r + 1] * tmp;
                saved = L[j - r] * tmp;
            }
            N[j] = saved;
        }
        for (int j = 0; j < nb; ++j) out[j] = 0.0;
        for (int j = 0; j < m; ++j) {
            const int b = i - m + 1 + j;
            if (b >= 0 && b < nb) out[b] = N[j];
        }
    }

    /// Evaluate a single basis function (fills the full basis once).
    double eval_one(double x, int j) const {
        std::vector<double> B(static_cast<std::size_t>(nbasis()));
        eval(x, B.data());
        return B[j];
    }

    /// Evaluate B-splines of a lower order on the same knot vector
    /// (used for derivatives).  nbasis_ord = nknots - ord.
    void eval_order(double x, int ord, double* out) const {
        const int nb = static_cast<int>(knots.size()) - ord;
        const double lo = knots.front(), hi = knots.back();
        if (x <= lo) x = lo;
        if (x >= hi) x = hi;
        int i = ord - 1;
        while (i < nb - 1 && knots[i + 1] <= x) ++i;
        if (x == hi)
            while (knots[i] == hi) --i;   // right end: last nonzero span
        std::vector<double> N(static_cast<std::size_t>(ord), 0.0),
                            L(static_cast<std::size_t>(ord + 1)),
                            R(static_cast<std::size_t>(ord + 1));
        N[0] = 1.0;
        for (int j = 1; j < ord; ++j) {
            L[j] = x - knots[i + 1 - j];
            R[j] = knots[i + j] - x;
            double saved = 0.0;
            for (int r = 0; r < j; ++r) {
                const double den = R[r + 1] + L[j - r];
                const double tmp = den > 0.0 ? N[r] / den : 0.0;
                N[r] = saved + R[r + 1] * tmp;
                saved = L[j - r] * tmp;
            }
            N[j] = saved;
        }
        for (int j = 0; j < nb; ++j) out[j] = 0.0;
        for (int j = 0; j < ord; ++j) {
            const int b = i - ord + 1 + j;
            if (b >= 0 && b < nb) out[b] = N[j];
        }
    }

    /// Second derivative of every basis function at x.
    /// B''_{i,m} = (m-1)/(t_{i+m-1}-t_i) * B'_{i,m-1}
    ///           - (m-1)/(t_{i+m}-t_{i+1}) * B'_{i+1,m-1}
    ///           with B'_{j,m-1} = (m-2)/(t_{j+m-2}-t_j) * B_{j,m-2}
    ///                           - (m-2)/(t_{j+m-1}-t_{j+1}) * B_{j+1,m-2}.
    void eval2(double x, double* out) const {
        const int m = order;
        const int nb1 = static_cast<int>(knots.size()) - (m - 1);
        const int nb2 = static_cast<int>(knots.size()) - (m - 2);
        std::vector<double> B2(static_cast<std::size_t>(nb2));
        eval_order(x, m - 2, B2.data());
        std::vector<double> D1(static_cast<std::size_t>(nb1), 0.0);
        for (int j = 0; j < nb1; ++j) {
            const double c1 = (m - 1 - 1) / (knots[j + m - 2] - knots[j]);
            const double c2 = (m - 1 - 1) / (knots[j + m - 1] - knots[j + 1]);
            D1[j] = 0.0;
            if (knots[j + m - 2] - knots[j] > 0)      D1[j] += c1 * B2[j];
            if (knots[j + m - 1] - knots[j + 1] > 0)  D1[j] -= c2 * B2[j + 1];
        }
        const int nb = nbasis();
        for (int i = 0; i < nb; ++i) {
            out[i] = 0.0;
            const double c1 = (m - 1) / (knots[i + m - 1] - knots[i]);
            const double c2 = (m - 1) / (knots[i + m] - knots[i + 1]);
            if (knots[i + m - 1] - knots[i] > 0)   out[i] += c1 * D1[i];
            if (knots[i + m] - knots[i + 1] > 0)   out[i] -= c2 * D1[i + 1];
        }
    }
};


/// I-spline basis of degree d on [vmin, vmax] with K interior knots.
/// B-splines of order d+2 on knots extended by d+1 copies of each boundary,
/// cumulated from the right:  I_j(x) = Σ_{l ≥ j+1} B_{l,d+2}(x).
/// The constant column is dropped ⇒ count = K + d.
struct ISplineBasis {
    BSplineBasis      bs;        ///< underlying B-spline basis (order d+2)
    int               degree;    ///< I-spline degree
    double            vmin, vmax;
    std::vector<int>  interior;  // (not needed)

    static ISplineBasis make(int degree, double vmin, double vmax,
                             const std::vector<double>& interior_knots) {
        ISplineBasis is;
        is.degree = degree;
        is.vmin = vmin;
        is.vmax = vmax;
        // B-splines of order d+2 on an open knot vector (boundary
        // multiplicity d+2 added by BSplineBasis::make); cumulative sums
        // from the right give I-splines of degree d.
        is.bs = BSplineBasis::make(degree + 2, vmin, vmax, interior_knots);
        return is;
    }

    /// number of I-spline basis functions (constant column dropped)
    int nbasis() const { return bs.nbasis() - 1; }

    /// evaluate one basis function directly (no full-vector alloc)
    double eval_one(double x, int j) const {
        const int nb = bs.nbasis();
        std::vector<double> B(static_cast<std::size_t>(nb));
        bs.eval(x, B.data());
        double acc = 0.0;
        for (int l = nb - 1; l >= j + 1; --l) acc += B[l];
        return acc;
    }

    /// evaluate: out[j] = I_j(x), j = 0..nbasis()-1
    void eval(double x, double* out) const {
        const int nb = bs.nbasis();
        std::vector<double> B(static_cast<std::size_t>(nb));
        bs.eval(x, B.data());
        // cumulative from the right, skipping the constant first spline
        double acc = 0.0;
        const int nn = nbasis();
        for (int j = nn - 1; j >= 0; --j) {
            acc += B[j + 1];
            out[j] = acc;
        }
    }
};

/// Natural cubic spline basis, mirroring splines::ns(knots, degree=3,
/// Boundary.knots = c(vmin, vmax), intercept = FALSE): cubic B-spline basis
/// on (vmin x4, interior, vmax x4), intercept column dropped, then the two
/// boundary second-derivative constraints projected out via QR of the
/// transposed constraint matrix — basis = t(qr.qty(qr(t(const)), t(B0)))
/// with the first 2 columns dropped, i.e. M^T B0 with M = Q cols 3..n.
struct NSplineBasis {
    BSplineBasis            bs;       ///< underlying cubic B-spline basis
    double                  vmin, vmax;
    std::vector<double>     M;        ///< column-major (nb-1) x (nb-3) transform
    int                     ncol;     ///< nbasis = K + 1

    static NSplineBasis make(double vmin, double vmax,
                             const std::vector<double>& interior) {
        NSplineBasis b;
        b.vmin = vmin; b.vmax = vmax;
        b.bs = BSplineBasis::make(4, vmin, vmax, interior);
        const int nb0 = b.bs.nbasis() - 1;      // intercept dropped
        b.ncol = nb0 - 2;                        // drop 2 constraint cols
        // const: 2 x (nb0) matrix of B'' at the boundaries, cols 2..nb0 of
        // splineDesign derivs=2 (col 0 dropped with the intercept).
        Eigen::MatrixXd C(2, nb0);
        {
            std::vector<double> d2(static_cast<std::size_t>(nb0 + 1));
            b.bs.eval2(vmin, d2.data());
            for (int j = 0; j < nb0; ++j) C(0, j) = d2[j + 1];
            b.bs.eval2(vmax, d2.data());
            for (int j = 0; j < nb0; ++j) C(1, j) = d2[j + 1];
        }
        // R's basis = t(qr.qty(qr(t(const)), t(basis)))[, -(1:2)]:
        // apply Q^T = H_2 H_1 (the LINPACK reflectors of t(const)) to each
        // basis column, then keep rows 3..nb0.  M[j,k] = (Q^T)[j+2, k].
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(C.transpose());
        Eigen::HouseholderSequence<Eigen::MatrixXd, Eigen::VectorXd> seq(
            qr.matrixQR(), qr.hCoeffs());
        Eigen::MatrixXd QT = Eigen::MatrixXd::Identity(nb0, nb0);
        seq.adjoint().applyThisOnTheLeft(QT);
        b.M.resize(static_cast<std::size_t>(b.ncol) * nb0);
        for (int j = 0; j < b.ncol; ++j)
            for (int k = 0; k < nb0; ++k)
                b.M[static_cast<std::size_t>(j) * nb0 + k] = QT(j + 2, k);
        return b;
    }

    int nbasis() const { return ncol; }

    /// out[j] = ns_j(x); the vector of dropped-intercept B-spline values
    /// b0 (length nbasis+2) is transformed by M.
    void eval(double x, double* out) const {
        const int nb0 = bs.nbasis() - 1;
        std::vector<double> B(static_cast<std::size_t>(nb0 + 1));
        bs.eval(x, B.data());
        for (int j = 0; j < ncol; ++j) {
            double acc = 0.0;
            for (int k = 0; k < nb0; ++k)
                acc += M[static_cast<std::size_t>(j) * nb0 + k] * B[k + 1];
            out[j] = acc;
        }
    }

    double eval_one(double x, int j) const {
        const int nb0 = bs.nbasis() - 1;
        std::vector<double> B(static_cast<std::size_t>(nb0 + 1));
        bs.eval(x, B.data());
        double acc = 0.0;
        for (int k = 0; k < nb0; ++k)
            acc += M[static_cast<std::size_t>(j) * nb0 + k] * B[k + 1];
        return acc;
    }
};

} // namespace maxent

#endif // MAXENT_SPLINE_BASIS_HPP
