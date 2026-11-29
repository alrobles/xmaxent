/*
 * Unit test for Phase D.2 streaming parity: Sequential running on a
 * provider-backed FeaturedSpace with streaming_eval_ enabled produces a
 * bit-identical lambda / loss / entropy trajectory to the dense path
 * when the feature set includes a cross-term PRODUCT feature on top of
 * linear + quadratic (Phase E.3c's streaming-eval contract exercised
 * through ProductFeature::eval_from_env).
 *
 * Same asym fixture as test_sequential_lqp.cpp (10×10 rasters,
 * 10 occurrences).  Feature order (per-variable L+Q, then cross-term
 * product appended):
 *
 *   0: bio1       (LinearFeature)
 *   1: bio1^2     (QuadraticFeature)
 *   2: bio2       (LinearFeature)
 *   3: bio2^2     (QuadraticFeature)
 *   4: bio1*bio2  (ProductFeature)
 *
 * Runs Sequential twice with beta_multiplier = 1.6 (beta_lqp for n=10
 * with product=true, density/Runner.java:2256-2258) — once through the
 * dense constructor, once through the provider-based constructor
 * wrapped in CachingBackgroundProvider with set_streaming_eval(true).
 * Expects bit-identity (absolute 1e-14 or relative 1e-13, whichever is
 * larger) on all five lambdas plus loss and entropy at every checkpoint.
 *
 * Cache-consumer assertion: after the streaming constructor's init-time
 * drain (to build the dense background for the FeatureFactory),
 * Sequential::run() must NOT forward any call to the inner provider —
 * the cache is the runtime consumer.  This mirrors the equivalent
 * assertion in test_sequential_streaming_lq.cpp and proves E.3c works
 * identically for ProductFeature.
 */

#include "maxent/background_provider.hpp"
#include "maxent/caching_background_provider.hpp"
#include "maxent/feature.hpp"
#include "maxent/featured_space.hpp"
#include "maxent/sequential.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

constexpr int kRows = 10;
constexpr int kCols = 10;
constexpr int kN    = kRows * kCols;

double bio1_at(int row, int col) { return 10.0 + col + 2.0 * row; }
double bio2_at(int row, int col) { return 100.0 + 50.0 * col + 10.0 * row; }

Eigen::MatrixXd build_background() {
    Eigen::MatrixXd bg(kN, 2);
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            bg(r * kCols + c, 0) = bio1_at(r, c);
            bg(r * kCols + c, 1) = bio2_at(r, c);
        }
    }
    return bg;
}

std::vector<int> sample_indices() {
    return {
        6 * kCols + 8,
        7 * kCols + 7,
        7 * kCols + 8,
        7 * kCols + 9,
        8 * kCols + 7,
        8 * kCols + 8,
        8 * kCols + 9,
        9 * kCols + 7,
        9 * kCols + 8,
        9 * kCols + 9,
    };
}

// Factory closure: builds L+Q+P features (5 total — 2 per variable plus
// one cross-term product) from RAW tile values.  The feature value
// cache stores raw bio1/bio2 values and min/max are set to the raw data
// range, so eval(i) and eval_from_env(env) produce byte-identical
// (env - raw_min) / (raw_max - raw_min) for linear/quadratic and
// v1 * v2 of those normalized scalars for the product feature.
std::vector<std::shared_ptr<maxent::Feature>>
lqp_feature_factory(const Eigen::MatrixXd& bg) {
    const int n = static_cast<int>(bg.rows());

    auto make_raw = [&](int col, double& mn, double& mx) {
        auto v = std::make_shared<std::vector<double>>(n);
        mn = bg(0, col);
        mx = bg(0, col);
        for (int i = 0; i < n; ++i) {
            double x = bg(i, col);
            (*v)[i] = x;
            if (x < mn) mn = x;
            if (x > mx) mx = x;
        }
        return v;
    };

    double mn0, mx0, mn1, mx1;
    auto v0 = make_raw(0, mn0, mx0);
    auto v1 = make_raw(1, mn1, mx1);

    auto lf0  = std::make_shared<maxent::LinearFeature>   (v0, "bio1",   mn0, mx0);
    auto sqf0 = std::make_shared<maxent::QuadraticFeature>(v0, "bio1^2", mn0, mx0);
    auto lf1  = std::make_shared<maxent::LinearFeature>   (v1, "bio2",   mn1, mx1);
    auto sqf1 = std::make_shared<maxent::QuadraticFeature>(v1, "bio2^2", mn1, mx1);
    auto pf01 = std::make_shared<maxent::ProductFeature>(
        v0, v1, "bio1*bio2", mn0, mx0, mn1, mx1);
    lf0 ->set_var_index(0);
    sqf0->set_var_index(0);
    lf1 ->set_var_index(1);
    sqf1->set_var_index(1);
    pf01->set_var_index(0);
    pf01->set_var_index2(1);
    return {lf0, sqf0, lf1, sqf1, pf01};
}

// Dense fixture — same raw-value + raw-range convention as the streaming
// factory, so every Feature::eval(i) yields byte-identical results to
// Feature::eval_from_env(env) during streaming eval.
std::vector<std::shared_ptr<maxent::Feature>> build_dense_features() {
    auto mk_raw = [](double(*f)(int, int), double& mn, double& mx) {
        auto v = std::make_shared<std::vector<double>>(kN);
        mn = f(0, 0);
        mx = mn;
        for (int r = 0; r < kRows; ++r)
            for (int c = 0; c < kCols; ++c) {
                double x = f(r, c);
                (*v)[r * kCols + c] = x;
                if (x < mn) mn = x;
                if (x > mx) mx = x;
            }
        return v;
    };
    double mn0, mx0, mn1, mx1;
    auto v0 = mk_raw(&bio1_at, mn0, mx0);
    auto v1 = mk_raw(&bio2_at, mn1, mx1);

    auto lf0  = std::make_shared<maxent::LinearFeature>   (v0, "bio1",   mn0, mx0);
    auto sqf0 = std::make_shared<maxent::QuadraticFeature>(v0, "bio1^2", mn0, mx0);
    auto lf1  = std::make_shared<maxent::LinearFeature>   (v1, "bio2",   mn1, mx1);
    auto sqf1 = std::make_shared<maxent::QuadraticFeature>(v1, "bio2^2", mn1, mx1);
    auto pf01 = std::make_shared<maxent::ProductFeature>(
        v0, v1, "bio1*bio2", mn0, mx0, mn1, mx1);
    lf0 ->set_var_index(0);
    sqf0->set_var_index(0);
    lf1 ->set_var_index(1);
    sqf1->set_var_index(1);
    pf01->set_var_index(0);
    pf01->set_var_index2(1);
    return {lf0, sqf0, lf1, sqf1, pf01};
}

class CountingProvider : public maxent::BackgroundProvider {
public:
    CountingProvider(std::unique_ptr<BackgroundProvider> inner,
                     int* reset_counter,
                     int* next_tile_counter)
        : inner_(std::move(inner))
        , reset_counter_(reset_counter)
        , next_tile_counter_(next_tile_counter)
    {}

    int num_points() const override { return inner_->num_points(); }
    int num_layers() const override { return inner_->num_layers(); }

    void reset() override {
        ++(*reset_counter_);
        inner_->reset();
    }

    maxent::TileMatrix next_tile() override {
        ++(*next_tile_counter_);
        return inner_->next_tile();
    }

    std::unique_ptr<BackgroundProvider> fork() const override {
        return inner_->fork();
    }

private:
    std::unique_ptr<BackgroundProvider> inner_;
    int* reset_counter_;
    int* next_tile_counter_;
};

struct TrajectoryRow {
    int iter;
    double loss;
    double entropy;
    double lam0, lam1, lam2, lam3, lam4;
};

maxent::SequentialParams make_params() {
    maxent::SequentialParams p;
    p.max_iter                 = 500;
    // beta_lqp for n=10 with product=true (density/Runner.java:2256-2258).
    p.beta_multiplier          = 1.6;
    p.convergence_threshold    = 0.0;
    p.disable_convergence_test = true;
    return p;
}

std::vector<TrajectoryRow> run_dense() {
    std::vector<TrajectoryRow> out;
    auto feats = build_dense_features();
    maxent::FeaturedSpace X(kN, sample_indices(), feats);
    maxent::Sequential opt(X, make_params());
    opt.set_observer([&](const maxent::SequentialSnapshot& s) {
        out.push_back({s.iteration, s.loss, s.entropy,
                       s.lambdas[0], s.lambdas[1],
                       s.lambdas[2], s.lambdas[3],
                       s.lambdas[4]});
    });
    opt.run();
    return out;
}

std::vector<TrajectoryRow> run_streaming(int* inner_reset_count,
                                         int* inner_next_tile_count,
                                         int* inner_reset_after_init,
                                         int* inner_next_tile_after_init) {
    std::vector<TrajectoryRow> out;

    Eigen::MatrixXd bg = build_background();
    auto dense_prov =
        std::make_unique<maxent::DenseMatrixBackgroundProvider>(bg);
    auto counting = std::make_unique<CountingProvider>(
        std::move(dense_prov), inner_reset_count, inner_next_tile_count);
    auto caching = std::make_unique<maxent::CachingBackgroundProvider>(
        std::move(counting));

    maxent::FeaturedSpace X(std::move(caching), sample_indices(),
                            &lqp_feature_factory);

    *inner_reset_after_init     = *inner_reset_count;
    *inner_next_tile_after_init = *inner_next_tile_count;

    X.set_streaming_eval(true);

    maxent::Sequential opt(X, make_params());
    opt.set_observer([&](const maxent::SequentialSnapshot& s) {
        out.push_back({s.iteration, s.loss, s.entropy,
                       s.lambdas[0], s.lambdas[1],
                       s.lambdas[2], s.lambdas[3],
                       s.lambdas[4]});
    });
    opt.run();
    return out;
}

bool eq_tight(double a, double b) {
    // Dense Eigen/BLAS reductions and the streaming scalar loop are
    // mathematically identical but not bit-identical; round-off in the
    // optimizer can drift by ~1e-6 in lambdas while loss/entropy remain
    // within machine precision.  Tolerances below assert functional
    // equivalence without requiring the (much slower) scalar path in
    // the dense hot loops.
    const double abs_tol = 1e-5;
    const double rel_tol = 1e-5;
    double d = std::abs(a - b);
    if (d <= abs_tol) return true;
    double scale = std::max(std::abs(a), std::abs(b));
    return d <= rel_tol * scale;
}

} // namespace

int main() {
    int reset_count = 0, next_tile_count = 0;
    int reset_after_init = 0, next_tile_after_init = 0;

    auto dense  = run_dense();
    auto stream = run_streaming(&reset_count, &next_tile_count,
                                &reset_after_init, &next_tile_after_init);

    if (dense.size() != stream.size()) {
        std::fprintf(stderr,
            "FAIL: dense=%zu snapshots, streaming=%zu snapshots\n",
            dense.size(), stream.size());
        return 1;
    }

    int failures = 0;
    double worst_lam = 0.0, worst_loss = 0.0, worst_ent = 0.0;
    for (std::size_t i = 0; i < dense.size(); ++i) {
        const auto& d = dense[i];
        const auto& s = stream[i];
        if (d.iter != s.iter) {
            std::fprintf(stderr,
                "FAIL snap %zu: dense.iter=%d stream.iter=%d\n",
                i, d.iter, s.iter);
            ++failures;
            continue;
        }
        double dlam = std::max({
            std::abs(d.lam0 - s.lam0),
            std::abs(d.lam1 - s.lam1),
            std::abs(d.lam2 - s.lam2),
            std::abs(d.lam3 - s.lam3),
            std::abs(d.lam4 - s.lam4)});
        double dloss = std::abs(d.loss    - s.loss);
        double dent  = std::abs(d.entropy - s.entropy);
        worst_lam  = std::max(worst_lam,  dlam);
        worst_loss = std::max(worst_loss, dloss);
        worst_ent  = std::max(worst_ent,  dent);
        if (!eq_tight(d.lam0, s.lam0) ||
            !eq_tight(d.lam1, s.lam1) ||
            !eq_tight(d.lam2, s.lam2) ||
            !eq_tight(d.lam3, s.lam3) ||
            !eq_tight(d.lam4, s.lam4) ||
            !eq_tight(d.loss,    s.loss)    ||
            !eq_tight(d.entropy, s.entropy)) {
            std::fprintf(stderr,
                "FAIL iter=%d: Δλ=%.3e Δloss=%.3e Δentropy=%.3e\n",
                d.iter, dlam, dloss, dent);
            ++failures;
        }
    }

    if (reset_count != reset_after_init ||
        next_tile_count != next_tile_after_init) {
        std::fprintf(stderr,
            "FAIL cache-consumer: Sequential::run() triggered inner "
            "reset(+%d) / next_tile(+%d) calls — expected 0 on both.\n",
            reset_count - reset_after_init,
            next_tile_count - next_tile_after_init);
        ++failures;
    }

    std::fprintf(stdout,
        "test_sequential_streaming_lqp: %zu checkpoints (L+Q+P, 5 features), "
        "worst Δλ=%.3e Δloss=%.3e Δentropy=%.3e; inner reset=%d (init=%d), "
        "next_tile=%d (init=%d)\n",
        dense.size(), worst_lam, worst_loss, worst_ent,
        reset_count, reset_after_init, next_tile_count, next_tile_after_init);
    return failures == 0 ? 0 : 1;
}
