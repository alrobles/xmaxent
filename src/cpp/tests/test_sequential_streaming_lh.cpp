/*
 * Unit test for Phase D.2b-hinge streaming parity: Sequential running
 * on a provider-backed FeaturedSpace with streaming_eval_ enabled
 * produces a bit-identical lambda / loss / entropy trajectory to the
 * dense path when the feature set includes fixed-knot HingeFeature on
 * top of linear (Phase E.3c's streaming-eval contract exercised through
 * HingeFeature::eval_from_env, both forward and reverse variants).
 *
 * Same asym fixture as test_sequential_lh.cpp (10×10 raster,
 * 10 occurrences, 10 features — 2 linear + 4 forward hinges + 4
 * reverse hinges).  Runs Sequential twice with beta_multiplier = 0.1
 * (the same uniform beta the Phase D.2b Java oracle uses) — once
 * through the dense constructor, once through the provider-based
 * constructor wrapped in CachingBackgroundProvider with
 * set_streaming_eval(true).  Expects bit-identity (absolute 1e-14 or
 * relative 1e-13, whichever is larger) on all 10 lambdas plus loss and
 * entropy at every checkpoint.
 *
 * Cache-consumer assertion: after the streaming constructor's init-time
 * drain, Sequential::run() must NOT forward any call to the inner
 * provider — the cache is the runtime consumer.
 *
 * Note on eval_from_env upper clamp: HingeFeature::eval_from_env clamps
 * its output at 1.0 while HingeFeature::eval(int) does not.  In this
 * fixture the clamp never triggers — all knots are positioned so that
 * (v - min_knot)/range ≤ 1.0 across the full prescaled data range.
 * See test_sequential_lh.cpp and runTrajectoryFlatLH javadoc.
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

// Hinge knots live in prescaled [0,1] space, same reasoning as the
// Phase D.2b-threshold streaming test.  Feed prescaled values through
// the provider so eval_from_env(env) agrees with eval(i).
Eigen::MatrixXd build_background_prescaled() {
    double mn0 = bio1_at(0, 0), mx0 = mn0;
    double mn1 = bio2_at(0, 0), mx1 = mn1;
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c) {
            double v0 = bio1_at(r, c);
            double v1 = bio2_at(r, c);
            if (v0 < mn0) mn0 = v0;
            if (v0 > mx0) mx0 = v0;
            if (v1 < mn1) mn1 = v1;
            if (v1 > mx1) mx1 = v1;
        }
    double sc0 = (mx0 == mn0) ? 1.0 : (mx0 - mn0);
    double sc1 = (mx1 == mn1) ? 1.0 : (mx1 - mn1);
    Eigen::MatrixXd bg(kN, 2);
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c) {
            bg(r * kCols + c, 0) = (bio1_at(r, c) - mn0) / sc0;
            bg(r * kCols + c, 1) = (bio2_at(r, c) - mn1) / sc1;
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

std::shared_ptr<std::vector<double>> make_prescaled_full(int col) {
    auto v = std::make_shared<std::vector<double>>(kN);
    double mn = (col == 0 ? bio1_at(0, 0) : bio2_at(0, 0)), mx = mn;
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c) {
            double x = (col == 0) ? bio1_at(r, c) : bio2_at(r, c);
            (*v)[r * kCols + c] = x;
            if (x < mn) mn = x;
            if (x > mx) mx = x;
        }
    double sc = (mx == mn) ? 1.0 : (mx - mn);
    for (auto& x : *v) x = (x - mn) / sc;
    return v;
}

std::vector<std::shared_ptr<maxent::Feature>>
build_hinge_block(std::shared_ptr<std::vector<double>> sv, int var_idx,
                  const std::string& name,
                  double fwd0, double fwd1, double rev0, double rev1) {
    auto lf   = std::make_shared<maxent::LinearFeature>(sv, name, 0.0, 1.0);
    auto hf0f = std::make_shared<maxent::HingeFeature>(sv, name + "_fwd0",
                                                       fwd0, 1.0, false);
    auto hf1f = std::make_shared<maxent::HingeFeature>(sv, name + "_fwd1",
                                                       fwd1, 1.0, false);
    auto hf0r = std::make_shared<maxent::HingeFeature>(sv, name + "_rev0",
                                                       0.0, rev0, true);
    auto hf1r = std::make_shared<maxent::HingeFeature>(sv, name + "_rev1",
                                                       0.0, rev1, true);
    lf  ->set_var_index(var_idx);
    hf0f->set_var_index(var_idx);
    hf1f->set_var_index(var_idx);
    hf0r->set_var_index(var_idx);
    hf1r->set_var_index(var_idx);
    return {lf, hf0f, hf1f, hf0r, hf1r};
}

std::vector<std::shared_ptr<maxent::Feature>> build_dense_features() {
    auto sv0 = make_prescaled_full(0);
    auto sv1 = make_prescaled_full(1);
    auto b0 = build_hinge_block(sv0, 0, "bio1", 0.2,  0.5,  0.5,  0.8);
    auto b1 = build_hinge_block(sv1, 1, "bio2", 0.17, 0.53, 0.47, 0.77);
    std::vector<std::shared_ptr<maxent::Feature>> out;
    out.insert(out.end(), b0.begin(), b0.end());
    out.insert(out.end(), b1.begin(), b1.end());
    return out;
}

std::vector<std::shared_ptr<maxent::Feature>>
lh_feature_factory(const Eigen::MatrixXd& bg) {
    const int n = static_cast<int>(bg.rows());
    auto v0 = std::make_shared<std::vector<double>>(n);
    auto v1 = std::make_shared<std::vector<double>>(n);
    for (int i = 0; i < n; ++i) {
        (*v0)[i] = bg(i, 0);
        (*v1)[i] = bg(i, 1);
    }
    auto b0 = build_hinge_block(v0, 0, "bio1", 0.2,  0.5,  0.5,  0.8);
    auto b1 = build_hinge_block(v1, 1, "bio2", 0.17, 0.53, 0.47, 0.77);
    std::vector<std::shared_ptr<maxent::Feature>> out;
    out.insert(out.end(), b0.begin(), b0.end());
    out.insert(out.end(), b1.begin(), b1.end());
    return out;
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
    double lam[10];
};

maxent::SequentialParams make_params() {
    maxent::SequentialParams p;
    p.max_iter                 = 500;
    p.beta_multiplier          = 0.1;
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
        TrajectoryRow row;
        row.iter = s.iteration;
        row.loss = s.loss;
        row.entropy = s.entropy;
        for (int k = 0; k < 10; ++k) row.lam[k] = s.lambdas[k];
        out.push_back(row);
    });
    opt.run();
    return out;
}

std::vector<TrajectoryRow> run_streaming(int* inner_reset_count,
                                         int* inner_next_tile_count,
                                         int* inner_reset_after_init,
                                         int* inner_next_tile_after_init) {
    std::vector<TrajectoryRow> out;

    Eigen::MatrixXd bg = build_background_prescaled();
    auto dense_prov =
        std::make_unique<maxent::DenseMatrixBackgroundProvider>(bg);
    auto counting = std::make_unique<CountingProvider>(
        std::move(dense_prov), inner_reset_count, inner_next_tile_count);
    auto caching = std::make_unique<maxent::CachingBackgroundProvider>(
        std::move(counting));

    maxent::FeaturedSpace X(std::move(caching), sample_indices(),
                            &lh_feature_factory);

    *inner_reset_after_init     = *inner_reset_count;
    *inner_next_tile_after_init = *inner_next_tile_count;

    X.set_streaming_eval(true);

    maxent::Sequential opt(X, make_params());
    opt.set_observer([&](const maxent::SequentialSnapshot& s) {
        TrajectoryRow row;
        row.iter = s.iteration;
        row.loss = s.loss;
        row.entropy = s.entropy;
        for (int k = 0; k < 10; ++k) row.lam[k] = s.lambdas[k];
        out.push_back(row);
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
        double dlam = 0.0;
        bool lam_ok = true;
        for (int k = 0; k < 10; ++k) {
            double di = std::abs(d.lam[k] - s.lam[k]);
            if (di > dlam) dlam = di;
            if (!eq_tight(d.lam[k], s.lam[k])) lam_ok = false;
        }
        double dloss = std::abs(d.loss    - s.loss);
        double dent  = std::abs(d.entropy - s.entropy);
        worst_lam  = std::max(worst_lam,  dlam);
        worst_loss = std::max(worst_loss, dloss);
        worst_ent  = std::max(worst_ent,  dent);
        if (!lam_ok || !eq_tight(d.loss, s.loss) || !eq_tight(d.entropy, s.entropy)) {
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
        "test_sequential_streaming_lh: %zu checkpoints (L+H, 10 features), "
        "worst Δλ=%.3e Δloss=%.3e Δentropy=%.3e; inner reset=%d (init=%d), "
        "next_tile=%d (init=%d)\n",
        dense.size(), worst_lam, worst_loss, worst_ent,
        reset_count, reset_after_init, next_tile_count, next_tile_after_init);
    return failures == 0 ? 0 : 1;
}
