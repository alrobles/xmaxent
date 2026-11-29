/*
 * trajectory_cpp_seq — Phase C stepwise-proof CLI for maxent::Sequential.
 *
 * Reads two ESRI ASCII (.asc) rasters and an occurrences CSV in the exact
 * format used by the Java oracle
 *   (maxentcppCompTest/inst/java/MaxentRefRunner.java),
 * runs maxent::Sequential with a trajectory observer, and writes one CSV
 * row per checkpoint iteration with schema
 *   iteration,loss,entropy,lambda_0,lambda_1
 * matching the committed golden
 *   maxentcppCompTest/inst/extdata/{,asym/}trajectory_java.csv.
 *
 * Usage:
 *   trajectory_cpp_seq bio1.asc bio2.asc occurrences.csv out.csv
 *       [--max-iter N] [--beta B] [--checkpoints 1,2,3,5,10,20,50,100,200,500]
 */

#include "maxent/featured_space.hpp"
#include "maxent/feature.hpp"
#include "maxent/sequential.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct AscGrid {
    int ncols = 0, nrows = 0;
    double xll = 0.0, yll = 0.0, cell = 0.0;
    double nodata = -9999.0;
    std::vector<double> values; // row-major, size nrows*ncols
};

AscGrid read_asc(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    AscGrid g;
    std::string key;
    for (int i = 0; i < 6; ++i) {
        in >> key;
        std::string lower;
        lower.reserve(key.size());
        for (char c : key) lower.push_back(static_cast<char>(std::tolower(c)));
        if      (lower == "ncols")       in >> g.ncols;
        else if (lower == "nrows")       in >> g.nrows;
        else if (lower == "xllcorner")   in >> g.xll;
        else if (lower == "yllcorner")   in >> g.yll;
        else if (lower == "cellsize")    in >> g.cell;
        else if (lower == "nodata_value")in >> g.nodata;
        else throw std::runtime_error("unexpected header key in " + path + ": " + key);
    }
    g.values.resize(static_cast<std::size_t>(g.nrows) * static_cast<std::size_t>(g.ncols));
    for (std::size_t i = 0; i < g.values.size(); ++i) in >> g.values[i];
    return g;
}

struct Occ { double lon, lat; };

std::vector<Occ> read_occ_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<Occ> out;
    std::string line;
    std::getline(in, line); // header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string tok;
        std::getline(ss, tok, ','); // species
        Occ o;
        std::getline(ss, tok, ','); o.lon = std::stod(tok);
        std::getline(ss, tok, ','); o.lat = std::stod(tok);
        out.push_back(o);
    }
    return out;
}

std::vector<int> parse_checkpoints(const std::string& arg) {
    std::vector<int> out;
    std::stringstream ss(arg);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string usage() {
    return "Usage: trajectory_cpp_seq bio1.asc bio2.asc occurrences.csv out.csv "
           "[--max-iter N] [--beta B] [--checkpoints 1,2,3,5,10,20,50,100,200,500]";
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 5) { std::cerr << usage() << "\n"; return 2; }
    std::string bio1_path = argv[1];
    std::string bio2_path = argv[2];
    std::string occ_path  = argv[3];
    std::string out_path  = argv[4];
    int    max_iter       = 500;
    double beta_multiplier= 1.0;
    std::vector<int> checkpoints{1, 2, 3, 5, 10, 20, 50, 100, 200, 500};

    for (int i = 5; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--max-iter" && i + 1 < argc) { max_iter = std::stoi(argv[++i]); }
        else if (a == "--beta" && i + 1 < argc) { beta_multiplier = std::stod(argv[++i]); }
        else if (a == "--checkpoints" && i + 1 < argc) {
            checkpoints = parse_checkpoints(argv[++i]);
        }
        else { std::cerr << "unknown arg: " << a << "\n" << usage() << "\n"; return 2; }
    }
    if (!checkpoints.empty()) max_iter = std::max(max_iter, checkpoints.back());

    const AscGrid g1 = read_asc(bio1_path);
    const AscGrid g2 = read_asc(bio2_path);
    if (g1.nrows != g2.nrows || g1.ncols != g2.ncols)
        throw std::runtime_error("bio1/bio2 grid dimensions mismatch");
    const int nrows = g1.nrows, ncols = g1.ncols;
    const int num_points = nrows * ncols;

    // Prescale each raw vector to [0,1] — exactly matches
    // MaxentRefRunner.prescale(): out = (raw - min) / (max - min).
    auto scaled_shared = [&](const std::vector<double>& raw) {
        auto out = std::make_shared<std::vector<double>>(raw.size());
        const double mn = *std::min_element(raw.begin(), raw.end());
        const double mx = *std::max_element(raw.begin(), raw.end());
        const double sc = (mx == mn) ? 1.0 : (mx - mn);
        for (std::size_t i = 0; i < raw.size(); ++i)
            (*out)[i] = (raw[i] - mn) / sc;
        return out;
    };
    auto sv0 = scaled_shared(g1.values);
    auto sv1 = scaled_shared(g2.values);

    // Occurrence indices: row = floor((yll + nrows*cell - lat) / cell),
    //                     col = floor((lon - xll) / cell).
    const auto occ = read_occ_csv(occ_path);
    std::vector<int> sample_idx;
    sample_idx.reserve(occ.size());
    for (const auto& o : occ) {
        int row = static_cast<int>(std::floor((g1.yll + nrows * g1.cell - o.lat) / g1.cell));
        int col = static_cast<int>(std::floor((o.lon - g1.xll) / g1.cell));
        if (row < 0)       row = 0;
        if (row >= nrows)  row = nrows - 1;
        if (col < 0)       col = 0;
        if (col >= ncols)  col = ncols - 1;
        sample_idx.push_back(row * ncols + col);
    }

    // Scaled-[0,1] LinearFeatures — pass min=0, max=1 so that
    // Feature::eval returns the pre-scaled value directly.  This matches the
    // Java path where LinearFeature is wrapped around a ScaledVec that has
    // already been prescaled.
    auto lf0 = std::make_shared<maxent::LinearFeature>(sv0, "bio1", 0.0, 1.0);
    auto lf1 = std::make_shared<maxent::LinearFeature>(sv1, "bio2", 0.0, 1.0);

    std::vector<std::shared_ptr<maxent::Feature>> feats{lf0, lf1};
    maxent::FeaturedSpace X(num_points, sample_idx, feats);

    maxent::SequentialParams params;
    params.max_iter                 = max_iter;
    params.beta_multiplier          = beta_multiplier;
    params.convergence_threshold    = 0.0;
    params.disable_convergence_test = true;
    maxent::Sequential opt(X, params);

    // Collect snapshots at requested checkpoints.
    std::vector<maxent::SequentialSnapshot> snapshots;
    std::size_t cp_idx = 0;
    opt.set_observer([&](const maxent::SequentialSnapshot& s) {
        while (cp_idx < checkpoints.size() && checkpoints[cp_idx] < s.iteration)
            ++cp_idx;
        if (cp_idx < checkpoints.size() && checkpoints[cp_idx] == s.iteration) {
            snapshots.push_back(s);
            ++cp_idx;
        }
    });

    opt.run();

    std::ofstream out(out_path);
    if (!out) throw std::runtime_error("cannot open " + out_path + " for writing");
    out << "iteration,loss,entropy";
    for (int j = 0; j < X.num_features(); ++j) out << ",lambda_" << j;
    out << "\n";
    out.setf(std::ios::scientific);
    out.precision(16);
    for (const auto& s : snapshots) {
        out << s.iteration << "," << s.loss << "," << s.entropy;
        for (double l : s.lambdas) out << "," << l;
        out << "\n";
    }

    std::cerr << "trajectory_cpp_seq: wrote " << snapshots.size()
              << " checkpoint rows to " << out_path << "\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
}
