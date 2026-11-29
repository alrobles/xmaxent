/*
 * Consistency test: trains a MaxEnt model on a CSV dataset and writes
 * evaluation metrics + predictions to a JSON file for cross-language
 * comparison with the Java Maxent implementation.
 *
 * Usage:
 *   consistency_test --input <path/to/test_data.csv> --output <path/to/cpp_results.json>
 *
 * The CSV must have a 'species' column (1 = presence, 0 = background)
 * followed by one or more environmental variable columns.
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <memory>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <iomanip>
#include <stdexcept>

#include "maxent/csv_reader.hpp"
#include "maxent/feature.hpp"
#include "maxent/featured_space.hpp"
#include "maxent/model_evaluation.hpp"

using namespace maxent;

// ---------------------------------------------------------------------------
// JSON helpers (no external library required)
// ---------------------------------------------------------------------------

static void json_write_double(std::ostream& out, double v) {
    if (!std::isfinite(v)) {
        out << "null";
    } else {
        out << std::fixed << std::setprecision(8) << v;
    }
}

static void json_write_array(std::ostream& out, const std::vector<double>& v) {
    out << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) out << ", ";
        json_write_double(out, v[i]);
    }
    out << "]";
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    std::string input_path  = "dataset/test_data.csv";
    std::string output_path = "cpp_results.json";

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--input"  && i + 1 < argc) { input_path  = argv[++i]; continue; }
        if (arg == "--output" && i + 1 < argc) { output_path = argv[++i]; continue; }
    }

    // ------------------------------------------------------------------
    // 1. Read CSV
    // ------------------------------------------------------------------
    CsvReader reader(input_path);
    auto headers = reader.headers();

    if (headers.empty() || headers[0] != "species") {
        std::cerr << "Error: first column must be 'species'" << std::endl;
        return 1;
    }

    int n_vars = static_cast<int>(headers.size()) - 1;
    if (n_vars < 1) {
        std::cerr << "Error: CSV must have at least one environmental variable column" << std::endl;
        return 1;
    }

    std::vector<std::string> var_names(headers.begin() + 1, headers.end());
    std::vector<int> species_labels;
    std::vector<std::vector<double>> env_data(n_vars);  // env_data[var][row]

    while (reader.next_record()) {
        species_labels.push_back(static_cast<int>(reader.get_double("species")));
        for (int j = 0; j < n_vars; ++j) {
            env_data[j].push_back(reader.get_double(var_names[j]));
        }
    }

    int N = static_cast<int>(species_labels.size());
    if (N == 0) {
        std::cerr << "Error: no data rows found in CSV" << std::endl;
        return 1;
    }

    // ------------------------------------------------------------------
    // 2. Identify presence indices
    // ------------------------------------------------------------------
    std::vector<int> sample_idx;
    for (int i = 0; i < N; ++i) {
        if (species_labels[i] == 1) sample_idx.push_back(i);
    }

    if (sample_idx.empty()) {
        std::cerr << "Error: no presence records (species=1) found" << std::endl;
        return 1;
    }

    // ------------------------------------------------------------------
    // 3. Build linear features over all N points
    // ------------------------------------------------------------------
    std::vector<std::shared_ptr<Feature>> features;
    for (int j = 0; j < n_vars; ++j) {
        auto vals = std::make_shared<std::vector<double>>(env_data[j]);
        double minv = *std::min_element(vals->begin(), vals->end());
        double maxv = *std::max_element(vals->begin(), vals->end());
        features.push_back(
            std::make_shared<LinearFeature>(vals, var_names[j] + "_linear", minv, maxv));
    }

    // ------------------------------------------------------------------
    // 4. Train MaxEnt model
    // ------------------------------------------------------------------
    FeaturedSpace fs(N, sample_idx, features);
    TrainResult result = fs.train(500, 1e-5, 1.0);

    // ------------------------------------------------------------------
    // 5. Compute raw Gibbs scores for every training point
    //    predict() takes a [n_pts x n_features] matrix of pre-evaluated
    //    feature values (i.e. each feature's eval(i)).
    // ------------------------------------------------------------------
    std::vector<std::vector<double>> feature_matrix(N, std::vector<double>(n_vars));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < n_vars; ++j) {
            feature_matrix[i][j] = features[j]->eval(i);
        }
    }
    std::vector<double> all_scores = fs.predict(feature_matrix);

    std::vector<double> presence_scores, background_scores;
    for (int i = 0; i < N; ++i) {
        if (species_labels[i] == 1) presence_scores.push_back(all_scores[i]);
        else                        background_scores.push_back(all_scores[i]);
    }

    // ------------------------------------------------------------------
    // 6. Evaluate
    // ------------------------------------------------------------------
    EvalResult eval = ModelEvaluation::evaluate(presence_scores, background_scores);

    // ------------------------------------------------------------------
    // 7. Write JSON output
    // ------------------------------------------------------------------
    std::ofstream out(output_path);
    if (!out.is_open()) {
        std::cerr << "Error: cannot write to " << output_path << std::endl;
        return 1;
    }

    out << "{\n";
    out << "  \"n_total\": " << N << ",\n";
    out << "  \"n_presence\": " << static_cast<int>(sample_idx.size()) << ",\n";
    out << "  \"n_background\": " << (N - static_cast<int>(sample_idx.size())) << ",\n";
    out << "  \"n_features\": " << n_vars << ",\n";
    out << "  \"training\": {\n";
    out << "    \"iterations\": " << result.iterations << ",\n";
    out << "    \"loss\": "; json_write_double(out, result.loss); out << ",\n";
    out << "    \"entropy\": "; json_write_double(out, result.entropy); out << "\n";
    out << "  },\n";
    out << "  \"lambdas\": {\n";
    for (int j = 0; j < n_vars; ++j) {
        out << "    \"" << var_names[j] << "_linear\": ";
        json_write_double(out, result.lambdas[j]);
        if (j < n_vars - 1) out << ",";
        out << "\n";
    }
    out << "  },\n";
    out << "  \"evaluation\": {\n";
    out << "    \"auc\": "; json_write_double(out, eval.auc); out << ",\n";
    out << "    \"correlation\": "; json_write_double(out, eval.correlation); out << ",\n";
    out << "    \"logloss\": "; json_write_double(out, eval.logloss); out << ",\n";
    out << "    \"square_error\": "; json_write_double(out, eval.square_error); out << ",\n";
    out << "    \"max_kappa\": "; json_write_double(out, eval.max_kappa); out << "\n";
    out << "  },\n";
    out << "  \"presence_scores\": ";
    json_write_array(out, presence_scores);
    out << ",\n";
    out << "  \"background_scores\": ";
    json_write_array(out, background_scores);
    out << "\n";
    out << "}\n";

    out.close();

    std::cout << "Consistency test completed." << std::endl;
    std::cout << "  n_total=" << N
              << " n_presence=" << sample_idx.size()
              << " n_background=" << (N - static_cast<int>(sample_idx.size())) << std::endl;
    std::cout << "  Training: iterations=" << result.iterations
              << " loss=" << std::fixed << std::setprecision(6) << result.loss << std::endl;
    std::cout << "  AUC=" << eval.auc
              << " correlation=" << eval.correlation << std::endl;
    std::cout << "  Results written to: " << output_path << std::endl;

    return 0;
}
