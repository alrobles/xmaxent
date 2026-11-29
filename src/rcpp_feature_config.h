/*
Copyright (c) 2025 Maxent Contributors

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

#ifndef MAXENT_RCPP_FEATURE_CONFIG_HPP
#define MAXENT_RCPP_FEATURE_CONFIG_HPP

#include <Rcpp.h>

#include <string>
#include <vector>

#include "cpp/include/maxent/feature.hpp"

// =============================================================================
// Single source of truth for the R-level feature-type strings.
//
// Every R-facing entry point that turns `feature_types` into a
// maxent::FeatureConfig MUST go through feature_config_from_types().  There
// used to be three copies of this parsing (dense `generate_features()`, the
// callback streaming constructor, and the SpatRaster streaming constructor);
// the two streaming copies silently dropped every feature class added after
// the original five (smooth_hinge / ispline / bspline / nspline).  Keeping the
// parsing here makes that class of drift impossible.
// =============================================================================
namespace xmaxent_rcpp {

/// Feature-type strings accepted from R, in documentation order.
inline const std::vector<std::string>& valid_feature_types() {
    static const std::vector<std::string> types = {
        "linear", "quadratic", "product", "threshold", "hinge",
        "smooth_hinge", "ispline", "bspline", "nspline"};
    return types;
}

/// "linear, quadratic, ..., nspline" — for error messages and docs.
inline std::string valid_feature_types_string() {
    const auto& types = valid_feature_types();
    std::string out;
    for (std::size_t i = 0; i < types.size(); ++i) {
        if (i > 0) out += ", ";
        out += types[i];
    }
    return out;
}

/// TRUE when `type` is one of valid_feature_types().
inline bool is_valid_feature_type(const std::string& type) {
    for (const auto& t : valid_feature_types())
        if (t == type) return true;
    return false;
}

/**
 * @brief Parse R feature-type strings + knot options into a FeatureConfig.
 *
 * All feature-class flags start FALSE and are switched on by the strings in
 * `feature_types`; the knot/width options are copied verbatim.  An unknown
 * type string raises an R error that lists the valid types (it used to be
 * silently ignored, which made `feature_types = "ispline"` a no-op).
 *
 * @param feature_types  Character vector of type names (see
 *                       valid_feature_types()).
 * @param n_thresholds   Threshold knots per variable.
 * @param n_hinges       Hinge knots per variable (also used by smooth_hinge).
 * @param n_isplines     Interior I-spline knots per variable.
 * @param smooth_width   Smooth-hinge window width in knot spacings.
 * @param n_spline_knots Interior knots for bspline / nspline.
 * @param monotone       Optional per-variable codes (0 / +1 / -1); may be
 *                       empty.  Length is checked by the caller because only
 *                       the caller knows how many variables it has.
 * @param where          Caller name used in error messages.
 * @return maxent::FeatureConfig ready for FeatureGenerator::generate().
 */
inline maxent::FeatureConfig feature_config_from_types(
        Rcpp::CharacterVector feature_types,
        int                   n_thresholds,
        int                   n_hinges,
        int                   n_isplines,
        double                smooth_width,
        int                   n_spline_knots,
        Rcpp::IntegerVector   monotone = Rcpp::IntegerVector::create(),
        const std::string&    where    = "feature_config_from_types") {
    maxent::FeatureConfig cfg;
    cfg.linear    = false;
    cfg.quadratic = false;
    cfg.product   = false;
    cfg.threshold = false;
    cfg.hinge     = false;
    cfg.smooth_hinge = false;
    cfg.ispline      = false;
    cfg.bspline      = false;
    cfg.nspline      = false;
    cfg.n_thresholds   = n_thresholds;
    cfg.n_hinges       = n_hinges;
    cfg.n_isplines     = n_isplines;
    cfg.smooth_width   = smooth_width;
    cfg.n_spline_knots = n_spline_knots;

    std::vector<std::string> unknown;
    for (int i = 0; i < feature_types.size(); ++i) {
        const std::string t = Rcpp::as<std::string>(feature_types[i]);
        if (t == "linear")            cfg.linear    = true;
        else if (t == "quadratic")    cfg.quadratic = true;
        else if (t == "product")      cfg.product   = true;
        else if (t == "threshold")    cfg.threshold = true;
        else if (t == "hinge")        cfg.hinge     = true;
        else if (t == "smooth_hinge") cfg.smooth_hinge = true;
        else if (t == "ispline")      cfg.ispline      = true;
        else if (t == "bspline")      cfg.bspline      = true;
        else if (t == "nspline")      cfg.nspline      = true;
        else unknown.push_back(t);
    }
    if (!unknown.empty()) {
        std::string bad;
        for (std::size_t i = 0; i < unknown.size(); ++i) {
            if (i > 0) bad += ", ";
            bad += "'" + unknown[i] + "'";
        }
        Rcpp::stop("%s: unknown feature type(s) %s. Valid types: %s",
                   where, bad, valid_feature_types_string());
    }

    cfg.monotone.assign(monotone.begin(), monotone.end());
    for (auto& m : cfg.monotone) {
        if (m == NA_INTEGER) m = 0;
        if (m < -1 || m > 1) {
            Rcpp::stop("%s: monotone codes must be -1, 0 or +1 (got %d)",
                       where, m);
        }
    }
    return cfg;
}

}  // namespace xmaxent_rcpp

#endif  // MAXENT_RCPP_FEATURE_CONFIG_HPP
