/**
 * Sequential coordinate-ascent optimizer for the minimal Java Maxent reimplementation.
 *
 * Ports density/Sequential.java from Java Maxent 3.4.4, retaining the
 * goodAlpha / reduceAlpha / run logic used for linear-feature models.
 *
 * A trajectory-capturing variant ({@link #runWithTrajectory}) is provided for
 * Phase B diagnostics: it calls back at specified checkpoint iterations and
 * returns per-checkpoint (loss, entropy, lambdas) snapshots.
 */
public class Sequential {

    private static final double EPS            = 1e-6;
    private static final int    CONV_CHECK_FREQ = 20;

    /** Prevent instantiation — all methods are static. */
    private Sequential() {}

    /**
     * Runs the sequential coordinate-ascent optimizer.
     *
     * @param x            the FeaturedSpace to optimize
     * @param maxIter      maximum number of full-feature-sweep iterations
     * @param convergence  convergence threshold on loss improvement
     * @param beta         regularisation scale (passed to setSampleExpectations)
     * @param minDeviation minimum sample deviation floor
     */
    public static void run(FeaturedSpace x,
                           int    maxIter,
                           double convergence,
                           double beta,
                           double minDeviation) {
        x.setSampleExpectations(beta, minDeviation);

        double prevLoss = Double.POSITIVE_INFINITY;

        for (int iter = 0; iter < maxIter; iter++) {
            for (int j = 0; j < x.getNumFeatures(); j++) {
                double alpha = goodAlpha(x.getFeature(j));
                alpha = reduceAlpha(alpha, iter);
                if (alpha != 0.0) {
                    x.increaseFeatureLambda(j, alpha);
                }
            }

            if (iter % CONV_CHECK_FREQ == 0) {
                double loss = x.getLoss();
                if (prevLoss - loss < convergence) return;
                prevLoss = loss;
            }
        }
    }

    /**
     * Runs the optimizer and captures snapshots at requested checkpoint iterations.
     *
     * The iteration index follows the same 1-based "completed" convention used by
     * the C++ maxent::Sequential observer: {@code completed = iter + 1}, where
     * {@code iter} is the 0-based outer loop counter.
     *
     * @param x            the FeaturedSpace to optimize
     * @param maxIter      maximum number of full-feature-sweep iterations
     * @param convergence  convergence threshold on loss improvement
     * @param beta         regularisation scale (passed to setSampleExpectations)
     * @param minDeviation minimum sample deviation floor
     * @param checkpoints  sorted array of 1-based iteration indices at which to
     *                     capture snapshots; must be sorted in ascending order
     * @return             a flat double[] with layout:<br>
     *                     {@code result[0]} = number of captured checkpoints (K)<br>
     *                     For checkpoint {@code k} (0-based), row width = {@code 3+nf}:<br>
     *                     {@code result[1 + k*(3+nf) + 0]} = 1-based iteration<br>
     *                     {@code result[1 + k*(3+nf) + 1]} = loss<br>
     *                     {@code result[1 + k*(3+nf) + 2]} = entropy<br>
     *                     {@code result[1 + k*(3+nf) + 3 .. 1 + k*(3+nf) + 2+nf]} = lambdas (one per feature)
     */
    public static double[] runWithTrajectory(FeaturedSpace x,
                                             int    maxIter,
                                             double convergence,
                                             double beta,
                                             double minDeviation,
                                             int[]  checkpoints) {
        x.setSampleExpectations(beta, minDeviation);

        final int nf = x.getNumFeatures();
        // Row width: 1 (iter) + 1 (loss) + 1 (entropy) + nf (lambdas)
        final int rowWidth = 3 + nf;

        // Pre-allocate for worst case (all checkpoints captured).
        double[][] rows = new double[checkpoints.length][rowWidth];
        int cpIdx   = 0;
        int captured = 0;

        double prevLoss = Double.POSITIVE_INFINITY;

        for (int iter = 0; iter < maxIter; iter++) {
            for (int j = 0; j < nf; j++) {
                double alpha = goodAlpha(x.getFeature(j));
                alpha = reduceAlpha(alpha, iter);
                if (alpha != 0.0) {
                    x.increaseFeatureLambda(j, alpha);
                }
            }

            // Advance past any checkpoints that were skipped (should not happen if
            // checkpoints are sorted, but guard for safety).
            int completed = iter + 1;
            while (cpIdx < checkpoints.length && checkpoints[cpIdx] < completed) {
                cpIdx++;
            }
            if (cpIdx < checkpoints.length && checkpoints[cpIdx] == completed) {
                rows[captured][0] = completed;
                rows[captured][1] = x.getLoss();
                rows[captured][2] = x.getEntropy();
                for (int j = 0; j < nf; j++) {
                    rows[captured][3 + j] = x.getFeature(j).getLambda();
                }
                captured++;
                cpIdx++;
            }

            if (iter % CONV_CHECK_FREQ == 0) {
                double loss = x.getLoss();
                if (prevLoss - loss < convergence) break;
                prevLoss = loss;
            }
        }

        // Flatten into a single double[].
        double[] result = new double[1 + captured * rowWidth];
        result[0] = captured;
        for (int k = 0; k < captured; k++) {
            System.arraycopy(rows[k], 0, result, 1 + k * rowWidth, rowWidth);
        }
        return result;
    }

    /**
     * Closed-form optimal step size for one feature (goodAlpha from Java Maxent).
     *
     * Returns the log-ratio step that best reduces the regularised loss, or -lambda
     * as a fallback to drive the feature back toward zero.
     */
    static double goodAlpha(Feature f) {
        double piHat = f.getSampleExpectation(); // π̂  (target)
        double qBar  = f.getExpectation();        // q̄  (background)
        double W0    = 1.0 - qBar;               // complement of background mean
        double W1    = 1.0 - piHat;              // complement of sample mean
        double lam   = f.getLambda();
        double sigma = f.getSampleDeviation();

        // Guard: degenerate distributions → no update
        if (W0 < EPS || qBar < EPS) return 0.0;

        // Try positive step: α+ = log((π̂ - σ)*W0 / ((W1 + σ)*q̄))
        if (piHat - sigma > EPS) {
            double alpha = Math.log((piHat - sigma) * W0 / ((W1 + sigma) * qBar));
            if (Double.isFinite(alpha) && alpha + lam > 0.0) return alpha;
        }

        // Try negative step: α- = log((π̂ + σ)*W0 / ((W1 - σ)*q̄))
        if (W1 - sigma > EPS) {
            double alpha = Math.log((piHat + sigma) * W0 / ((W1 - sigma) * qBar));
            if (Double.isFinite(alpha) && alpha + lam < 0.0) return alpha;
        }

        // Fallback: drive lambda to zero
        return -lam;
    }

    /**
     * Dampens the raw step by the current iteration index.
     *
     * Mirrors reduceAlpha from density/Sequential.java (÷50 / ÷10 / ÷3 / ×1).
     */
    static double reduceAlpha(double alpha, int iter) {
        if (iter < 10) return alpha / 50.0;
        if (iter < 20) return alpha / 10.0;
        if (iter < 50) return alpha /  3.0;
        return alpha;
    }
}
