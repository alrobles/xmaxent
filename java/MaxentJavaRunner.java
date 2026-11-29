/**
 * rJava entry point for the minimal Java Maxent reimplementation.
 *
 * Exposes two static methods that train a linear Maxent model and return the
 * training results as a flat double[] for easy consumption from R via rJava.
 *
 * Return layout for trainLinear1Var:
 *   [0]       lambda  (bio1 feature)
 *   [1]       entropy
 *   [2]       densityNormalizer
 *   [3]       lpNormalizer
 *   [4]       loss
 *   [5 .. 4+n] raw scores (capped at 1.0) for all n training points
 *
 * Return layout for trainLinear2Var:
 *   [0]       lambda1 (bio1 feature)
 *   [1]       lambda2 (bio12 feature)
 *   [2]       entropy
 *   [3]       densityNormalizer
 *   [4]       lpNormalizer
 *   [5]       loss
 *   [6 .. 5+n] raw scores (capped at 1.0) for all n training points
 */
public class MaxentJavaRunner {

    /** Prevent instantiation — all methods are static. */
    private MaxentJavaRunner() {}

    /**
     * Trains a single-variable (bio1) linear Maxent model.
     *
     * @param bio1    environmental values for all n points
     * @param flags   1 = presence, 0 = background (length n)
     * @param maxIter maximum optimizer iterations
     * @param convergence convergence threshold
     * @param beta    regularisation multiplier
     * @param minDeviation minimum sample deviation
     * @return flat double[] as described in the class javadoc
     */
    public static double[] trainLinear1Var(double[] bio1,
                                           int[]    flags,
                                           int      maxIter,
                                           double   convergence,
                                           double   beta,
                                           double   minDeviation) {
        int n = bio1.length;

        // Compute min/max over all background+presence points
        double min = bio1[0];
        double max = bio1[0];
        for (double v : bio1) {
            if (v < min) min = v;
            if (v > max) max = v;
        }

        LinearFeature  f  = new LinearFeature(bio1, "bio1", min, max);
        int[]          si = buildSampleIndices(flags);
        FeaturedSpace  x  = new FeaturedSpace(n, si, new Feature[]{ f });

        Sequential.run(x, maxIter, convergence, beta, minDeviation);

        double[] result = new double[5 + n];
        result[0] = f.getLambda();
        result[1] = x.getEntropy();
        result[2] = x.getDensityNormalizer();
        result[3] = x.getLpNormalizer();
        result[4] = x.getLoss();

        for (int i = 0; i < n; i++) {
            double raw = x.predictRaw(new double[]{ f.eval(i) });
            if (raw > 1.0) raw = 1.0;
            result[5 + i] = raw;
        }
        return result;
    }

    /**
     * Trains a two-variable (bio1 + bio12) linear Maxent model.
     *
     * @param bio1    environmental values for variable 1, length n
     * @param bio12   environmental values for variable 2, length n
     * @param flags   1 = presence, 0 = background (length n)
     * @param maxIter maximum optimizer iterations
     * @param convergence convergence threshold
     * @param beta    regularisation multiplier
     * @param minDeviation minimum sample deviation
     * @return flat double[] as described in the class javadoc
     */
    public static double[] trainLinear2Var(double[] bio1,
                                           double[] bio12,
                                           int[]    flags,
                                           int      maxIter,
                                           double   convergence,
                                           double   beta,
                                           double   minDeviation) {
        int n = bio1.length;

        // Compute min/max for bio1
        double min1 = bio1[0];
        double max1 = bio1[0];
        for (double v : bio1) {
            if (v < min1) min1 = v;
            if (v > max1) max1 = v;
        }

        // Compute min/max for bio12
        double min2 = bio12[0];
        double max2 = bio12[0];
        for (double v : bio12) {
            if (v < min2) min2 = v;
            if (v > max2) max2 = v;
        }

        LinearFeature  f1 = new LinearFeature(bio1,  "bio1",  min1, max1);
        LinearFeature  f2 = new LinearFeature(bio12, "bio12", min2, max2);
        int[]          si = buildSampleIndices(flags);
        FeaturedSpace  x  = new FeaturedSpace(n, si, new Feature[]{ f1, f2 });

        Sequential.run(x, maxIter, convergence, beta, minDeviation);

        double[] result = new double[6 + n];
        result[0] = f1.getLambda();
        result[1] = f2.getLambda();
        result[2] = x.getEntropy();
        result[3] = x.getDensityNormalizer();
        result[4] = x.getLpNormalizer();
        result[5] = x.getLoss();

        for (int i = 0; i < n; i++) {
            double raw = x.predictRaw(new double[]{ f1.eval(i), f2.eval(i) });
            if (raw > 1.0) raw = 1.0;
            result[6 + i] = raw;
        }
        return result;
    }

    /**
     * Trains a single-variable (bio1) linear Maxent model and returns a
     * per-iteration trajectory at the requested checkpoint iterations.
     *
     * Uses the simplified goodAlpha / reduceAlpha Sequential optimizer.
     *
     * Return layout:
     *   result[0]            = K  (number of checkpoints actually captured)
     *   For checkpoint k = 0..K-1 (row width = 3 + 1 feature = 4):
     *     result[1 + k*4 + 0] = completed iteration (1-based)
     *     result[1 + k*4 + 1] = loss
     *     result[1 + k*4 + 2] = entropy
     *     result[1 + k*4 + 3] = lambda (bio1 feature)
     *
     * @param bio1        environmental values for all n points
     * @param flags       1 = presence, 0 = background (length n)
     * @param maxIter     maximum optimizer iterations
     * @param convergence convergence threshold
     * @param beta        regularisation multiplier
     * @param minDeviation minimum sample deviation
     * @param checkpoints sorted array of 1-based iteration indices to capture
     * @return flat double[] as described above
     */
    public static double[] trainLinear1VarTrajectory(double[] bio1,
                                                     int[]    flags,
                                                     int      maxIter,
                                                     double   convergence,
                                                     double   beta,
                                                     double   minDeviation,
                                                     int[]    checkpoints) {
        double min = bio1[0], max = bio1[0];
        for (double v : bio1) { if (v < min) min = v; if (v > max) max = v; }

        LinearFeature  f  = new LinearFeature(bio1, "bio1", min, max);
        int[]          si = buildSampleIndices(flags);
        FeaturedSpace  x  = new FeaturedSpace(bio1.length, si, new Feature[]{ f });

        return Sequential.runWithTrajectory(x, maxIter, convergence, beta, minDeviation, checkpoints);
    }

    /**
     * Trains a two-variable (bio1 + bio12) linear Maxent model and returns a
     * per-iteration trajectory at the requested checkpoint iterations.
     *
     * Uses the simplified goodAlpha / reduceAlpha Sequential optimizer.
     *
     * Return layout:
     *   result[0]            = K  (number of checkpoints actually captured)
     *   For checkpoint k = 0..K-1 (row width = 3 + 2 features = 5):
     *     result[1 + k*5 + 0] = completed iteration (1-based)
     *     result[1 + k*5 + 1] = loss
     *     result[1 + k*5 + 2] = entropy
     *     result[1 + k*5 + 3] = lambda (bio1 feature)
     *     result[1 + k*5 + 4] = lambda (bio12 feature)
     *
     * @param bio1        environmental values for variable 1, length n
     * @param bio12       environmental values for variable 2, length n
     * @param flags       1 = presence, 0 = background (length n)
     * @param maxIter     maximum optimizer iterations
     * @param convergence convergence threshold
     * @param beta        regularisation multiplier
     * @param minDeviation minimum sample deviation
     * @param checkpoints sorted array of 1-based iteration indices to capture
     * @return flat double[] as described above
     */
    public static double[] trainLinear2VarTrajectory(double[] bio1,
                                                     double[] bio12,
                                                     int[]    flags,
                                                     int      maxIter,
                                                     double   convergence,
                                                     double   beta,
                                                     double   minDeviation,
                                                     int[]    checkpoints) {
        double min1 = bio1[0],  max1 = bio1[0];
        for (double v : bio1)  { if (v < min1) min1 = v; if (v > max1) max1 = v; }
        double min2 = bio12[0], max2 = bio12[0];
        for (double v : bio12) { if (v < min2) min2 = v; if (v > max2) max2 = v; }

        LinearFeature  f1 = new LinearFeature(bio1,  "bio1",  min1, max1);
        LinearFeature  f2 = new LinearFeature(bio12, "bio12", min2, max2);
        int[]          si = buildSampleIndices(flags);
        FeaturedSpace  x  = new FeaturedSpace(bio1.length, si, new Feature[]{ f1, f2 });

        return Sequential.runWithTrajectory(x, maxIter, convergence, beta, minDeviation, checkpoints);
    }

    // -----------------------------------------------------------------------
    // Asymmetric-fixture trajectory helpers (Phase D golden generation)
    // -----------------------------------------------------------------------

    /**
     * Trains the asymmetric 10×10 fixture with linear + quadratic features
     * (L+Q, 4 features) and returns a per-iteration trajectory at the
     * requested checkpoint iterations.
     *
     * Fixture definition:
     *   bio1_raw(r, c) = 10 + c + 2*r  (range 10..37, pre-scaled to [0,1])
     *   bio2_raw(r, c) = 100 + 50*c + 10*r  (range 100..640, pre-scaled to [0,1])
     * Feature order (matches Runner.java quadratic branch):
     *   0: bio1      (LinearFeature,    min=0 max=1 on pre-scaled values)
     *   1: bio1^2    (QuadraticFeature, min=0 max=1)
     *   2: bio2      (LinearFeature,    min=0 max=1)
     *   3: bio2^2    (QuadraticFeature, min=0 max=1)
     * beta_lq = 0.8 (Runner.java schedule for n=10, quadratic=true).
     *
     * Return layout: same as trainLinear1VarTrajectory (row width = 3 + 4).
     *
     * @param checkpoints sorted array of 1-based iteration indices to capture
     * @return flat double[] as described in trainLinear1VarTrajectory javadoc
     */
    public static double[] trainAsymLQTrajectory(int[] checkpoints) {
        final int nrows = 10, ncols = 10, n = nrows * ncols;

        double[] bio1 = buildAsymPrescaled(nrows, ncols, true);
        double[] bio2 = buildAsymPrescaled(nrows, ncols, false);

        LinearFeature    lf0  = new LinearFeature   (bio1, "bio1",   0.0, 1.0);
        QuadraticFeature sqf0 = new QuadraticFeature(bio1, "bio1^2", 0.0, 1.0);
        LinearFeature    lf1  = new LinearFeature   (bio2, "bio2",   0.0, 1.0);
        QuadraticFeature sqf1 = new QuadraticFeature(bio2, "bio2^2", 0.0, 1.0);

        int[]         si = buildAsymSampleIndices(ncols);
        FeaturedSpace x  = new FeaturedSpace(n, si,
                new Feature[]{ lf0, sqf0, lf1, sqf1 });

        // beta_lq for n=10 with quadratic=true: 0.8
        return Sequential.runWithTrajectory(x, 500, 0.0, 0.8, 0.001, checkpoints);
    }

    /**
     * Trains the asymmetric 10×10 fixture with linear + quadratic + product
     * features (L+Q+P, 5 features) and returns a per-iteration trajectory at
     * the requested checkpoint iterations.
     *
     * Feature order (matches Runner.java product branch):
     *   0: bio1      (LinearFeature,    min=0 max=1)
     *   1: bio1^2    (QuadraticFeature, min=0 max=1)
     *   2: bio2      (LinearFeature,    min=0 max=1)
     *   3: bio2^2    (QuadraticFeature, min=0 max=1)
     *   4: bio1*bio2 (ProductFeature,   min1=0 max1=1 min2=0 max2=1)
     * beta_lqp = 1.6 (Runner.java schedule for n=10, product=true). The higher
     * value reflects that product features add a cross-variable interaction term
     * that requires stronger regularization; Runner.java uses separate multiplier
     * schedules for the quadratic-only and product cases.
     *
     * Return layout: same as trainLinear1VarTrajectory (row width = 3 + 5).
     *
     * @param checkpoints sorted array of 1-based iteration indices to capture
     * @return flat double[] as described in trainLinear1VarTrajectory javadoc
     */
    public static double[] trainAsymLQPTrajectory(int[] checkpoints) {
        final int nrows = 10, ncols = 10, n = nrows * ncols;

        double[] bio1 = buildAsymPrescaled(nrows, ncols, true);
        double[] bio2 = buildAsymPrescaled(nrows, ncols, false);

        LinearFeature    lf0  = new LinearFeature   (bio1, "bio1",     0.0, 1.0);
        QuadraticFeature sqf0 = new QuadraticFeature(bio1, "bio1^2",   0.0, 1.0);
        LinearFeature    lf1  = new LinearFeature   (bio2, "bio2",     0.0, 1.0);
        QuadraticFeature sqf1 = new QuadraticFeature(bio2, "bio2^2",   0.0, 1.0);
        ProductFeature   pf01 = new ProductFeature  (bio1, bio2,
                "bio1*bio2", 0.0, 1.0, 0.0, 1.0);

        int[]         si = buildAsymSampleIndices(ncols);
        FeaturedSpace x  = new FeaturedSpace(n, si,
                new Feature[]{ lf0, sqf0, lf1, sqf1, pf01 });

        // beta_lqp for n=10 with product=true: 1.6
        return Sequential.runWithTrajectory(x, 500, 0.0, 1.6, 0.001, checkpoints);
    }

    /**
     * Builds the pre-scaled bio1 or bio2 vector for the 10×10 asymmetric fixture.
     *
     * bio1_raw(r, c) = 10 + c + 2*r  (range 10..37)
     * bio2_raw(r, c) = 100 + 50*c + 10*r  (range 100..640)
     * Pre-scaling: (value - min) / (max - min).
     *
     * @param nrows   number of rows (10)
     * @param ncols   number of columns (10)
     * @param isBio1  true for bio1, false for bio2
     * @return pre-scaled double[] of length nrows*ncols in row-major order
     */
    private static double[] buildAsymPrescaled(int nrows, int ncols, boolean isBio1) {
        int n = nrows * ncols;
        double[] raw = new double[n];
        double mn = Double.POSITIVE_INFINITY;
        double mx = Double.NEGATIVE_INFINITY;
        for (int r = 0; r < nrows; r++) {
            for (int c = 0; c < ncols; c++) {
                double v = isBio1
                        ? (10.0 + c + 2.0 * r)
                        : (100.0 + 50.0 * c + 10.0 * r);
                raw[r * ncols + c] = v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        }
        double sc = (mx == mn) ? 1.0 : (mx - mn);
        double[] out = new double[n];
        for (int i = 0; i < n; i++) out[i] = (raw[i] - mn) / sc;
        return out;
    }

    /**
     * Returns the 0-based sample indices for the 10×10 asymmetric fixture.
     * The 10 occurrences are clustered in rows 6..9, cols 7..9.
     *
     * @param ncols number of columns (10)
     * @return 0-based sample index array
     */
    private static int[] buildAsymSampleIndices(int ncols) {
        return new int[]{
            6 * ncols + 8,
            7 * ncols + 7,
            7 * ncols + 8,
            7 * ncols + 9,
            8 * ncols + 7,
            8 * ncols + 8,
            8 * ncols + 9,
            9 * ncols + 7,
            9 * ncols + 8,
            9 * ncols + 9,
        };
    }

    /**
     * Converts a flags array (1 = presence) into a 0-based index array of
     * presence locations, matching the sampleIndices convention in FeaturedSpace.
     */
    private static int[] buildSampleIndices(int[] flags) {
        int count = 0;
        for (int flag : flags) {
            if (flag == 1) count++;
        }
        int[] indices = new int[count];
        int   pos     = 0;
        for (int i = 0; i < flags.length; i++) {
            if (flags[i] == 1) indices[pos++] = i;
        }
        return indices;
    }
}
