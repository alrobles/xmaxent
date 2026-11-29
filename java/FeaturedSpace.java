/**
 * FeaturedSpace for the minimal Java Maxent reimplementation.
 *
 * Ports density/FeaturedSpace.java from Java Maxent 3.4.4, retaining only
 * the parts required for training with the Sequential optimizer and for
 * computing raw output scores (used by MaxentJavaRunner).
 */
public class FeaturedSpace {

    // -----------------------------------------------------------------------
    // Inner classes (ported from FeaturedSpace.java inner types)
    // -----------------------------------------------------------------------

    /** Statistics computed from sample observations for one feature. */
    static class SampleInfo {
        final double avg;
        final double std;
        final double min;
        final double max;
        final int sampleCnt;

        SampleInfo(double avg, double std, double min, double max, int sampleCnt) {
            this.avg = avg;
            this.std = std;
            this.min = min;
            this.max = max;
            this.sampleCnt = sampleCnt;
        }
    }

    /**
     * Confidence interval around the sample expectation.
     *
     * When sampleCnt == 0 the interval covers the full feature range [min, max].
     * Otherwise, the half-width is beta / sqrt(n) * std, capped at 0.5*(max-min).
     */
    static class Interval {
        final double low;
        final double high;

        Interval(SampleInfo si, double beta) {
            if (si.sampleCnt == 0) {
                this.low  = si.min;
                this.high = si.max;
            } else {
                double scale = (beta / Math.sqrt(si.sampleCnt)) * si.std;
                this.low  = si.avg - scale;
                this.high = si.avg + scale;
            }
        }

        double mid() { return 0.5 * (low + high); }
        double dev() { return 0.5 * (high - low); }
    }

    // -----------------------------------------------------------------------
    // Fields
    // -----------------------------------------------------------------------

    private final int numPoints;
    private final int[] sampleIndices;
    private final Feature[] features;
    private final double[] density;
    private final double[] linearPredictor;

    private double lpNormalizer;
    private double densityNormalizer;
    private double entropy;

    // -----------------------------------------------------------------------
    // Constructor
    // -----------------------------------------------------------------------

    public FeaturedSpace(int numPoints, int[] sampleIndices, Feature[] features) {
        this.lpNormalizer      = 0.0;
        this.densityNormalizer = 0.0;
        this.entropy           = -1.0;
        this.numPoints         = numPoints;
        this.sampleIndices     = sampleIndices;
        this.features          = features;
        this.density           = new double[numPoints];
        this.linearPredictor   = new double[numPoints];
        setLinearPredictor();
        setDensity();
    }

    // -----------------------------------------------------------------------
    // Internal update methods
    // -----------------------------------------------------------------------

    /** Recomputes linearPredictor[i] = sum_j lambda_j * f_j(i), then updates lpNormalizer. */
    public void setLinearPredictor() {
        for (int i = 0; i < numPoints; i++) {
            linearPredictor[i] = 0.0;
        }
        for (Feature f : features) {
            double lam = f.getLambda();
            if (lam == 0.0) continue;
            for (int i = 0; i < numPoints; i++) {
                linearPredictor[i] += lam * f.eval(i);
            }
        }
        setLpNormalizer();
    }

    /** Sets lpNormalizer = max_i linearPredictor[i]. */
    private void setLpNormalizer() {
        if (numPoints == 0) {
            lpNormalizer = 0.0;
            return;
        }
        lpNormalizer = linearPredictor[0];
        for (int i = 1; i < numPoints; i++) {
            if (linearPredictor[i] > lpNormalizer) {
                lpNormalizer = linearPredictor[i];
            }
        }
    }

    /**
     * Recomputes density[i] = exp(LP[i] - LPN), densityNormalizer = sum density,
     * and updates each feature's background expectation = sum(density * f) / Z.
     * Resets entropy cache to -1.
     */
    public void setDensity() {
        densityNormalizer = 0.0;
        for (int i = 0; i < numPoints; i++) {
            double d = Math.exp(linearPredictor[i] - lpNormalizer);
            density[i] = d;
            densityNormalizer += d;
        }
        if (densityNormalizer > 0.0) {
            for (Feature f : features) {
                double exp = 0.0;
                for (int i = 0; i < numPoints; i++) {
                    exp += density[i] * f.eval(i);
                }
                f.setExpectation(exp / densityNormalizer);
            }
        }
        entropy = -1.0;
    }

    // -----------------------------------------------------------------------
    // Training helpers called by Sequential
    // -----------------------------------------------------------------------

    /**
     * Increments lambda_j by alpha, updates linearPredictor and lpNormalizer
     * incrementally, then recomputes density and expectations.
     */
    public void increaseFeatureLambda(int j, double alpha) {
        if (alpha == 0.0) return;
        Feature f = features[j];
        f.increaseLambda(alpha);
        for (int i = 0; i < numPoints; i++) {
            linearPredictor[i] += alpha * f.eval(i);
            if (linearPredictor[i] > lpNormalizer) {
                lpNormalizer = linearPredictor[i];
            }
        }
        setDensity();
    }

    /**
     * Computes sample expectations and deviations for every feature using an
     * interval of width beta / sqrt(n) * std around the sample mean, floored
     * at minDeviation.
     */
    public void setSampleExpectations(double beta, double minDeviation) {
        for (Feature f : features) {
            SampleInfo si       = getSampleInfo(f);
            Interval   interval = new Interval(si, beta);
            f.setSampleExpectation(interval.mid());
            double dev = interval.dev();
            if (dev < minDeviation) dev = minDeviation;
            f.setSampleDeviation(dev);
        }
    }

    /**
     * Computes per-feature sample statistics (mean, std, min, max, count).
     *
     * When n_samples > 1 the standard deviation uses Bessel's correction and
     * is capped at 0.5*(max-min).
     */
    private SampleInfo getSampleInfo(Feature f) {
        double fmin = Double.POSITIVE_INFINITY;
        double fmax = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < numPoints; i++) {
            double v = f.eval(i);
            if (v < fmin) fmin = v;
            if (v > fmax) fmax = v;
        }

        double sum   = 0.0;
        double sumSq = 0.0;
        int    n     = sampleIndices.length;
        for (int idx : sampleIndices) {
            double v = f.eval(idx);
            sum   += v;
            sumSq += v * v;
        }

        double avg, std;
        if (n == 0) {
            avg = (fmin + fmax) / 2.0;
            std = 0.5 * (fmax - fmin);
        } else if (n == 1) {
            avg = sum;
            std = 0.5 * (fmax - fmin);
        } else {
            avg = sum / n;
            double var = sumSq / n - avg * avg;
            if (var < 0.0) var = 0.0;
            std = Math.sqrt(var * n / (n - 1));
            double halfRange = 0.5 * (fmax - fmin);
            if (std > halfRange) std = halfRange;
        }
        return new SampleInfo(avg, std, fmin, fmax, n);
    }

    // -----------------------------------------------------------------------
    // Objective / diagnostic
    // -----------------------------------------------------------------------

    /** Regularised log-loss: LPN - sum(lambda * piHat) + log(Z). */
    public double getLoss() {
        double loss = lpNormalizer;
        for (Feature f : features) {
            loss -= f.getLambda() * f.getSampleExpectation();
        }
        loss += Math.log(densityNormalizer);
        return loss;
    }

    /** Shannon entropy of the density distribution: -sum(w * log(w)). Cached. */
    public double getEntropy() {
        if (entropy >= 0.0) return entropy;
        entropy = 0.0;
        for (int i = 0; i < numPoints; i++) {
            double w = density[i] / densityNormalizer;
            if (w > 0.0) {
                entropy += -w * Math.log(w);
            }
        }
        return entropy;
    }

    /**
     * Computes raw Maxent output for a feature-value vector:
     * exp(sum(lambda * fval) - LPN) / Z.
     */
    public double predictRaw(double[] fvals) {
        double lp = 0.0;
        for (int j = 0; j < features.length; j++) {
            lp += features[j].getLambda() * fvals[j];
        }
        return Math.exp(lp - lpNormalizer) / densityNormalizer;
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    public double getDensityNormalizer() { return densityNormalizer; }
    public double getLpNormalizer()      { return lpNormalizer; }
    public int    getNumFeatures()       { return features.length; }
    public Feature getFeature(int j)    { return features[j]; }
}
