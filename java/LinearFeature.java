/**
 * Linear feature for the minimal Java Maxent reimplementation.
 *
 * Ports density/LinearFeature.java from Java Maxent 3.4.4.
 * eval(i) returns (values[i] - min) / (max - min), or 0 when min == max.
 * evalFromEnv(v) applies the same formula and clamps the result to [0, 1].
 */
public class LinearFeature implements Feature {

    private final double[] values;
    private final String name;
    private final double min;
    private final double max;

    private double lambda;
    private double expectation;
    private double sampleExpectation;
    private double sampleDeviation;

    public LinearFeature(double[] values, String name, double min, double max) {
        this.values = values;
        this.name = name;
        this.min = min;
        this.max = max;
        this.lambda = 0.0;
        this.expectation = 0.0;
        this.sampleExpectation = 0.0;
        this.sampleDeviation = 0.0;
    }

    @Override
    public double eval(int i) {
        if (min == max) return 0.0;
        return (values[i] - min) / (max - min);
    }

    public double evalFromEnv(double v) {
        if (min == max) return 0.0;
        double result = (v - min) / (max - min);
        if (result < 0.0) result = 0.0;
        if (result > 1.0) result = 1.0;
        return result;
    }

    @Override
    public String getName() { return name; }

    @Override
    public double getLambda() { return lambda; }

    @Override
    public void setLambda(double lambda) { this.lambda = lambda; }

    @Override
    public void increaseLambda(double delta) { this.lambda += delta; }

    @Override
    public double getMin() { return min; }

    @Override
    public double getMax() { return max; }

    @Override
    public double getExpectation() { return expectation; }

    @Override
    public void setExpectation(double expectation) { this.expectation = expectation; }

    @Override
    public double getSampleExpectation() { return sampleExpectation; }

    @Override
    public void setSampleExpectation(double sampleExpectation) {
        this.sampleExpectation = sampleExpectation;
    }

    @Override
    public double getSampleDeviation() { return sampleDeviation; }

    @Override
    public void setSampleDeviation(double sampleDeviation) {
        this.sampleDeviation = sampleDeviation;
    }
}
