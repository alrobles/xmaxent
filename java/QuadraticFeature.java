/**
 * Quadratic feature for the minimal Java Maxent reimplementation.
 *
 * Ports density/SquareFeature.java from Java Maxent 3.4.4.
 * eval(i) returns ((values[i] - min) / (max - min))^2, or 0 when min == max.
 */
public class QuadraticFeature implements Feature {

    private final double[] values;
    private final String name;
    private final double min;
    private final double max;

    private double lambda;
    private double expectation;
    private double sampleExpectation;
    private double sampleDeviation;

    public QuadraticFeature(double[] values, String name, double min, double max) {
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
        double linear_val = (values[i] - min) / (max - min);
        return linear_val * linear_val;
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
