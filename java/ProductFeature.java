/**
 * Product (interaction) feature for the minimal Java Maxent reimplementation.
 *
 * Ports density/ProductFeature.java from Java Maxent 3.4.4.
 * eval(i) returns v1 * v2 where v1 = (values1[i] - min1) / (max1 - min1)
 * and v2 = (values2[i] - min2) / (max2 - min2).
 */
public class ProductFeature implements Feature {

    private final double[] values1;
    private final double[] values2;
    private final String name;
    private final double min1;
    private final double max1;
    private final double min2;
    private final double max2;

    private double lambda;
    private double expectation;
    private double sampleExpectation;
    private double sampleDeviation;

    public ProductFeature(double[] values1, double[] values2,
                          String name,
                          double min1, double max1,
                          double min2, double max2) {
        this.values1 = values1;
        this.values2 = values2;
        this.name = name;
        this.min1 = min1;
        this.max1 = max1;
        this.min2 = min2;
        this.max2 = max2;
        this.lambda = 0.0;
        this.expectation = 0.0;
        this.sampleExpectation = 0.0;
        this.sampleDeviation = 0.0;
    }

    @Override
    public double eval(int i) {
        double v1 = (min1 == max1) ? 0.0 : (values1[i] - min1) / (max1 - min1);
        double v2 = (min2 == max2) ? 0.0 : (values2[i] - min2) / (max2 - min2);
        return v1 * v2;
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
    public double getMin() { return min1; }

    @Override
    public double getMax() { return max1; }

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
