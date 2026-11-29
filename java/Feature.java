/**
 * Feature interface for the minimal Java Maxent reimplementation.
 *
 * Mirrors density/Feature.java from Java Maxent 3.4.4, exposing only the
 * methods required by FeaturedSpace and Sequential.
 */
interface Feature {
    double eval(int i);
    String getName();
    double getLambda();
    void setLambda(double lambda);
    void increaseLambda(double delta);
    double getMin();
    double getMax();
    double getExpectation();
    void setExpectation(double expectation);
    double getSampleExpectation();
    void setSampleExpectation(double sampleExpectation);
    double getSampleDeviation();
    void setSampleDeviation(double sampleDeviation);
}
