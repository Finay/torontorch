package nn;

import tensor.Tensor;
import tensor.TensorOps;
import tensor.Device;

import java.util.List;
import java.util.Random;

/**
 * A fully connected layer that applies an affine transformation to each column of its input.
 *
 * <p>For an input {@code x} the output is {@code weights * x + bias}, where {@code weights} has shape
 * {@code [out_features, in_features]} and the bias {@code [out_features, 1]} is added to every column. The
 * columns of the input are independent examples, so a matrix of shape {@code [in_features, batch]} is transformed
 * into {@code [out_features, batch]} in one call. This differs from PyTorch, where examples are rows.
 *
 * <p>Both parameters require gradients. They are returned by {@link #parameters()} in the order weights, bias.
 * The weights are drawn from a normal distribution with mean 0 and standard deviation
 * {@code sqrt(2 / in_features)} (He initialization, suited to {@link ReLU} networks) and the bias starts at zero.
 *
 * <p>Example:
 * <pre>{@code
 * Linear layer = new Linear(3, 2, Device.CPU, new Random(42));
 * Tensor x = new Tensor(new int[]{3, 1}, new float[]{1f, 2f, 3f});
 * Tensor y = layer.forward(x);   // shape [2, 1]
 * }</pre>
 *
 * @see Sequential
 * @see Functions#cross_entropy_loss(Tensor, Tensor)
 */
public class Linear extends Module {
    /** The weight matrix, of shape {@code [out_features, in_features]}. */
    Tensor weights;

    /** The bias column, of shape {@code [out_features, 1]}. */
    Tensor bias;

    /**
     * Creates a layer whose weights are initialized from an unseeded random number generator.
     *
     * @param in_features  the number of rows of each input, that is the size of one example
     * @param out_features the number of rows of each output
     * @param device       the device on which the parameters are created
     * @see #Linear(int, int, Device, Random)
     */
    public Linear(int in_features, int out_features, Device device) {
        this(in_features, out_features, device, new Random());
    }

    /**
     * Creates a layer whose weights are initialized from the given random number generator.
     *
     * <p>Passing a seeded {@link Random}, for example {@code new Random(42)}, makes the initial weights
     * reproducible. The same generator can be shared by several layers.
     *
     * @param in_features  the number of rows of each input, that is the size of one example
     * @param out_features the number of rows of each output
     * @param device       the device on which the parameters are created
     * @param random       the source of the normally distributed initial weights
     */
    public Linear(int in_features, int out_features, Device device, Random random) {
        double std = Math.sqrt(2.0 / in_features);
        float[] w = new float[out_features * in_features];
        for (int i = 0; i < w.length; i++) {
            w[i] = (float) (random.nextGaussian() * std);
        }
        weights = new Tensor(new int[]{out_features, in_features}, w, device, true);
        bias = Tensor.zeroes(new int[]{out_features, 1}, device, true);
    }

    /**
     * Applies the layer to a matrix whose columns are the examples.
     *
     * <p>The bias is added to each column by multiplying it with a row of ones, so gradients with respect to the
     * bias are summed over all columns.
     *
     * @param input a 2-D tensor of shape {@code [in_features, batch]}; a single example is a column with
     *              {@code batch} equal to 1
     * @return a new tensor of shape {@code [out_features, batch]}
     * @throws RuntimeException if {@code input} is not a 2-D tensor with exactly {@code in_features} rows
     */
    @Override
    public Tensor forward(Tensor input) {
        int batch = input.getShape()[1];
        Tensor ones = Tensor.ones(new int[]{1, batch}, input.getDevice(), false);
        return TensorOps.add(TensorOps.matmul(weights, input), TensorOps.matmul(bias, ones));
    }

    /**
     * Returns the weights followed by the bias.
     *
     * @return a list of two tensors: weights of shape {@code [out_features, in_features]} and bias of shape
     *         {@code [out_features, 1]}
     */
    @Override
    public List<Tensor> parameters() {
        return List.of(weights, bias);
    }
}
