package nn;

import tensor.Tensor;
import tensor.TensorOps;
import tensor.Device;

/**
 * Stateless functions for building models and losses, the counterpart of PyTorch's {@code torch.nn.functional}.
 *
 * <p>Every method returns a new tensor and records the operations it performs, so gradients flow through them
 * when an input requires gradients. The names keep PyTorch's {@code snake_case} spelling.
 *
 * <p>The normalizing functions ({@link #softmax(Tensor)}, {@link #log_softmax(Tensor)} and
 * {@link #cross_entropy_loss(Tensor, Tensor)}) treat the whole tensor as one vector: sums run over <em>all</em>
 * elements, there is no axis argument. Pass one example at a time, for example a {@code [classes, 1]} column.
 */
public class Functions {
    /**
     * Computes the mean squared error between predictions and targets.
     *
     * <p>The result is {@code mean((target - pred)^2)} over all elements. Gradients flow to {@code pred}, and to
     * {@code target} if it requires gradients.
     *
     * @param pred   the predicted values
     * @param target the expected values, with the same shape as {@code pred}
     * @return a tensor of shape {@code [1]} holding the loss
     * @throws IllegalArgumentException if the shapes of {@code pred} and {@code target} differ
     */
    public static Tensor mse_loss(Tensor pred, Tensor target) {
        Tensor d = TensorOps.subtract(target, pred);
        return TensorOps.mean(TensorOps.multiply(d, d));
    }

    /**
     * Computes the softmax of a tensor: {@code exp(x_i) / sum_j exp(x_j)}.
     *
     * <p>The largest element is subtracted before exponentiation, which does not change the result but prevents
     * overflow, so inputs such as {@code [1000, 1000]} are handled. The outputs are positive and sum to one over
     * all elements of the tensor.
     *
     * @param input the scores; it is not modified
     * @return a new tensor of the same shape holding probabilities
     */
    public static Tensor softmax(Tensor input) {
        float[] z = input.getStorage().toHostArray();
        float max = z[0];
        for (float v : z) {
            max = Math.max(max, v);
        }

        Tensor shift = TensorOps.broadcast(input.getShape(), new Tensor(max));
        Tensor exp = TensorOps.exp(TensorOps.subtract(input, shift));
        Tensor sum = TensorOps.dot(exp, Tensor.ones(input.getShape(), input.getDevice(), false));
        return TensorOps.divide(exp, TensorOps.broadcast(input.getShape(), sum));
    }

    /**
     * Computes the logarithm of the softmax of a tensor in a numerically stable way.
     *
     * <p>The result is {@code z_i - max(z) - log(sum_j exp(z_j - max(z)))}. No probability is ever formed, so the
     * output stays finite where {@code log(softmax(z))} would underflow to negative infinity. Every element of the
     * result is less than or equal to zero.
     *
     * @param z the scores; it is not modified
     * @return a new tensor of the same shape holding log-probabilities
     */
    public static Tensor log_softmax(Tensor z) {
        float[] v = z.getStorage().toHostArray();
        float max = v[0];
        for (float x : v) {
            max = Math.max(max, x);
        }

        Tensor shifted = TensorOps.subtract(z, TensorOps.broadcast(z.getShape(), new Tensor(max)));
        Tensor sum = TensorOps.dot(TensorOps.exp(shifted),
                Tensor.ones(z.getShape(), z.getDevice(), false));
        return TensorOps.subtract(shifted,
                TensorOps.broadcast(z.getShape(), TensorOps.log(sum)));
    }

    /**
     * Computes the cross-entropy loss of one example from raw class scores.
     *
     * <p>The loss is {@code -sum_i target_i * log_softmax(z)_i}. It is zero for a perfect, certain prediction and
     * large for a confident wrong one. The log-softmax is built in, so pass the raw scores (logits), not the output
     * of {@link #softmax(Tensor)}. Large score differences give a finite loss, not {@code NaN}. The gradient with
     * respect to {@code z} is {@code softmax(z) - target}.
     *
     * <p>Example for a three-class problem whose true class is 2:
     * <pre>{@code
     * Tensor logits = new Tensor(new int[]{3, 1}, new float[]{1f, 2f, 3f}, true);
     * Tensor target = new Tensor(new int[]{3, 1}, new float[]{0f, 0f, 1f});
     * Tensor loss = Functions.cross_entropy_loss(logits, target);   // [0.4076]
     * loss.backward();
     * }</pre>
     *
     * @param z      the raw scores for one example, for example a {@code [classes, 1]} column
     * @param target the expected distribution over classes, usually one-hot, with the same shape as {@code z}
     * @return a tensor of shape {@code [1]} holding the loss
     * @throws IllegalArgumentException if the shapes of {@code z} and {@code target} differ
     * @see #one_hot(int, int[], Device, Boolean)
     */
    public static Tensor cross_entropy_loss(Tensor z, Tensor target) {
        return TensorOps.multiply(TensorOps.dot(target, log_softmax(z)), new Tensor(-1f));
    }

    /**
     * Creates a one-hot or multi-hot vector.
     *
     * <p>The result has length {@code size} and is {@code 1} at every position listed in {@code indexes} and
     * {@code 0} elsewhere. It is one-dimensional, shape {@code [size]}. To use it as a target for scores of shape
     * {@code [size, 1]}, build a {@code [size, 1]} tensor yourself, because
     * {@link #cross_entropy_loss(Tensor, Tensor)} needs equal shapes.
     *
     * @param size          the length of the vector; must be positive
     * @param indexes       the positions to set to one, each in the range 0 (inclusive) to {@code size} (exclusive);
     *                      may be empty
     * @param device        the device on which to create the tensor
     * @param requires_grad whether the tensor tracks gradients
     * @return a new tensor of shape {@code [size]}
     * @throws IllegalArgumentException       if {@code size} is not positive
     * @throws ArrayIndexOutOfBoundsException if an index is negative or not less than {@code size}
     */
    public static Tensor one_hot(int size, int[] indexes, Device device, Boolean requires_grad) {
        Tensor t = Tensor.zeroes(new int[]{size}, device, requires_grad);
        for (int idx : indexes) {
            t.set(new int[]{idx}, 1f);
        }
        return t;
    }

    /**
     * Applies {@code max(0, x)} to every element.
     *
     * <p>Equivalent to {@link TensorOps#relu(Tensor)}; provided so all common functions are available from one
     * class.
     *
     * @param input a tensor of any shape
     * @return a new tensor of the same shape
     * @see ReLU
     */
    public static Tensor relu(Tensor input) {
        return TensorOps.relu(input);
    }
}
