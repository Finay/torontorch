package nn;

import tensor.Tensor;

import java.util.List;

/**
 * The logarithm of the softmax function as a module with no parameters.
 *
 * <p>Every output is less than or equal to zero. The result is computed directly in log space, so it stays finite
 * for large inputs where taking the logarithm of a softmax would give negative infinity or {@code NaN}. As with
 * {@link Softmax}, the normalization runs over all elements of the input. See
 * {@link Functions#log_softmax(Tensor)}.
 *
 * @see Softmax
 */
public class LogSoftmax extends Module {
    /**
     * Computes the log-softmax of the input.
     *
     * @param input a tensor of scores
     * @return a new tensor of the same shape holding log-probabilities
     */
    @Override
    public Tensor forward(Tensor input) {
        return Functions.log_softmax(input);
    }

    /**
     * Returns an empty list: this module has no parameters.
     *
     * @return an empty list
     */
    @Override
    public List<Tensor> parameters() {
        return List.of();
    }
}
