package nn;

import tensor.Tensor;
import nn.Functions;

import java.util.List;

/**
 * The softmax function as a module with no parameters.
 *
 * <p>Turns scores into probabilities that are positive and sum to one. The sum runs over <em>all</em> elements of
 * the input, not along an axis, so a tensor with several columns is normalized as one long vector. Apply it to one
 * column at a time. See {@link Functions#softmax(Tensor)} for the numerical details.
 *
 * <p>Do not feed the output to {@link Functions#cross_entropy_loss(Tensor, Tensor)}, which expects raw scores
 * and applies a log-softmax itself.
 *
 * @see LogSoftmax
 */
public class Softmax extends Module {
    /**
     * Computes the softmax of the input.
     *
     * @param input a tensor of scores
     * @return a new tensor of the same shape whose elements sum to one
     */
    @Override
    public Tensor forward(Tensor input) {
        return Functions.softmax(input);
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
