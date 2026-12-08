package nn;

import tensor.Tensor;

import java.util.List;

/**
 * The rectified linear unit activation, {@code max(0, x)}, as a module with no parameters.
 *
 * <p>It exists so the function can be placed inside a {@link Sequential}. The gradient passes through where the
 * input is greater than zero and is zero elsewhere.
 *
 * @see Functions#relu(Tensor)
 */
public class ReLU extends Module {
    /**
     * Applies {@code max(0, x)} to every element.
     *
     * @param input a tensor of any shape
     * @return a new tensor of the same shape
     */
    @Override
    public Tensor forward(Tensor input) {
        return Functions.relu(input);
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
