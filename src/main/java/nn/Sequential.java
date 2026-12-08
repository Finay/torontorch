package nn;

import tensor.Tensor;

import java.util.ArrayList;
import java.util.List;

/**
 * A container that applies its modules one after another.
 *
 * <p>The output of each module is the input of the next, and the output of the last module is the output of the
 * container. {@link #parameters()} returns the parameters of all modules in module order, so the weights of the
 * first layer come first; {@link #toFile(String)} and {@link #fromFile(String)} use that same order. A
 * {@code Sequential} is itself a {@link Module}, so containers can be nested. One without modules returns its input
 * unchanged and has no parameters.
 *
 * <p>Example, a classifier for 784 inputs and 10 classes:
 * <pre>{@code
 * Random random = new Random(0);
 * Module model = new Sequential(new Module[]{
 *         new Linear(784, 128, Device.CPU, random),
 *         new ReLU(),
 *         new Linear(128, 10, Device.CPU, random)
 * });
 * }</pre>
 *
 * @see Module
 */
public class Sequential extends Module {
    private Module[] modules;

    /**
     * Creates a container from the given modules.
     *
     * <p>The array is used as is, not copied, so it should not be modified afterwards. Using the same module twice
     * shares its weights, and its parameters then appear twice in {@link #parameters()}.
     *
     * @param modules the modules to apply, in order
     */
    public Sequential(Module[] modules) {
        this.modules = modules;
    }

    /**
     * Passes the input through every module in order.
     *
     * @param input the input of the first module
     * @return the output of the last module, or {@code input} itself if there are no modules
     */
    @Override
    public Tensor forward(Tensor input) {
        for (Module module : modules) {
            input = module.forward(input);
        }
        return input;
    }

    /**
     * Returns the parameters of all contained modules, concatenated in module order.
     *
     * @return a new list; modules without parameters contribute nothing
     */
    @Override
    public List<Tensor> parameters() {
        ArrayList<Tensor> params = new ArrayList<>();
        for (Module module : modules) {
            params.addAll(module.parameters());
        }
        return params;
    }
}
