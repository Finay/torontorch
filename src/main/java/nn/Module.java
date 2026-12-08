package nn;

import java.io.IOException;
import java.io.BufferedOutputStream;
import java.io.FileOutputStream;
import java.io.BufferedInputStream;
import java.io.FileInputStream;
import java.util.List;

import tensor.Tensor;

/**
 * Base class for neural-network layers and models.
 *
 * <p>A module turns an input {@link Tensor} into an output tensor with {@link #forward(Tensor)}, and exposes the
 * tensors it learns through {@link #parameters()}. Subclasses build their output from
 * {@link tensor.TensorOps TensorOps} operations so that gradients flow back to the parameters automatically.
 *
 * <p>A module can save and load its parameters with {@link #toFile(String)} and {@link #fromFile(String)}.
 * The file holds the parameters one after another, in the order returned by {@link #parameters()}, using the
 * format of {@link Tensor#save(java.io.OutputStream)}: big-endian {@code float} values with no shape information.
 * A module can therefore only be loaded from a file written by a module with the same architecture.
 *
 * <p>Example of a custom module:
 * <pre>{@code
 * public class Scale extends Module {
 *     private final Tensor factor = new Tensor(new int[]{1}, new float[]{3f}, true);
 *
 *     public Tensor forward(Tensor input) {
 *         return TensorOps.multiply(input, TensorOps.broadcast(input.getShape(), factor));
 *     }
 *
 *     public List<Tensor> parameters() {
 *         return List.of(factor);
 *     }
 * }
 * }</pre>
 *
 * <p>Refer to this class as {@code nn.Module} or import it explicitly: a wildcard import of {@code nn.*} is
 * ambiguous because {@link java.lang.Module} is always in scope.
 *
 * @see Sequential
 * @see Linear
 */
public abstract class Module {
    /**
     * Computes the output of this module for the given input.
     *
     * <p>Operations performed here are recorded for automatic differentiation when any tensor involved requires
     * gradients, so calling {@link Tensor#backward()} on the result fills in the gradients of the parameters.
     *
     * @param input the input tensor; the required shape depends on the module
     * @return a new tensor holding the result
     */
    public abstract Tensor forward(Tensor input);

    /**
     * Returns the tensors this module learns.
     *
     * <p>The order is fixed and is part of the file format used by {@link #toFile(String)}. The returned tensors are
     * the module's own, not copies, so changing their values changes the module. Modules without parameters return
     * an empty list.
     *
     * @return the parameters of this module, in a stable order
     */
    public abstract List<Tensor> parameters();

    /**
     * Writes all parameters to a file, replacing it if it already exists.
     *
     * <p>Each tensor from {@link #parameters()} is written in order with {@link Tensor#save(java.io.OutputStream)},
     * so the file size is four bytes times the total number of parameter values.
     *
     * @param path the path of the file to write
     * @throws IOException if the file cannot be created or written
     * @see #fromFile(String)
     */
    public void toFile(String path) throws IOException {
        try (var out = new BufferedOutputStream(new FileOutputStream(path))) {
            save(out);
        }
    }

    /**
     * Reads all parameters from a file into this module.
     *
     * <p>The values are stored into the existing parameter tensors, in the order of {@link #parameters()}. The file
     * does not describe the architecture, so this module must have the same layers and sizes as the module that
     * wrote the file. Data after the last parameter is ignored.
     *
     * @param path the path of a file written by {@link #toFile(String)}
     * @throws IOException if the file cannot be read, does not exist, or is shorter than this module needs
     *                     (an {@link java.io.EOFException})
     * @see #toFile(String)
     */
    public void fromFile(String path) throws IOException {
        try (var in = new BufferedInputStream(new FileInputStream(path))) {
            load(in);
        }
    }

    private void save(BufferedOutputStream out) throws IOException {
        for (Tensor t : parameters()) {
            t.save(out);
        }
        ;
    }

    private void load(BufferedInputStream in) throws IOException {
        for (Tensor t : parameters()) {
            t.load(in);
        }
        ;
    }
}
