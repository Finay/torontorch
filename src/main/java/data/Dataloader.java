package data;

import tensor.Device;
import tensor.Tensor;

import java.util.Random;

/**
 * Base class for dataset loaders that serve random batches of examples as tensors.
 *
 * <p>A loader reads its dataset into memory when it is created and then hands out batches with
 * {@link #getBatch(int)}. Batches are independent random samples: the examples inside one batch are distinct,
 * but successive batches may contain the same example again, and there is no notion of an epoch. To visit about the
 * whole dataset once, take {@code size() / batchSize} batches, or request one batch of {@link #size()} examples.
 *
 * <p>Every loader takes a {@link Random}. Passing {@code new Random(seed)} makes the sequence of batches
 * reproducible. Loaders hold mutable state and are not thread safe.
 *
 * <p>Subclasses set {@link #size} in their constructor and implement {@link #getBatch(int)}. Because the
 * constructor of {@link Batch} is package-private, a subclass has to be declared in the {@code data} package.
 *
 * @see MNISTLoader
 * @see CSVLoader
 */
public abstract class Dataloader {
    /** The device on which the tensors of every batch are created. */
    protected final Device device;

    /** The source of randomness used to choose the examples of a batch. */
    protected final Random random;

    /** The number of examples in the dataset; set by the constructor of the subclass. */
    protected int size;

    /**
     * Creates a loader that builds its batches on the given device.
     *
     * @param device the device for the batch tensors
     * @param random the source of randomness for sampling
     */
    protected Dataloader(Device device, Random random) {
        this.device = device;
        this.random = random;
    }

    /**
     * Returns the number of examples in the dataset.
     *
     * @return the dataset size
     */
    public int size() {
        return size;
    }

    /**
     * Draws a random batch of distinct examples.
     *
     * @param batch_size the number of examples to draw, from 1 to {@link #size()}
     * @return a batch holding the chosen inputs and targets; its tensors do not require gradients
     */
    public abstract Batch getBatch(int batch_size);

    /**
     * A batch of inputs and their targets.
     *
     * <p>The accessors are named after the typical use, images and their labels, but for other data they simply
     * hold the inputs and the expected outputs. The tensors live on the device of the loader that created the batch
     * and do not require gradients.
     */
    public static class Batch {
        private final Tensor images;
        private final Tensor labels;

        /**
         * Creates a batch from two tensors.
         *
         * @param images the inputs of the batch
         * @param labels the targets of the batch
         */
        Batch(Tensor images, Tensor labels) {
            this.images = images;
            this.labels = labels;
        }

        /**
         * Returns the inputs of this batch.
         *
         * @return the input tensor; its layout depends on the loader that produced the batch
         */
        public Tensor getImages() {
            return images;
        }

        /**
         * Returns the targets of this batch.
         *
         * @return the target tensor; its layout depends on the loader that produced the batch
         */
        public Tensor getLabels() {
            return labels;
        }
    }
}
