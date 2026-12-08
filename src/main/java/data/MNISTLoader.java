package data;

import tensor.Device;
import tensor.Tensor;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Random;

/**
 * Loads the MNIST handwritten-digit dataset and serves random batches of it.
 *
 * <p>The training split has 60,000 images and the test split 10,000. The four {@code .gz} files are downloaded
 * once into a local folder and reused on later runs. The whole split is kept in memory as bytes, about 47 MB for
 * the training images.
 *
 * <p>Each batch has this layout:
 * <ul>
 *   <li>{@link Batch#getImages()}: shape {@code [784, batch]}. Column {@code b} is the {@code b}-th image of the
 *       batch flattened row by row into 784 values scaled to the range 0 to 1, so the pixel at image row
 *       {@code r} and image column {@code c} is at index {@code r * COLS + c} of that column. This matches the
 *       input of {@code nn.Linear}, whose examples are columns.</li>
 *   <li>{@link Batch#getLabels()}: shape {@code [batch]}. The digit, 0 to 9, of each image as a {@code float}.</li>
 * </ul>
 *
 * <p>Example:
 * <pre>{@code
 * MNISTLoader train = new MNISTLoader(Paths.get("data", "mnist"),
 *         "https://ossci-datasets.s3.amazonaws.com/mnist/", true, Device.CPU, new Random(42));
 * Dataloader.Batch batch = train.getBatch(32);   // images [784, 32], labels [32]
 * }</pre>
 *
 * @see Dataloader
 */
public class MNISTLoader extends Dataloader {
    /** The height of an MNIST image in pixels. */
    public static final int ROWS = 28;

    /** The width of an MNIST image in pixels. */
    public static final int COLS = 28;

    private static final String MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/";
    private static final String[] RESOURCES = {
            "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
            "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"};

    private final byte[] images;
    private final byte[] labels;
    private final int[] indices;

    /**
     * Loads one split of MNIST, downloading any file that is not already in {@code root}.
     *
     * @param root   the folder that caches the dataset files; it is created if it does not exist
     * @param mirror the URL prefix the files are downloaded from, ending with a slash, for example
     *               {@code https://ossci-datasets.s3.amazonaws.com/mnist/}; a {@code file:} URL also works
     * @param train  {@code true} for the 60,000-image training split, {@code false} for the 10,000-image test split
     * @param device the device on which batch tensors are created
     * @param random the source of randomness for sampling; pass a seeded generator for reproducible batches
     * @throws IOException if a file cannot be downloaded or read, has an unexpected format, or the numbers of images
     *                     and labels differ
     */
    public MNISTLoader(Path root, String mirror, boolean train, Device device, Random random)
            throws IOException {
        super(device, random);

        String imageFile = train ? RESOURCES[0] : RESOURCES[2];
        String labelFile = train ? RESOURCES[1] : RESOURCES[3];
        this.images = Utilities.readGzipImages(Utilities.fetch(root, mirror, imageFile), ROWS, COLS);
        this.labels = Utilities.readGzipLabels(Utilities.fetch(root, mirror, labelFile));

        this.size = labels.length;
        if (images.length != size * ROWS * COLS) {
            throw new IOException("Image and label counts do not match: "
                    + images.length / (ROWS * COLS) + " images, " + size + " labels");
        }

        this.indices = Utilities.range(size);
    }

    /**
     * Draws a random batch of distinct images with their labels.
     *
     * @param batchSize the number of images, from 1 to {@link #size()}
     * @return a batch with images of shape {@code [784, batchSize]} and labels of shape {@code [batchSize]}
     * @throws IllegalArgumentException if {@code batchSize} is larger than {@link #size()}
     */
    @Override
    public Batch getBatch(int batchSize) {
        Utilities.partialShuffle(indices, batchSize, random);

        int pixels = ROWS * COLS;
        float[] imageData = new float[batchSize * pixels];
        float[] labelData = new float[batchSize];
        for (int p = 0; p < pixels; p++) {
            for (int b = 0; b < batchSize; b++) {
                int idx = indices[b];
                int src = idx * pixels;
                imageData[p * batchSize + b] = (images[src + p] & 0xFF) / 255.0f;
            }

        }

        for (int b = 0; b < batchSize; b++) {
            labelData[b] = labels[indices[b]] & 0xFF;
        }

        return new Batch(
                new Tensor(new int[]{pixels, batchSize}, imageData, device),
                new Tensor(new int[]{batchSize}, labelData, device));
    }
}
