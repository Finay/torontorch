package data;

import tensor.Device;
import tensor.Tensor;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Random;

public class MNISTLoader extends Dataloader {
    public static final int ROWS = 28;
    public static final int COLS = 28;

    private static final String MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/";
    private static final String[] RESOURCES = {
            "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
            "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"};

    private final byte[] images;
    private final byte[] labels;
    private final int[] indices;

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
