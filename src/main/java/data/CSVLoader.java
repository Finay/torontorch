package data;

import tensor.Device;
import tensor.Tensor;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;

/**
 * Loads inputs and targets from two comma-separated files and serves random batches of them.
 *
 * <p>The data file holds one example per line and the label file holds the matching target on the same line
 * number. Both files must contain only comma-separated numbers, with no header row and no blank lines; a cell that
 * is not a number is rejected. A line may hold more values than the shape needs, in which case the extra values
 * are ignored, but not fewer. The whole dataset is kept in memory.
 *
 * <p>The shape of one example is given by {@code dataShape} and the shape of one target by {@code labelShape}.
 * A batch of {@code n} examples then has these layouts, with the batch as the <em>first</em> dimension:
 * <ul>
 *   <li>{@link Batch#getImages()}: shape {@code [n, ...dataShape]};</li>
 *   <li>{@link Batch#getLabels()}: shape {@code [n, ...labelShape]}.</li>
 * </ul>
 * This differs from {@link MNISTLoader}, whose examples are columns.
 *
 * <p>Example, three examples with two features and one target each:
 * <pre>{@code
 * // x.csv: 0.1,0.2 / 0.3,0.4 / 0.5,0.6     y.csv: 0 / 1 / 0
 * CSVLoader loader = new CSVLoader(Path.of("x.csv"), Path.of("y.csv"),
 *         new int[]{2}, new int[]{1}, Device.CPU, new Random(1));
 * Dataloader.Batch batch = loader.getBatch(2);   // images [2, 2], labels [2, 1]
 * }</pre>
 *
 * @see Dataloader
 * @see Utilities#readCSVtoArray(Path)
 */
public class CSVLoader extends Dataloader {
    private final List<float[]> data;
    private final List<float[]> labels;
    private final int[] indices;
    private final int[] dataShape;
    private final int[] labelShape;


    /**
     * Reads both files into memory.
     *
     * <p>{@link #size()} is the number of lines in the label file, so the two files should have the same number of
     * lines.
     *
     * @param data_path  the CSV file of inputs, one example per line
     * @param label_path the CSV file of targets, one per line
     * @param dataShape  the shape of one input; its element count is the number of values taken from each line of
     *                   the data file
     * @param labelShape the shape of one target; its element count is the number of values taken from each line of
     *                   the label file
     * @param device     the device on which batch tensors are created
     * @param random     the source of randomness for sampling; pass a seeded generator for reproducible batches
     * @throws IOException           if a file cannot be read
     * @throws NumberFormatException if a cell of either file is not a number
     */
    public CSVLoader(Path data_path, Path label_path, int[] dataShape, int[] labelShape,
                     Device device, Random random) throws IOException {
        super(device, random);

        this.dataShape = dataShape;
        this.labelShape = labelShape;
        this.data = Utilities.readCSVtoArray(data_path);
        this.labels = Utilities.readCSVtoArray(label_path);
        this.size = labels.size();

        this.indices = Utilities.range(size);
    }

    /**
     * Draws a random batch of distinct examples.
     *
     * @param batchSize the number of examples, from 1 to {@link #size()}
     * @return a batch whose inputs have shape {@code [batchSize, ...dataShape]} and whose targets have shape
     *         {@code [batchSize, ...labelShape]}
     * @throws IllegalArgumentException if {@code batchSize} is larger than {@link #size()}
     * @throws ArrayIndexOutOfBoundsException if a line has fewer values than the shape requires
     */
    @Override
    public Batch getBatch(int batchSize) {
        Utilities.partialShuffle(indices, batchSize, random);

        int dataSize = Tensor.flatDimension(dataShape);
        int labelSize = Tensor.flatDimension(labelShape);
        float[] bdata = new float[batchSize * dataSize];
        float[] blabels = new float[batchSize * labelSize];
        for (int b = 0; b < batchSize; b++) {
            int idx = indices[b];
            if (dataSize >= 0) {
                System.arraycopy(data.get(idx), 0, bdata, b * dataSize, dataSize);
            }
            if (labelSize >= 0) {
                System.arraycopy(labels.get(idx), 0, blabels, b * labelSize, labelSize);
            }
        }

        int[] batchDataShape = new int[dataShape.length + 1];
        batchDataShape[0] = batchSize;
        System.arraycopy(dataShape, 0, batchDataShape, 1, dataShape.length);
        int[] batchLabelShape = new int[labelShape.length + 1];
        batchLabelShape[0] = batchSize;
        System.arraycopy(labelShape, 0, batchLabelShape, 1, labelShape.length);


        return new Batch(
                new Tensor(batchDataShape, bdata, device),
                new Tensor(batchLabelShape, blabels, device)
        );
    }
}
