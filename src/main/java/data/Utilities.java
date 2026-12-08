package data;

import java.io.BufferedInputStream;
import java.io.BufferedReader;
import java.io.DataInputStream;
import java.io.FileReader;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.zip.GZIPInputStream;

/**
 * Static helpers shared by the dataset loaders: downloading and caching files, reading gzipped IDX and CSV
 * files, and sampling indices.
 *
 * <p>They are public so that a custom {@link Dataloader} can reuse them. The class cannot be instantiated.
 *
 * @see MNISTLoader
 * @see CSVLoader
 */
public class Utilities {
    private static final int IMAGE_MAGIC = 2051;
    private static final int LABEL_MAGIC = 2049;

    private Utilities() {
    }

    /**
     * Opens a gzip-compressed file for reading binary data.
     *
     * <p>The returned stream is buffered and decompresses on the fly. The caller must close it.
     *
     * @param path the gzip file to read
     * @return a stream of the decompressed bytes with {@code readInt} and {@code readFully}
     * @throws IOException if the file cannot be opened or does not start with a valid gzip header
     */
    public static DataInputStream openGzip(Path path) throws IOException {
        return new DataInputStream(new BufferedInputStream(new GZIPInputStream(Files.newInputStream(path))));
    }

    /**
     * Downloads a URL to a file.
     *
     * <p>The data is first written to a temporary file next to the target, named like the target with a
     * {@code .part} suffix, and moved into place only when the download is complete. An interrupted download
     * therefore never leaves a file that looks finished. An existing target is replaced.
     *
     * @param url  the address to download, for example an {@code https:} or {@code file:} URL
     * @param path the file to create
     * @throws IOException if the download or the file operations fail
     */
    public static void download(String url, Path path) throws IOException {
        Path tmp = path.resolveSibling(path.getFileName() + ".part");
        try (InputStream in = URI.create(url).toURL().openStream()) {
            Files.copy(in, tmp, StandardCopyOption.REPLACE_EXISTING);
        }
        Files.move(tmp, path, StandardCopyOption.REPLACE_EXISTING);
    }

    /**
     * Returns the local path of a resource, downloading it first if it is not cached.
     *
     * <p>If {@code root/resource} exists it is returned without any network access. Otherwise {@code root} is
     * created if needed and {@code mirror + resource} is downloaded to that path with
     * {@link #download(String, Path)}.
     *
     * @param root     the folder that caches downloaded files
     * @param mirror   the URL prefix to download from; it is concatenated with {@code resource}, so it should end
     *                 with a slash
     * @param resource the file name, relative to both {@code root} and {@code mirror}
     * @return the path of the local file
     * @throws IOException if the folder cannot be created or the download fails
     */
    public static Path fetch(Path root, String mirror, String resource) throws IOException {
        Path path = root.resolve(resource);
        if (!Files.exists(path)) {
            Files.createDirectories(root);
            download(mirror + resource, path);
        }
        return path;
    }

    /**
     * Reads a gzipped IDX image file, as used by MNIST, into one byte per pixel.
     *
     * <p>The file must start with the magic number 2051, followed by the image count, row count and column count.
     * The pixels of all images are returned one after another, row by row. A pixel byte must be read as unsigned,
     * for example with {@code b & 0xFF}.
     *
     * @param path the gzipped image file
     * @param rows the expected number of rows of every image
     * @param cols the expected number of columns of every image
     * @return an array of {@code count * rows * cols} bytes
     * @throws IOException if the file cannot be read, the magic number is wrong, the image size differs from
     *                     {@code rows} by {@code cols}, or the file is shorter than its header announces
     */
    public static byte[] readGzipImages(Path path, int rows, int cols) throws IOException {
        try (DataInputStream in = openGzip(path)) {
            int magic = in.readInt();
            if (magic != IMAGE_MAGIC) {
                throw new IOException("Bad magic number in " + path + ": " + magic);
            }
            int count = in.readInt();
            int fileRows = in.readInt();
            int fileCols = in.readInt();
            if (fileRows != rows || fileCols != cols) {
                throw new IOException("Expected " + rows + "x" + cols + " images, got "
                        + fileRows + "x" + fileCols);
            }
            byte[] data = new byte[count * rows * cols];
            in.readFully(data);
            return data;
        }
    }

    /**
     * Reads a gzipped IDX label file, as used by MNIST, into one byte per label.
     *
     * <p>The file must start with the magic number 2049, followed by the label count. A label byte must be read as
     * unsigned, for example with {@code b & 0xFF}.
     *
     * @param path the gzipped label file
     * @return an array holding one byte per label
     * @throws IOException if the file cannot be read, the magic number is wrong, or the file is shorter than its
     *                     header announces
     */
    public static byte[] readGzipLabels(Path path) throws IOException {
        try (DataInputStream in = openGzip(path)) {
            int magic = in.readInt();
            if (magic != LABEL_MAGIC) {
                throw new IOException("Bad magic number in " + path + ": " + magic);
            }
            byte[] data = new byte[in.readInt()];
            in.readFully(data);
            return data;
        }
    }

    /**
     * Shuffles the start of an array so that it holds a random sample.
     *
     * <p>Runs the first {@code count} steps of a Fisher-Yates shuffle in place. Afterwards the first {@code count}
     * entries are a uniformly random selection of distinct entries of the whole array, in random order, and the
     * remaining entries are the unchosen ones in some order. The array is a permutation of its original contents,
     * so the call can be repeated on the same array to draw further samples.
     *
     * @param indices the array to shuffle in place
     * @param count   the size of the sample, from 0 to {@code indices.length}
     * @param random  the source of randomness
     * @throws IllegalArgumentException if {@code count} is larger than {@code indices.length}
     */
    public static void partialShuffle(int[] indices, int count, Random random) {
        for (int i = 0; i < count; i++) {
            int j = i + random.nextInt(indices.length - i);
            int tmp = indices[i];
            indices[i] = indices[j];
            indices[j] = tmp;
        }
    }

    /**
     * Creates the array {@code [0, 1, ..., size - 1]}.
     *
     * @param size the length of the array
     * @return a new array holding the integers from 0 up to {@code size - 1}
     * @throws NegativeArraySizeException if {@code size} is negative
     */
    public static int[] range(int size) {
        int[] indices = new int[size];
        for (int i = 0; i < size; i++) {
            indices[i] = i;
        }
        return indices;
    }

    /**
     * Reads a CSV file of numbers into one array per line.
     *
     * <p>Every line is split at commas and each cell is parsed as a {@code float}. There is no header row, no
     * quoting and no trimming of spaces. Lines may have different lengths. An empty line is an error because it
     * contains a cell that is not a number.
     *
     * @param path the CSV file
     * @return a new list with one {@code float[]} for each line, in file order
     * @throws IOException           if the file cannot be read
     * @throws NumberFormatException if a cell is not a number
     */
    public static List<float[]> readCSVtoArray(Path path) throws IOException {
        List<float[]> records = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(new FileReader(path.toFile()))) {
            String line;
            while ((line = br.readLine()) != null) {
                String[] cells = line.split(",");
                float[] values = new float[cells.length];
                for (int i = 0; i < cells.length; i++) {
                    values[i] = Float.parseFloat(cells[i]);
                }
                records.add(values);
            }
        }
        return records;
    }
}
