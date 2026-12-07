package data;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tensor.Device;
import tensor.Tensor;

import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.Random;
import java.util.Set;
import java.util.zip.GZIPOutputStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class MNISTLoaderTest {
    private static final int N = 20;
    private static final int PIXELS = MNISTLoader.ROWS * MNISTLoader.COLS;
    private static final String BAD_MIRROR = "file:///does/not/exist/";

    @TempDir
    Path tmp;

    @BeforeEach
    void writeFakeDataset() throws IOException {
        writeImages("train-images-idx3-ubyte.gz", N, 0, 28, 28);
        writeLabels("train-labels-idx1-ubyte.gz", N, 0);
        // The test split has a different size so the two splits can be told apart.
        writeImages("t10k-images-idx3-ubyte.gz", 7, 0, 28, 28);
        writeLabels("t10k-labels-idx1-ubyte.gz", 7, 0);
    }

    /**
     * Image i is filled with the pixel value i * 10, so its index can be read back.
     */
    private void writeImages(String name, int count, int magicOffset, int rows, int cols)
            throws IOException {
        byte[] body = new byte[count * rows * cols];
        for (int i = 0; i < count; i++) {
            java.util.Arrays.fill(body, i * rows * cols, (i + 1) * rows * cols, (byte) (i * 10));
        }
        writeGzip(tmp.resolve(name), 2051 + magicOffset, new int[]{count, rows, cols}, body);
    }

    /**
     * Label of example i is i % 10.
     */
    private void writeLabels(String name, int count, int magicOffset) throws IOException {
        byte[] body = new byte[count];
        for (int i = 0; i < count; i++) {
            body[i] = (byte) (i % 10);
        }
        writeGzip(tmp.resolve(name), 2049 + magicOffset, new int[]{count}, body);
    }

    private static void writeGzip(Path path, int magic, int[] header, byte[] body)
            throws IOException {
        try (DataOutputStream out =
                     new DataOutputStream(new GZIPOutputStream(Files.newOutputStream(path)))) {
            out.writeInt(magic);
            for (int h : header) {
                out.writeInt(h);
            }
            out.write(body);
        }
    }

    private MNISTLoader loader(long seed) throws IOException {
        return new MNISTLoader(tmp, BAD_MIRROR, true, Device.CPU, new Random(seed));
    }

    /**
     * Recovers which example a batch row came from, from its pixel value.
     */
    private static int exampleIndex(Tensor images, int row) {
        return Math.round(images.get(new int[]{0, row}) * 255f / 10f);
    }

    // construction

    @Test
    void sizeIsNumberOfExamplesInSplit() throws IOException {
        assertEquals(N, loader(1).size());
        assertEquals(7, new MNISTLoader(tmp, BAD_MIRROR, false, Device.CPU, new Random(1)).size());
    }

    @Test
    void trainFlagSelectsSplit() throws IOException {
        MNISTLoader train = loader(1);
        MNISTLoader test = new MNISTLoader(tmp, BAD_MIRROR, false, Device.CPU, new Random(1));

        assertNotEquals(train.size(), test.size());
        assertArrayEquals(new int[]{784, 7}, test.getBatch(7).getImages().getShape());
    }

    @Test
    void missingFilesThatCannotBeDownloadedThrow() {
        Path empty = tmp.resolve("empty");

        assertThrows(IOException.class,
                () -> new MNISTLoader(empty, BAD_MIRROR, true, Device.CPU, new Random()));
    }

    @Test
    void missingFilesAreDownloadedFromMirrorAndCached() throws IOException {
        Path mirrorDir = tmp.resolve("mirror");
        Files.createDirectories(mirrorDir);
        for (String f : new String[]{"train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"}) {
            Files.copy(tmp.resolve(f), mirrorDir.resolve(f));
        }
        Path root = tmp.resolve("root");

        MNISTLoader loaded = new MNISTLoader(root, mirrorDir.toUri().toString(), true,
                Device.CPU, new Random(1));

        assertEquals(N, loaded.size());
        assertTrue(Files.exists(root.resolve("train-images-idx3-ubyte.gz")));
        assertTrue(Files.exists(root.resolve("train-labels-idx1-ubyte.gz")));
        assertFalse(Files.exists(root.resolve("train-images-idx3-ubyte.gz.part")));
    }

    @Test
    void cachedFilesAreNotDownloadedAgain() throws IOException {
        // Succeeds with an unreachable mirror only because the files are already cached.
        assertEquals(N, loader(1).size());
    }

    @Test
    void badImageMagicNumberThrows() throws IOException {
        writeImages("train-images-idx3-ubyte.gz", N, 1, 28, 28);

        assertThrows(IOException.class, () -> loader(1));
    }

    @Test
    void badLabelMagicNumberThrows() throws IOException {
        writeLabels("train-labels-idx1-ubyte.gz", N, 1);

        assertThrows(IOException.class, () -> loader(1));
    }

    @Test
    void wrongImageSizeThrows() throws IOException {
        writeImages("train-images-idx3-ubyte.gz", N, 0, 27, 28);

        assertThrows(IOException.class, () -> loader(1));
    }

    @Test
    void imageAndLabelCountMismatchThrows() throws IOException {
        writeLabels("train-labels-idx1-ubyte.gz", N - 1, 0);

        assertThrows(IOException.class, () -> loader(1));
    }

    @Test
    void truncatedFileThrows() throws IOException {
        writeGzip(tmp.resolve("train-images-idx3-ubyte.gz"), 2051, new int[]{N, 28, 28},
                new byte[100]);

        assertThrows(IOException.class, () -> loader(1));
    }

    // batches

    @Test
    void batchHasExpectedShapes() throws IOException {
        Dataloader.Batch batch = loader(1).getBatch(8);

        assertArrayEquals(new int[]{784, 8}, batch.getImages().getShape());
        assertArrayEquals(new int[]{8}, batch.getLabels().getShape());
    }

    @Test
    void batchLivesOnLoaderDeviceWithoutGrad() throws IOException {
        Dataloader.Batch batch = loader(1).getBatch(4);

        assertEquals(Device.CPU, batch.getImages().getDevice());
        assertEquals(Device.CPU, batch.getLabels().getDevice());
        assertFalse(batch.getImages().requiresGrad());
        assertFalse(batch.getLabels().requiresGrad());
    }

    @Test
    void pixelsAreScaledToUnitRange() throws IOException {
        Tensor images = loader(1).getBatch(N).getImages();

        for (int b = 0; b < N; b++) {
            int idx = exampleIndex(images, b);
            // Every pixel of an image has the same value, idx * 10 / 255.
            assertEquals(idx * 10 / 255f, images.get(new int[]{0, b}), 1e-6f);
            assertEquals(idx * 10 / 255f, images.get(new int[]{783, b}), 1e-6f);
            assertTrue(images.get(new int[]{14 * 28 + 14, b}) >= 0f);
            assertTrue(images.get(new int[]{14 * 28 + 14, b}) <= 1f);
        }
    }

    @Test
    void highByteValuesStayPositive() throws IOException {
        byte[] body = new byte[PIXELS];
        java.util.Arrays.fill(body, (byte) 255);
        writeGzip(tmp.resolve("train-images-idx3-ubyte.gz"), 2051, new int[]{1, 28, 28}, body);
        writeLabels("train-labels-idx1-ubyte.gz", 1, 0);

        Tensor images = loader(1).getBatch(1).getImages();

        assertEquals(1f, images.get(new int[]{5 * 28 + 5, 0}), 1e-6f);
    }

    @Test
    void labelsMatchTheirImages() throws IOException {
        Dataloader.Batch batch = loader(1).getBatch(12);

        for (int b = 0; b < 12; b++) {
            int idx = exampleIndex(batch.getImages(), b);
            assertEquals(idx % 10, (int) batch.getLabels().get(new int[]{b}));
        }
    }

    @Test
    void batchNeverRepeatsAnExample() throws IOException {
        MNISTLoader loader = loader(7);

        for (int round = 0; round < 20; round++) {
            Dataloader.Batch batch = loader.getBatch(15);
            Set<Integer> seen = new HashSet<>();
            for (int b = 0; b < 15; b++) {
                assertTrue(seen.add(exampleIndex(batch.getImages(), b)));
            }
        }
    }

    @Test
    void fullSizeBatchContainsEveryExampleOnce() throws IOException {
        Tensor images = loader(3).getBatch(N).getImages();

        Set<Integer> seen = new HashSet<>();
        for (int b = 0; b < N; b++) {
            seen.add(exampleIndex(images, b));
        }

        assertEquals(N, seen.size());
    }

    @Test
    void everyExampleIsEventuallyDrawn() throws IOException {
        MNISTLoader loader = loader(11);
        Set<Integer> seen = new HashSet<>();

        for (int round = 0; round < 100; round++) {
            Tensor images = loader.getBatch(2).getImages();
            seen.add(exampleIndex(images, 0));
            seen.add(exampleIndex(images, 1));
        }

        assertEquals(N, seen.size());
    }

    @Test
    void successiveBatchesDiffer() throws IOException {
        MNISTLoader loader = loader(5);

        Tensor a = loader.getBatch(8).getLabels();
        Tensor b = loader.getBatch(8).getLabels();

        assertFalse(java.util.Arrays.equals(
                a.getStorage().toHostArray(), b.getStorage().toHostArray()));
    }

    @Test
    void sameSeedGivesSameBatchSequence() throws IOException {
        MNISTLoader a = loader(42);
        MNISTLoader b = loader(42);

        for (int round = 0; round < 5; round++) {
            assertArrayEquals(
                    a.getBatch(6).getImages().getStorage().toHostArray(),
                    b.getBatch(6).getImages().getStorage().toHostArray());
        }
    }

    @Test
    void differentSeedsGiveDifferentBatches() throws IOException {
        float[] a = loader(1).getBatch(10).getLabels().getStorage().toHostArray();
        float[] b = loader(2).getBatch(10).getLabels().getStorage().toHostArray();

        assertFalse(java.util.Arrays.equals(a, b));
    }

    @Test
    void batchDoesNotDependOnPreviousBatchSize() throws IOException {
        MNISTLoader loader = loader(9);
        loader.getBatch(20);

        Dataloader.Batch batch = loader.getBatch(3);

        assertArrayEquals(new int[]{784, 3}, batch.getImages().getShape());
    }

}
