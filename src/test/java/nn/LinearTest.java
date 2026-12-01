package nn;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tensor.Device;
import tensor.Tensor;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class LinearTest {
  @TempDir
  Path tmp;

  private static float[] flat(Tensor t) {
    return t.getStorage().toHostArray();
  }

  @Test
  void parametersAreWeightsThenBias() {
    Linear layer = new Linear(3, 2, Device.CPU);

    List<Tensor> params = layer.parameters();

    assertEquals(2, params.size());
    assertArrayEquals(new int[]{2, 3}, params.get(0).getShape());
    assertArrayEquals(new int[]{2}, params.get(1).getShape());
  }

  @Test
  void parametersRequireGrad() {
    for (Tensor p : new Linear(3, 2, Device.CPU).parameters()) {
      assertTrue(p.requiresGrad());
    }
  }

  @Test
  void biasStartsAtZero() {
    Linear layer = new Linear(4, 3, Device.CPU);

    assertArrayEquals(new float[3], flat(layer.parameters().get(1)));
  }

  @Test
  void roundTripRestoresWeightsAndBias() throws IOException {
    Linear saved = new Linear(3, 2, Device.CPU);
    saved.parameters().get(1).set(new int[]{0}, 0.5f);
    saved.parameters().get(1).set(new int[]{1}, -1.25f);
    Path file = tmp.resolve("linear.bin");

    saved.toFile(file.toString());

    Linear loaded = new Linear(3, 2, Device.CPU);
    assertNotEquals(flat(saved.parameters().get(0))[0], flat(loaded.parameters().get(0))[0]);

    loaded.fromFile(file.toString());

    assertArrayEquals(flat(saved.parameters().get(0)), flat(loaded.parameters().get(0)));
    assertArrayEquals(flat(saved.parameters().get(1)), flat(loaded.parameters().get(1)));
  }

  @Test
  void roundTripKeepsShapesAndGradFlags() throws IOException {
    Linear saved = new Linear(4, 3, Device.CPU);
    Path file = tmp.resolve("linear.bin");
    saved.toFile(file.toString());

    Linear loaded = new Linear(4, 3, Device.CPU);
    loaded.fromFile(file.toString());

    assertArrayEquals(new int[]{3, 4}, loaded.parameters().get(0).getShape());
    assertArrayEquals(new int[]{3}, loaded.parameters().get(1).getShape());
    assertTrue(loaded.parameters().get(0).requiresGrad());
    assertTrue(loaded.parameters().get(1).requiresGrad());
  }

  @Test
  void loadingTwiceGivesSameValues() throws IOException {
    Linear saved = new Linear(3, 2, Device.CPU);
    Path file = tmp.resolve("linear.bin");
    saved.toFile(file.toString());

    Linear loaded = new Linear(3, 2, Device.CPU);
    loaded.fromFile(file.toString());
    loaded.fromFile(file.toString());

    assertArrayEquals(flat(saved.parameters().get(0)), flat(loaded.parameters().get(0)));
  }

  @Test
  void savedFileHoldsExactlyTheParameterFloats() throws IOException {
    Path file = tmp.resolve("linear.bin");

    new Linear(3, 2, Device.CPU).toFile(file.toString());

    assertEquals(4L * (3 * 2 + 2), Files.size(file));
  }

  @Test
  void saveOverwritesExistingFile() throws IOException {
    Path file = tmp.resolve("linear.bin");
    new Linear(8, 8, Device.CPU).toFile(file.toString());

    new Linear(3, 2, Device.CPU).toFile(file.toString());

    assertEquals(4L * (3 * 2 + 2), Files.size(file));
  }

  @Test
  void loadingMissingFileThrows() {
    Linear layer = new Linear(3, 2, Device.CPU);

    assertThrows(FileNotFoundException.class,
            () -> layer.fromFile(tmp.resolve("nope.bin").toString()));
  }

  @Test
  void loadingFileThatIsTooShortThrows() throws IOException {
    Path file = tmp.resolve("small.bin");
    new Linear(1, 1, Device.CPU).toFile(file.toString());
    Linear bigger = new Linear(3, 2, Device.CPU);

    assertThrows(IOException.class, () -> bigger.fromFile(file.toString()));
  }

  @Test
  void failedLoadLeavesNothingBehindInFile() throws IOException {
    Path file = tmp.resolve("small.bin");
    new Linear(1, 1, Device.CPU).toFile(file.toString());
    long before = Files.size(file);

    try {
      new Linear(3, 2, Device.CPU).fromFile(file.toString());
    } catch (IOException expected) {
      // reading must never modify the file
    }

    assertEquals(before, Files.size(file));
  }
}
