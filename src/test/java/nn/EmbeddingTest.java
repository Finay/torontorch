package nn;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tensor.Device;
import tensor.Tensor;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class EmbeddingTest {
  @TempDir
  Path tmp;

  private static float[] flat(Tensor t) {
    return t.getStorage().toHostArray();
  }

  /** Column vector with a 1 at the given row: shape {size, 1}. */
  private static Tensor oneHotColumn(int size, int row) {
    float[] data = new float[size];
    data[row] = 1f;
    return new Tensor(new int[]{size, 1}, data);
  }

  @Test
  void tableHasEmbeddingDimRowsAndOneColumnPerEntry() {
    Embedding emb = new Embedding(10, 4, Device.CPU);

    assertArrayEquals(new int[]{4, 10}, emb.parameters().get(0).getShape());
  }

  @Test
  void parametersAreTheEmbeddingTableAndRequireGrad() {
    Embedding emb = new Embedding(5, 3, Device.CPU);

    List<Tensor> params = emb.parameters();

    assertEquals(1, params.size());
    assertSame(emb.embeds, params.get(0));
    assertTrue(params.get(0).requiresGrad());
  }

  @Test
  void forwardWithOneHotSelectsThatColumn() {
    Embedding emb = new Embedding(6, 3, Device.CPU);

    Tensor out = emb.forward(oneHotColumn(6, 4));

    assertArrayEquals(new int[]{3, 1}, out.getShape());
    for (int r = 0; r < 3; r++) {
      assertEquals(emb.embeds.get(new int[]{r, 4}), out.get(new int[]{r, 0}), 1e-6f);
    }
  }

  @Test
  void forwardWithSeveralOneHotsReturnsOneColumnEach() {
    Embedding emb = new Embedding(4, 2, Device.CPU);
    // columns select entries 3 and 0
    Tensor in = new Tensor(new int[]{4, 2}, new float[]{
        0f, 1f,
        0f, 0f,
        0f, 0f,
        1f, 0f});

    Tensor out = emb.forward(in);

    assertArrayEquals(new int[]{2, 2}, out.getShape());
    for (int r = 0; r < 2; r++) {
      assertEquals(emb.embeds.get(new int[]{r, 3}), out.get(new int[]{r, 0}), 1e-6f);
      assertEquals(emb.embeds.get(new int[]{r, 0}), out.get(new int[]{r, 1}), 1e-6f);
    }
  }

  @Test
  void forwardBackwardOnlyTouchesSelectedColumn() {
    Embedding emb = new Embedding(4, 2, Device.CPU);
    Tensor out = emb.forward(oneHotColumn(4, 2));

    out.backward(Tensor.ones(new int[]{2, 1}, Device.CPU, false));

    Tensor grad = emb.embeds.getGrad();
    for (int c = 0; c < 4; c++) {
      for (int r = 0; r < 2; r++) {
        assertEquals(c == 2 ? 1f : 0f, grad.get(new int[]{r, c}), 1e-6f);
      }
    }
  }

  @Test
  void roundTripRestoresTable() throws IOException {
    Embedding saved = new Embedding(5, 3, Device.CPU);
    Path file = tmp.resolve("emb.bin");
    saved.toFile(file.toString());

    Embedding loaded = new Embedding(5, 3, Device.CPU);
    assertNotEquals(flat(saved.embeds)[0], flat(loaded.embeds)[0]);

    loaded.fromFile(file.toString());

    assertArrayEquals(flat(saved.embeds), flat(loaded.embeds));
  }

  @Test
  void savedFileHoldsExactlyTheTable() throws IOException {
    Path file = tmp.resolve("emb.bin");

    new Embedding(5, 3, Device.CPU).toFile(file.toString());

    assertEquals(4L * 5 * 3, Files.size(file));
  }

  @Test
  void roundTripWorksInsideSequentialWithLinear() throws IOException {
    Sequential saved = new Sequential(new Module[]{
        new Embedding(6, 3, Device.CPU), new Softmax()});
    Path file = tmp.resolve("seq.bin");
    saved.toFile(file.toString());

    Sequential loaded = new Sequential(new Module[]{
        new Embedding(6, 3, Device.CPU), new Softmax()});
    loaded.fromFile(file.toString());

    assertArrayEquals(flat(saved.parameters().get(0)), flat(loaded.parameters().get(0)));
  }
}
