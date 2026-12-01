package nn;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tensor.Device;
import tensor.Tensor;
import tensor.TensorOps;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class SequentialTest {
  @TempDir
  Path tmp;

  /** Test module that doubles its input and has no parameters. */
  private static class Doubler extends Module {
    @Override
    public Tensor forward(Tensor input) {
      return TensorOps.add(input, input);
    }

    @Override
    public List<Tensor> parameters() {
      return new ArrayList<>();
    }
  }

  /** Test module that adds a fixed tensor to its input, to check call order. */
  private static class Adder extends Module {
    private final Tensor amount;

    Adder(float amount) {
      this.amount = new Tensor(new int[]{1}, new float[]{amount});
    }

    @Override
    public Tensor forward(Tensor input) {
      return TensorOps.add(input, amount);
    }

    @Override
    public List<Tensor> parameters() {
      List<Tensor> params = new ArrayList<>();
      params.add(amount);
      return params;
    }
  }

  private static Sequential twoLayers() {
    return new Sequential(new Module[]{
        new Linear(4, 3, Device.CPU),
        new Linear(3, 2, Device.CPU)});
  }

  private static float[] flat(Tensor t) {
    return t.getStorage().toHostArray();
  }

  @Test
  void forwardAppliesModulesInOrder() {
    Sequential seq = new Sequential(new Module[]{new Adder(1f), new Doubler()});

    Tensor out = seq.forward(new Tensor(new int[]{1}, new float[]{3f}));

    // (3 + 1) * 2 = 8, not 3 * 2 + 1 = 7
    assertEquals(8f, out.get(new int[]{0}));
  }

  @Test
  void forwardWithNoModulesReturnsInput() {
    Tensor in = new Tensor(new int[]{2}, new float[]{1f, 2f});

    assertSame(in, new Sequential(new Module[]{}).forward(in));
  }

  @Test
  void parametersConcatenateInModuleOrder() {
    Linear first = new Linear(4, 3, Device.CPU);
    Linear second = new Linear(3, 2, Device.CPU);
    Sequential seq = new Sequential(new Module[]{first, second});

    List<Tensor> params = seq.parameters();

    assertEquals(4, params.size());
    assertSame(first.parameters().get(0), params.get(0));
    assertSame(first.parameters().get(1), params.get(1));
    assertSame(second.parameters().get(0), params.get(2));
    assertSame(second.parameters().get(1), params.get(3));
  }

  @Test
  void parametersSkipModulesWithoutAny() {
    Linear layer = new Linear(2, 2, Device.CPU);
    Sequential seq = new Sequential(new Module[]{new Doubler(), layer, new Doubler()});

    assertEquals(2, seq.parameters().size());
  }

  @Test
  void nestedSequentialsFlattenParameters() {
    Sequential inner = twoLayers();
    Sequential outer = new Sequential(new Module[]{inner, new Linear(2, 1, Device.CPU)});

    assertEquals(6, outer.parameters().size());
  }

  @Test
  void roundTripRestoresEveryLayer() throws IOException {
    Sequential saved = twoLayers();
    Path file = tmp.resolve("seq.bin");
    saved.toFile(file.toString());

    Sequential loaded = twoLayers();
    assertNotEquals(flat(saved.parameters().get(0))[0], flat(loaded.parameters().get(0))[0]);

    loaded.fromFile(file.toString());

    List<Tensor> a = saved.parameters();
    List<Tensor> b = loaded.parameters();
    assertEquals(a.size(), b.size());
    for (int i = 0; i < a.size(); i++) {
      assertArrayEquals(a.get(i).getShape(), b.get(i).getShape());
      assertArrayEquals(flat(a.get(i)), flat(b.get(i)));
    }
  }

  @Test
  void roundTripKeepsLayersSeparate() throws IOException {
    Sequential saved = twoLayers();
    saved.parameters().get(3).set(new int[]{1}, 9.5f);
    Path file = tmp.resolve("seq.bin");
    saved.toFile(file.toString());

    Sequential loaded = twoLayers();
    loaded.fromFile(file.toString());

    // Second layer's bias must land in the second layer, not bleed into the first.
    assertEquals(9.5f, loaded.parameters().get(3).get(new int[]{1}));
    assertEquals(0f, loaded.parameters().get(1).get(new int[]{1}));
  }

  @Test
  void roundTripPreservesForwardOutput() throws IOException {
    Sequential saved = new Sequential(new Module[]{new Adder(2f), new Doubler(), new Adder(-1f)});
    Path file = tmp.resolve("seq.bin");
    saved.toFile(file.toString());

    Sequential loaded = new Sequential(new Module[]{new Adder(0f), new Doubler(), new Adder(0f)});
    loaded.fromFile(file.toString());

    Tensor in = new Tensor(new int[]{1}, new float[]{5f});
    assertEquals(saved.forward(in).get(new int[]{0}), loaded.forward(in).get(new int[]{0}));
    assertEquals(13f, loaded.forward(in).get(new int[]{0}));
  }

  @Test
  void savedFileSizeIsSumOfAllParameters() throws IOException {
    Path file = tmp.resolve("seq.bin");

    twoLayers().toFile(file.toString());

    // (3x4 + 3) + (2x3 + 2) floats
    assertEquals(4L * (12 + 3 + 6 + 2), Files.size(file));
  }

  @Test
  void emptySequentialRoundTripsAsEmptyFile() throws IOException {
    Path file = tmp.resolve("empty.bin");
    Sequential empty = new Sequential(new Module[]{});

    empty.toFile(file.toString());
    empty.fromFile(file.toString());

    assertEquals(0L, Files.size(file));
  }

  @Test
  void loadingIntoDifferentArchitectureThrows() throws IOException {
    Path file = tmp.resolve("seq.bin");
    twoLayers().toFile(file.toString());
    Sequential bigger = new Sequential(new Module[]{
        new Linear(4, 3, Device.CPU),
        new Linear(3, 2, Device.CPU),
        new Linear(2, 2, Device.CPU)});

    assertThrows(IOException.class, () -> bigger.fromFile(file.toString()));
  }

  @Test
  void loadedParametersStillRequireGrad() throws IOException {
    Path file = tmp.resolve("seq.bin");
    twoLayers().toFile(file.toString());
    Sequential loaded = twoLayers();

    loaded.fromFile(file.toString());

    for (Tensor p : loaded.parameters()) {
      assertTrue(p.requiresGrad());
    }
  }
}
