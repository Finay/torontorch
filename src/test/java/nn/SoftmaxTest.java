package nn;

import org.junit.jupiter.api.Test;
import tensor.Tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class SoftmaxTest {
  private static Tensor vec(float... data) {
    return new Tensor(new int[]{data.length}, data);
  }

  @Test
  void hasNoParameters() {
    assertTrue(new Softmax().parameters().isEmpty());
  }

  @Test
  void forwardMatchesFunctionalSoftmax() {
    Tensor in = vec(1f, 2f, 3f, 4f);

    Tensor module = new Softmax().forward(in);
    Tensor functional = Functions.softmax(in);

    assertArrayEquals(module.getStorage().toHostArray(), functional.getStorage().toHostArray(), 1e-6f);
  }

  @Test
  void forwardOutputSumsToOne() {
    float sum = 0;
    for (float p : new Softmax().forward(vec(0.2f, -1f, 3f)).getStorage().toHostArray()) {
      sum += p;
    }

    assertEquals(1f, sum, 1e-5f);
  }

  @Test
  void worksInsideSequential() {
    Sequential seq = new Sequential(new Module[]{new Softmax()});

    Tensor out = seq.forward(vec(0f, 0f));

    assertArrayEquals(new float[]{0.5f, 0.5f}, out.getStorage().toHostArray(), 1e-6f);
    assertTrue(seq.parameters().isEmpty());
  }
}
