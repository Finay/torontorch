package nn;

import org.junit.jupiter.api.Test;
import tensor.Device;
import tensor.Tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class FunctionsTest {
  private static final float EPS = 1e-5f;

  private static Tensor vec(boolean requiresGrad, float... data) {
    return new Tensor(new int[]{data.length}, data, requiresGrad);
  }

  private static Tensor vec(float... data) {
    return vec(false, data);
  }

  private static float[] flat(Tensor t) {
    return t.getStorage().toHostArray();
  }

  private static void assertVec(Tensor t, float... expected) {
    assertArrayEquals(new int[]{expected.length}, t.getShape());
    float[] actual = flat(t);
    for (int i = 0; i < expected.length; i++) {
      assertEquals(expected[i], actual[i], EPS);
    }
  }

  private static float[] referenceSoftmax(float... z) {
    double sum = 0;
    for (float v : z) {
      sum += Math.exp(v);
    }
    float[] p = new float[z.length];
    for (int i = 0; i < z.length; i++) {
      p[i] = (float) (Math.exp(z[i]) / sum);
    }
    return p;
  }

  // softmax

  @Test
  void softmaxMatchesReference() {
    float[] z = {1f, 2f, 3f};

    assertVec(Functions.softmax(vec(z)), referenceSoftmax(z));
  }

  @Test
  void softmaxSumsToOne() {
    float sum = 0;
    for (float p : flat(Functions.softmax(vec(0.5f, -1f, 2f, 0f)))) {
      sum += p;
    }

    assertEquals(1f, sum, EPS);
  }

  @Test
  void softmaxOfEqualInputsIsUniform() {
    assertVec(Functions.softmax(vec(3f, 3f, 3f, 3f)), 0.25f, 0.25f, 0.25f, 0.25f);
  }

  @Test
  void softmaxIsShiftInvariant() {
    Tensor a = Functions.softmax(vec(1f, 2f, 3f));
    Tensor b = Functions.softmax(vec(11f, 12f, 13f));

    assertVec(b, flat(a));
  }

  @Test
  void softmaxOfSingleElementIsOne() {
    assertVec(Functions.softmax(vec(5f)), 1f);
  }

  @Test
  void softmaxKeepsLargestInputLargest() {
    float[] p = flat(Functions.softmax(vec(0.1f, 4f, -2f)));

    assertTrue(p[1] > p[0] && p[0] > p[2]);
  }

  @Test
  void softmaxDoesNotMutateInput() {
    Tensor z = vec(1f, 2f, 3f);

    Functions.softmax(z);

    assertVec(z, 1f, 2f, 3f);
  }

  @Test
  void softmaxHandlesLargeLogits() {
    float[] p = flat(Functions.softmax(vec(1000f, 1000f)));

    assertEquals(0.5f, p[0], EPS);
    assertEquals(0.5f, p[1], EPS);
  }

  @Test
  void softmaxBackwardFollowsJacobian() {
    Tensor z = vec(true, 1f, 2f, 3f);
    float[] p = referenceSoftmax(1f, 2f, 3f);

    Functions.softmax(z).backward(vec(1f, 0f, 0f));

    // dz_i = p_i * (g_i - sum_j g_j p_j) with g = [1, 0, 0]
    assertVec(z.getGrad(),
            p[0] * (1f - p[0]), p[1] * (0f - p[0]), p[2] * (0f - p[0]));
  }

  @Test
  void softmaxGradientsSumToZero() {
    Tensor z = vec(true, 0.3f, -1f, 2f);

    Functions.softmax(z).backward(vec(2f, -1f, 0.5f));

    float sum = 0;
    for (float g : flat(z.getGrad())) {
      sum += g;
    }
    assertEquals(0f, sum, EPS);
  }

  // mse_loss

  @Test
  void mseOfIdenticalInputsIsZero() {
    assertVec(Functions.mse_loss(vec(1f, 2f, 3f), vec(1f, 2f, 3f)), 0f);
  }

  @Test
  void mseIsMeanOfSquaredErrors() {
    // errors are 1 and 3, so (1 + 9) / 2
    assertVec(Functions.mse_loss(vec(0f, 0f), vec(1f, 3f)), 5f);
  }

  @Test
  void mseIsSymmetric() {
    Tensor a = vec(1f, 5f, -2f);
    Tensor b = vec(0f, 2f, 4f);

    assertEquals(flat(Functions.mse_loss(a, b))[0], flat(Functions.mse_loss(b, a))[0], EPS);
  }

  @Test
  void mseReturnsSingleValue() {
    assertEquals(1, flat(Functions.mse_loss(vec(1f, 2f, 3f), vec(0f, 0f, 0f))).length);
  }

  @Test
  void mseOnMatricesAveragesAllElements() {
    Tensor a = new Tensor(new int[]{2, 2}, new float[]{1f, 2f, 3f, 4f});
    Tensor b = new Tensor(new int[]{2, 2}, new float[]{0f, 0f, 0f, 0f});

    // (1 + 4 + 9 + 16) / 4
    assertEquals(7.5f, flat(Functions.mse_loss(a, b))[0], EPS);
  }

  @Test
  void mseRejectsShapeMismatch() {
    assertThrows(IllegalArgumentException.class,
            () -> Functions.mse_loss(vec(1f, 2f), vec(1f, 2f, 3f)));
  }

  @Test
  void mseBackwardIsTwiceErrorOverN() {
    Tensor pred = vec(true, 0f, 0f);

    Functions.mse_loss(pred, vec(1f, 3f)).backward();

    // d/dpred mean((target - pred)^2) = 2 * (pred - target) / n
    assertVec(pred.getGrad(), -1f, -3f);
  }

  @Test
  void mseDoesNotGiveTargetAGradient() {
    Tensor target = vec(1f, 3f);

    Functions.mse_loss(vec(true, 0f, 0f), target).backward();

    assertNull(target.getGrad());
  }

  // one_hot

  @Test
  void oneHotSetsSingleIndex() {
    assertVec(Functions.one_hot(4, new int[]{2}, Device.CPU, false), 0f, 0f, 1f, 0f);
  }

  @Test
  void oneHotSetsEveryGivenIndex() {
    assertVec(Functions.one_hot(5, new int[]{0, 3, 4}, Device.CPU, false),
            1f, 0f, 0f, 1f, 1f);
  }

  @Test
  void oneHotWithNoIndexesIsAllZeros() {
    assertVec(Functions.one_hot(3, new int[]{}, Device.CPU, false), 0f, 0f, 0f);
  }

  @Test
  void oneHotHonorsRequiresGrad() {
    assertFalse(Functions.one_hot(3, new int[]{1}, Device.CPU, false).requiresGrad());
    assertTrue(Functions.one_hot(3, new int[]{1}, Device.CPU, true).requiresGrad());
  }

  @Test
  void oneHotRejectsIndexOutOfRange() {
    assertThrows(RuntimeException.class,
            () -> Functions.one_hot(3, new int[]{3}, Device.CPU, false));
    assertThrows(RuntimeException.class,
            () -> Functions.one_hot(3, new int[]{-1}, Device.CPU, false));
  }

  @Test
  void oneHotRejectsNonPositiveSize() {
    assertThrows(IllegalArgumentException.class,
            () -> Functions.one_hot(0, new int[]{}, Device.CPU, false));
  }

  // relu

  @Test
  void reluZeroesNegativesAndKeepsPositives() {
    assertVec(Functions.relu(vec(-2f, -0.5f, 0f, 0.5f, 3f)), 0f, 0f, 0f, 0.5f, 3f);
  }

  @Test
  void reluKeepsShape() {
    Tensor m = new Tensor(new int[]{2, 2}, new float[]{-1f, 2f, 3f, -4f});

    Tensor out = Functions.relu(m);

    assertArrayEquals(new int[]{2, 2}, out.getShape());
    assertArrayEquals(new float[]{0f, 2f, 3f, 0f}, flat(out));
  }

  @Test
  void reluBackwardPassesGradientOnlyWherePositive() {
    Tensor z = vec(true, -1f, 2f, 3f);

    Functions.relu(z).backward(vec(5f, 5f, 7f));

    assertVec(z.getGrad(), 0f, 5f, 7f);
  }

  // cross_entropy_loss

  @Test
  void crossEntropyIsNegativeLogProbabilityOfTrueClass() {
    float[] z = {2f, 1f, 0.1f};
    Tensor target = Functions.one_hot(3, new int[]{0}, Device.CPU, false);

    Tensor loss = Functions.cross_entropy_loss(vec(z), target);

    assertEquals((float) -Math.log(referenceSoftmax(z)[0]), flat(loss)[0], EPS);
  }

  @Test
  void crossEntropyOfUniformLogitsIsLogOfClassCount() {
    Tensor target = Functions.one_hot(4, new int[]{2}, Device.CPU, false);

    Tensor loss = Functions.cross_entropy_loss(vec(0f, 0f, 0f, 0f), target);

    assertEquals((float) Math.log(4.0), flat(loss)[0], EPS);
  }

  @Test
  void crossEntropyIsLowerWhenTrueClassScoresHigher() {
    Tensor target = Functions.one_hot(3, new int[]{1}, Device.CPU, false);

    float right = flat(Functions.cross_entropy_loss(vec(0f, 5f, 0f), target))[0];
    float wrong = flat(Functions.cross_entropy_loss(vec(5f, 0f, 0f), target))[0];

    assertTrue(right < wrong);
  }

  @Test
  void crossEntropyIsNeverNegative() {
    Tensor target = Functions.one_hot(3, new int[]{0}, Device.CPU, false);

    assertTrue(flat(Functions.cross_entropy_loss(vec(9f, 0f, 0f), target))[0] >= 0f);
  }

  @Test
  void crossEntropyReturnsSingleValue() {
    Tensor target = Functions.one_hot(3, new int[]{0}, Device.CPU, false);

    assertEquals(1, flat(Functions.cross_entropy_loss(vec(1f, 2f, 3f), target)).length);
  }

  @Test
  void crossEntropyBackwardIsProbabilitiesMinusTarget() {
    float[] z = {1f, 2f, 3f};
    Tensor logits = vec(true, z);
    Tensor target = Functions.one_hot(3, new int[]{1}, Device.CPU, false);
    float[] p = referenceSoftmax(z);

    Functions.cross_entropy_loss(logits, target).backward();

    assertVec(logits.getGrad(), p[0], p[1] - 1f, p[2]);
  }
}
