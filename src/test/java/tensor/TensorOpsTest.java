package tensor;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class TensorOpsTest {
    private static final float EPS = 1e-5f;

    private static Tensor vec(boolean requiresGrad, float... data) {
        return new Tensor(new int[]{data.length}, data, requiresGrad);
    }

    private static Tensor vec(float... data) {
        return vec(false, data);
    }

    private static void assertVec(Tensor t, float... expected) {
        assertArrayEquals(new int[]{expected.length}, t.getShape());
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], t.get(new int[]{i}), EPS);
        }
    }

    private static void assertMat(Tensor t, int rows, int cols, float... expected) {
        assertArrayEquals(new int[]{rows, cols}, t.getShape());
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                assertEquals(expected[i * cols + j], t.get(new int[]{i, j}), EPS);
            }
        }
    }

    private static Tensor ones(int... shape) {
        return Tensor.ones(shape, Device.CPU, false);
    }

    // add

    @Test
    void addAddsElementwise() {
        assertVec(TensorOps.add(vec(1f, 2f, 3f), vec(10f, 20f, 30f)), 11f, 22f, 33f);
    }

    @Test
    void addDoesNotMutateInputs() {
        Tensor a = vec(1f, 2f);
        Tensor b = vec(3f, 4f);

        TensorOps.add(a, b);

        assertVec(a, 1f, 2f);
        assertVec(b, 3f, 4f);
    }

    @Test
    void addRejectsShapeMismatch() {
        assertThrows(IllegalArgumentException.class,
                () -> TensorOps.add(vec(1f, 2f), vec(1f, 2f, 3f)));
    }

    @Test
    void addPropagatesRequiresGrad() {
        assertFalse(TensorOps.add(vec(1f), vec(2f)).requiresGrad());
        assertTrue(TensorOps.add(vec(true, 1f), vec(2f)).requiresGrad());
        assertTrue(TensorOps.add(vec(1f), vec(true, 2f)).requiresGrad());
    }

    @Test
    void addBackwardGivesUpstreamGradToBoth() {
        Tensor a = vec(true, 1f, 2f);
        Tensor b = vec(true, 3f, 4f);

        TensorOps.add(a, b).backward(ones(2));

        assertVec(a.getGrad(), 1f, 1f);
        assertVec(b.getGrad(), 1f, 1f);
    }

    @Test
    void addBackwardSkipsInputsWithoutGrad() {
        Tensor a = vec(true, 1f, 2f);
        Tensor b = vec(3f, 4f);

        TensorOps.add(a, b).backward(ones(2));

        assertVec(a.getGrad(), 1f, 1f);
        assertNull(b.getGrad());
    }

    @Test
    void addBackwardAccumulatesWhenInputUsedTwice() {
        Tensor a = vec(true, 1f, 2f);

        TensorOps.add(a, a).backward(ones(2));

        assertVec(a.getGrad(), 2f, 2f);
    }

    // subtract

    @Test
    void subtractSubtractsElementwise() {
        assertVec(TensorOps.subtract(vec(10f, 20f), vec(1f, 5f)), 9f, 15f);
    }

    @Test
    void subtractRejectsShapeMismatch() {
        assertThrows(IllegalArgumentException.class,
                () -> TensorOps.subtract(vec(1f, 2f), vec(1f)));
    }

    @Test
    void subtractBackwardNegatesGradForSecondOperand() {
        Tensor a = vec(true, 5f, 6f);
        Tensor b = vec(true, 1f, 2f);

        TensorOps.subtract(a, b).backward(ones(2));

        assertVec(a.getGrad(), 1f, 1f);
        assertVec(b.getGrad(), -1f, -1f);
    }

    // divide

    @Test
    void divideDividesElementwise() {
        assertVec(TensorOps.divide(vec(8f, 9f), vec(2f, 3f)), 4f, 3f);
    }

    @Test
    void divideRejectsShapeMismatch() {
        assertThrows(IllegalArgumentException.class,
                () -> TensorOps.divide(vec(1f, 2f), vec(1f)));
    }

    @Test
    void divideBackwardUsesQuotientRule() {
        Tensor a = vec(true, 2f, 6f);
        Tensor b = vec(true, 4f, 3f);

        TensorOps.divide(a, b).backward(ones(2));

        assertVec(a.getGrad(), 0.25f, 1f / 3f);
        assertVec(b.getGrad(), -2f / 16f, -6f / 9f);
    }

    // matmul

    @Test
    void matmulMultipliesMatrices() {
        Tensor a = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});
        Tensor b = new Tensor(new int[]{3, 2}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});

        assertMat(TensorOps.matmul(a, b), 2, 2, 22f, 28f, 49f, 64f);
    }

    @Test
    void matmulWithIdentityKeepsMatrix() {
        Tensor a = new Tensor(new int[]{2, 2}, new float[]{1f, 2f, 3f, 4f});
        Tensor eye = new Tensor(new int[]{2, 2}, new float[]{1f, 0f, 0f, 1f});

        assertMat(TensorOps.matmul(a, eye), 2, 2, 1f, 2f, 3f, 4f);
    }

    @Test
    void matmulAcceptsTransposedView() {
        Tensor a = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});

        // a * a^T = [[14, 32], [32, 77]]
        assertMat(TensorOps.matmul(a, a.transpose()), 2, 2, 14f, 32f, 32f, 77f);
    }

    @Test
    void matmulRejectsInnerDimensionMismatch() {
        Tensor a = new Tensor(new int[]{2, 3}, new float[6]);
        Tensor b = new Tensor(new int[]{2, 3}, new float[6]);

        assertThrows(IllegalArgumentException.class, () -> TensorOps.matmul(a, b));
    }

    @Test
    void matmulRejectsNonMatrixInputs() {
        Tensor v = vec(1f, 2f, 3f);
        Tensor m = new Tensor(new int[]{3, 1}, new float[]{1f, 2f, 3f});

        assertThrows(IllegalArgumentException.class, () -> TensorOps.matmul(v, m));
    }

    @Test
    void matmulBackwardComputesBothGradients() {
        Tensor a = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f}, true);
        Tensor b = new Tensor(new int[]{3, 2}, new float[]{1f, 2f, 3f, 4f, 5f, 6f}, true);

        TensorOps.matmul(a, b).backward(ones(2, 2));

        // dA = ones * b^T, dB = a^T * ones
        assertMat(a.getGrad(), 2, 3, 3f, 7f, 11f, 3f, 7f, 11f);
        assertMat(b.getGrad(), 3, 2, 5f, 5f, 7f, 7f, 9f, 9f);
    }

    // dot

    @Test
    void dotComputesScalarInnerProduct() {
        Tensor out = TensorOps.dot(vec(1f, 2f, 3f), vec(4f, 5f, 6f));

        assertVec(out, 32f);
    }

    @Test
    void dotRejectsShapeMismatch() {
        assertThrows(IllegalArgumentException.class,
                () -> TensorOps.dot(vec(1f, 2f), vec(1f, 2f, 3f)));
    }

    @Test
    void dotBackwardSwapsOperands() {
        Tensor a = vec(true, 1f, 2f, 3f);
        Tensor b = vec(true, 4f, 5f, 6f);

        TensorOps.dot(a, b).backward();

        assertVec(a.getGrad(), 4f, 5f, 6f);
        assertVec(b.getGrad(), 1f, 2f, 3f);
    }

    // in-place ops

    @Test
    void addInPlaceMutatesFirstOperand() {
        Tensor a = vec(1f, 2f);
        Tensor b = vec(3f, 4f);

        TensorOps.add_(a, b);

        assertVec(a, 4f, 6f);
        assertVec(b, 3f, 4f);
    }

    @Test
    void subtractInPlaceMutatesFirstOperand() {
        Tensor a = vec(5f, 6f);
        Tensor b = vec(1f, 2f);

        TensorOps.subtract_(a, b);

        assertVec(a, 4f, 4f);
        assertVec(b, 1f, 2f);
    }

    @Test
    void inPlaceOpsRejectShapeMismatch() {
        assertThrows(IllegalArgumentException.class,
                () -> TensorOps.add_(vec(1f, 2f), vec(1f)));
        assertThrows(IllegalArgumentException.class,
                () -> TensorOps.subtract_(vec(1f, 2f), vec(1f)));
    }

    @Test
    void inPlaceOpsRejectTensorsRequiringGrad() {
        assertThrows(IllegalStateException.class,
                () -> TensorOps.add_(vec(true, 1f), vec(2f)));
        assertThrows(IllegalStateException.class,
                () -> TensorOps.add_(vec(1f), vec(true, 2f)));
        assertThrows(IllegalStateException.class,
                () -> TensorOps.subtract_(vec(true, 1f), vec(2f)));
        assertThrows(IllegalStateException.class,
                () -> TensorOps.subtract_(vec(1f), vec(true, 2f)));
    }

    // exp

    @Test
    void expAppliesElementwise() {
        assertVec(TensorOps.exp(vec(0f, 1f, -1f)),
                1f, (float) Math.E, (float) Math.exp(-1.0));
    }

    @Test
    void expPropagatesRequiresGrad() {
        assertFalse(TensorOps.exp(vec(1f)).requiresGrad());
        assertTrue(TensorOps.exp(vec(true, 1f)).requiresGrad());
    }

    @Test
    void expBackwardScalesByUpstreamGradient() {
        Tensor a = vec(true, 0f, 1f);

        TensorOps.exp(a).backward(vec(2f, 3f));

        assertNotNull(a.getGrad());
        assertVec(a.getGrad(), 2f, 3f * (float) Math.E);
    }

    // log

    @Test
    void logAppliesElementwise() {
        assertVec(TensorOps.log(vec(1f, (float) Math.E, 0.5f, 10f)),
                0f, 1f, (float) Math.log(0.5), (float) Math.log(10.0));
    }

    @Test
    void logKeepsShapeOfMatrix() {
        Tensor a = new Tensor(new int[]{2, 2}, new float[]{1f, 2f, 4f, 8f});

        assertMat(TensorOps.log(a), 2, 2,
                0f, (float) Math.log(2.0), (float) Math.log(4.0), (float) Math.log(8.0));
    }

    @Test
    void logAcceptsTransposedView() {
        Tensor a = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});

        Tensor out = TensorOps.log(a.transpose());

        assertMat(out, 3, 2,
                (float) Math.log(1.0), (float) Math.log(4.0),
                (float) Math.log(2.0), (float) Math.log(5.0),
                (float) Math.log(3.0), (float) Math.log(6.0));
    }

    @Test
    void logDoesNotMutateInput() {
        Tensor a = vec(1f, 2f, 3f);

        TensorOps.log(a);

        assertVec(a, 1f, 2f, 3f);
    }

    @Test
    void logOfZeroIsNegativeInfinity() {
        assertEquals(Float.NEGATIVE_INFINITY, TensorOps.log(vec(0f)).get(new int[]{0}));
    }

    @Test
    void logOfNegativeIsNaN() {
        assertTrue(Float.isNaN(TensorOps.log(vec(-1f)).get(new int[]{0})));
    }

    @Test
    void logPropagatesRequiresGrad() {
        assertFalse(TensorOps.log(vec(1f)).requiresGrad());
        assertTrue(TensorOps.log(vec(true, 1f)).requiresGrad());
    }

    @Test
    void logUndoesExp() {
        assertVec(TensorOps.log(TensorOps.exp(vec(-2f, 0f, 1.5f))), -2f, 0f, 1.5f);
    }

    @Test
    void logBackwardIsReciprocalOfInput() {
        Tensor a = vec(true, 1f, 2f, 4f);

        TensorOps.log(a).backward(ones(3));

        // d/da log(a) = 1 / a
        assertVec(a.getGrad(), 1f, 0.5f, 0.25f);
    }

    @Test
    void logBackwardScalesByUpstreamGradient() {
        Tensor a = vec(true, 1f, 2f);

        TensorOps.log(a).backward(vec(2f, 3f));

        assertVec(a.getGrad(), 2f, 1.5f);
    }

    @Test
    void logBackwardThroughExpIsIdentity() {
        Tensor a = vec(true, -1f, 0f, 2f);

        TensorOps.log(TensorOps.exp(a)).backward(ones(3));

        assertVec(a.getGrad(), 1f, 1f, 1f);
    }

    @Test
    void logBackwardSkippedWithoutRequiresGrad() {
        Tensor a = vec(1f, 2f);

        TensorOps.log(a);

        assertNull(a.getGrad());
    }

    // chaining

    @Test
    void backwardFlowsThroughChainedOps() {
        Tensor a = vec(true, 1f, 2f);
        Tensor b = vec(true, 3f, 4f);

        // d/da dot(a + b, a) = 2a + b, d/db = a
        Tensor sum = TensorOps.add(a, b);
        TensorOps.dot(sum, a).backward();

        assertVec(a.getGrad(), 5f, 8f);
        assertVec(b.getGrad(), 1f, 2f);
    }
}
