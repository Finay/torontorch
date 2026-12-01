package tensor;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class TensorTest {
    @Test
    void rejectsNonPositiveShape() {
        assertThrows(IllegalArgumentException.class,
                () -> Tensor.zeroes(new int[]{2, 0}, Device.CPU, false));
    }

    @Test
    void constructorRejectsDataLengthMismatch() {
        assertThrows(IllegalArgumentException.class,
                () -> new Tensor(new int[]{2, 2}, new float[]{1f, 2f, 3f}));
        assertThrows(IllegalArgumentException.class,
                () -> new Tensor(new int[]{2}, new float[]{1f, 2f, 3f}));
    }

    @Test
    void constructorRejectsNonPositiveShape() {
        assertThrows(IllegalArgumentException.class,
                () -> new Tensor(new int[]{2, 0}, new float[]{}));
        assertThrows(IllegalArgumentException.class,
                () -> new Tensor(new int[]{-1, -2}, new float[]{1f, 2f}));
    }

    @Test
    void constructorStoresShapeAndData() {
        Tensor t = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});

        assertArrayEquals(new int[]{2, 3}, t.getShape());
        assertEquals(1f, t.get(new int[]{0, 0}));
        assertEquals(3f, t.get(new int[]{0, 2}));
        assertEquals(4f, t.get(new int[]{1, 0}));
        assertEquals(6f, t.get(new int[]{1, 2}));
    }

    @Test
    void constructorComputesContiguousStrides() {
        Tensor t = new Tensor(new int[]{2, 3, 4}, new float[24]);

        assertArrayEquals(new int[]{12, 4, 1}, t.getStrides());
    }

    @Test
    void constructorDefaultsToCpuAndNoGrad() {
        Tensor t = new Tensor(new int[]{2}, new float[]{1f, 2f});

        assertEquals(Device.CPU, t.getDevice());
        assertFalse(t.requiresGrad());
        assertNull(t.getGrad());
    }

    @Test
    void constructorHonorsRequiresGrad() {
        Tensor viaFlag = new Tensor(new int[]{2}, new float[]{1f, 2f}, true);
        Tensor viaFull = new Tensor(new int[]{2}, new float[]{1f, 2f}, Device.CPU, true);

        assertTrue(viaFlag.requiresGrad());
        assertTrue(viaFull.requiresGrad());
        assertEquals(Device.CPU, viaFlag.getDevice());
    }

    @Test
    void constructorHonorsExplicitDevice() {
        Tensor t = new Tensor(new int[]{2}, new float[]{1f, 2f}, Device.CPU);

        assertEquals(Device.CPU, t.getDevice());
        assertFalse(t.requiresGrad());
    }

    @Test
    void constructorCopiesShapeArray() {
        int[] shape = {2, 2};
        Tensor t = new Tensor(shape, new float[]{1f, 2f, 3f, 4f});

        shape[0] = 99;

        assertArrayEquals(new int[]{2, 2}, t.getShape());
    }

    @Test
    void constructorCopiesDataArray() {
        float[] data = {1f, 2f, 3f, 4f};
        Tensor t = new Tensor(new int[]{4}, data);

        data[0] = 99f;

        assertEquals(1f, t.get(new int[]{0}));
    }

    @Test
    void scalarConstructorMakesSingleElementTensor() {
        Tensor t = new Tensor(3.5f);

        assertArrayEquals(new int[]{1}, t.getShape());
        assertEquals(3.5f, t.get(new int[]{0}));
        assertEquals(Device.CPU, t.getDevice());
        assertFalse(t.requiresGrad());
    }

    @Test
    void constructorAcceptsOneDimensionalShape() {
        Tensor t = new Tensor(new int[]{3}, new float[]{7f, 8f, 9f});

        assertArrayEquals(new int[]{1}, t.getStrides());
        assertEquals(8f, t.get(new int[]{1}));
    }

    @Test
    void onesFillsEveryElementWithOne() {
        Tensor t = Tensor.ones(new int[]{2, 3}, Device.CPU, false);

        assertArrayEquals(new int[]{2, 3}, t.getShape());
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                assertEquals(1f, t.get(new int[]{i, j}));
            }
        }
    }

    @Test
    void onesHonorsDeviceAndRequiresGrad() {
        Tensor plain = Tensor.ones(new int[]{2}, Device.CPU, false);
        Tensor grad = Tensor.ones(new int[]{2}, Device.CPU, true);

        assertEquals(Device.CPU, plain.getDevice());
        assertFalse(plain.requiresGrad());
        assertTrue(grad.requiresGrad());
    }

    @Test
    void onesRejectsNonPositiveShape() {
        assertThrows(IllegalArgumentException.class,
                () -> Tensor.ones(new int[]{2, 0}, Device.CPU, false));
        assertThrows(IllegalArgumentException.class,
                () -> Tensor.ones(new int[]{-1}, Device.CPU, false));
    }

    @Test
    void randomHasRequestedShapeAndStrides() {
        Tensor t = Tensor.random(new int[]{3, 4}, Device.CPU, false);

        assertArrayEquals(new int[]{3, 4}, t.getShape());
        assertArrayEquals(new int[]{4, 1}, t.getStrides());
    }

    @Test
    void randomHonorsDeviceAndRequiresGrad() {
        Tensor plain = Tensor.random(new int[]{2}, Device.CPU, false);
        Tensor grad = Tensor.random(new int[]{2}, Device.CPU, true);

        assertEquals(Device.CPU, plain.getDevice());
        assertFalse(plain.requiresGrad());
        assertTrue(grad.requiresGrad());
    }

    @Test
    void randomRejectsNonPositiveShape() {
        assertThrows(IllegalArgumentException.class,
                () -> Tensor.random(new int[]{0, 2}, Device.CPU, false));
    }

    @Test
    void randomProducesFiniteVaryingValues() {
        int n = 1000;
        Tensor t = Tensor.random(new int[]{n}, Device.CPU, false);

        boolean varies = false;
        float first = t.get(new int[]{0});
        for (int i = 0; i < n; i++) {
            float v = t.get(new int[]{i});
            assertTrue(Float.isFinite(v));
            if (v != first) {
                varies = true;
            }
        }
        assertTrue(varies);
    }

    @Test
    void randomIsRoughlyStandardNormal() {
        int n = 20000;
        Tensor t = Tensor.random(new int[]{n}, Device.CPU, false);

        double sum = 0;
        for (int i = 0; i < n; i++) {
            sum += t.get(new int[]{i});
        }
        double mean = sum / n;

        double sq = 0;
        for (int i = 0; i < n; i++) {
            double d = t.get(new int[]{i}) - mean;
            sq += d * d;
        }
        double std = Math.sqrt(sq / n);

        assertEquals(0.0, mean, 0.05);
        assertEquals(1.0, std, 0.05);
    }

    @Test
    void randomCallsProduceDifferentTensors() {
        Tensor a = Tensor.random(new int[]{16}, Device.CPU, false);
        Tensor b = Tensor.random(new int[]{16}, Device.CPU, false);

        boolean differs = false;
        for (int i = 0; i < 16; i++) {
            if (a.get(new int[]{i}) != b.get(new int[]{i})) {
                differs = true;
            }
        }
        assertTrue(differs);
    }
}
