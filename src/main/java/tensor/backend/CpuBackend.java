package tensor.backend;

import tensor.Tensor;
import tensor.Device;
import tensor.storage.CpuStorage;

import java.util.ArrayList;
import java.util.List;
import java.util.Arrays;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Callable;
import java.util.concurrent.Future;

import java.util.concurrent.Executors;

/**
 * The CPU implementation of the backend interface
 * CpuBackend
 */
public class CpuBackend implements TensorBackend {

    private final int numThreads;
    private final ExecutorService pool;
    private static final int SERIAL_THRESH = 32_768;

    /**
     * A task to run over a range of indices
     */
    @FunctionalInterface
    private interface RangeTask {
        void run(int start, int end);
    }

    /**
     * Initializes the CPU Backend
     * <p>
     * For debugging, reference java docs on concurrency, thread pools, lambdas.
     */
    public CpuBackend() {
        this.numThreads = Runtime.getRuntime().availableProcessors();
        this.pool = Executors.newFixedThreadPool(numThreads, r -> {
            Thread t = new Thread(r, "cpu-backend");
            t.setDaemon(true);
            return t;
        });
    }

    /**
     * Run a task in parallel over n elements
     * @param n
     * @param task
     */
    private void parallelFor(int n, RangeTask task) {
        parallelFor(n, n, task);
    }

    /**
     * Run a task in parallel over n elements
     * @param n
     * @param work
     * @param task
     */
    private void parallelFor(int n, long work, RangeTask task) {
        if (work < SERIAL_THRESH || n < 2) {
            task.run(0, n);
            return;
        }

        int chunks = Math.min(numThreads, n);
        List<Callable<Void>> jobs = new ArrayList<>(chunks);

        for (int c = 0; c < chunks; c++) {
            int start = (int) ((long) n * c / chunks);
            int end = (int) ((long) n * (c + 1) / chunks);
            jobs.add(() -> {
                task.run(start, end);
                return null;
            });
        }

        try {
            for (Future<Void> f : pool.invokeAll(jobs)) {
                f.get();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException(e);
        } catch (ExecutionException e) {
            throw new RuntimeException(e);
        }
    }

    /**
     * Get the floats of a tensor
     * @param tens
     * @return the floats
     */
    private static float[] floats(Tensor tens) {
        return ((CpuStorage) tens.getStorage()).floats();
    }

    /**
     * Get the floats of a contiguous copy of a tensor
     * @param tens
     * @return the floats
     */
    private static float[] contig(Tensor tens) {
        return floats(tens.contiguous());
    }

    /**
     * Check that two tensors have the same shape
     * @param a
     * @param b
     */
    private static void checkElementwise(Tensor a, Tensor b) {
        if (!Arrays.equals(a.getShape(), b.getShape())) {
            throw new IllegalArgumentException("Shape Mistmatch");
        }
    }

    /**
     * Matrix multiply two tensors
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#matmul(tensor.Tensor, tensor.Tensor)
     */
    public Tensor matmul(Tensor a, Tensor b) {
        int[] as = a.getShape();
        int[] bs = b.getShape();

        if (as.length != 2 || bs.length != 2 || as[1] != bs[0]) {
            throw new IllegalArgumentException("Shape Mismatch");
        }

        int rows = as[0];
        int inner = as[1];
        int cols = bs[1];

        Tensor c = Tensor.zeroes(new int[]{rows, cols}, Device.CPU, a.requiresGrad() || b.requiresGrad());

        float[] x = floats(a);
        float[] y = floats(b);
        float[] z = floats(c);

        int[] sa = a.getStrides();
        int[] sb = b.getStrides();

        int sa0 = sa[0];
        int sa1 = sa[1];
        int sb0 = sb[0];
        int sb1 = sb[1];

        parallelFor(rows, (long) rows * cols * inner, (s, e) -> {
            for (int i = s; i < e; i++) {
                int rowC = i * cols;
                for (int k = 0; k < inner; k++) {
                    float aik = x[i * sa0 + k * sa1];
                    int rowB = k * sb0;
                    for (int j = 0; j < cols; j++) {
                        z[rowC + j] += aik * y[rowB + j * sb1];
                    }
                }
            }
        });

        return c;
    }

    /**
     * Add two tensors
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#add(tensor.Tensor, tensor.Tensor)
     */
    public Tensor add(Tensor a, Tensor b) {
        checkElementwise(a, b);
        Tensor c = Tensor.zeroes(a.getShape(), Device.CPU, a.requiresGrad() || b.requiresGrad());

        float[] x = contig(a);
        float[] y = contig(b);
        float[] z = contig(c);

        parallelFor(z.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                z[i] = x[i] + y[i];
            }
        });

        return c;
    }

    /**
     * Subtract two tensors
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#subtract(tensor.Tensor, tensor.Tensor)
     */
    public Tensor subtract(Tensor a, Tensor b) {
        checkElementwise(a, b);
        Tensor c = Tensor.zeroes(a.getShape(), Device.CPU, a.requiresGrad() || b.requiresGrad());

        float[] x = contig(a);
        float[] y = contig(b);
        float[] z = contig(c);

        parallelFor(z.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                z[i] = x[i] - y[i];
            }
        });

        return c;
    }

    /**
     * Divide two tensors
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#divide(tensor.Tensor, tensor.Tensor)
     */
    public Tensor divide(Tensor a, Tensor b) {
        checkElementwise(a, b);
        Tensor c = Tensor.zeroes(a.getShape(), Device.CPU, a.requiresGrad() || b.requiresGrad());

        float[] x = contig(a);
        float[] y = contig(b);
        float[] z = contig(c);

        parallelFor(z.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                z[i] = x[i] / y[i];
            }
        });

        return c;
    }

    /**
     * Multiply two tensors (pointwise)
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#multiply(tensor.Tensor, tensor.Tensor)
     */
    public Tensor multiply(Tensor a, Tensor b) {
        checkElementwise(a, b);
        Tensor c = Tensor.zeroes(a.getShape(), Device.CPU, a.requiresGrad() || b.requiresGrad());

        float[] x = contig(a);
        float[] y = contig(b);
        float[] z = contig(c);

        parallelFor(z.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                z[i] = x[i] * y[i];
            }
        });

        return c;
    }

    /**
     * Negate a tensor
     * @param a tensor
     * @see tensor.backend.TensorBackend#negate(tensor.Tensor)
     */
    public Tensor negate(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), a.getDevice(), a.requiresGrad());

        float[] x = contig(a);
        float[] y = contig(b);

        parallelFor(y.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                y[i] = -x[i];
            }
        });

        return b;
    }


    /**
     * Use ReLU on a tensor
     * @param a tensor
     * @see tensor.backend.TensorBackend#relu(tensor.Tensor)
     */
    public Tensor relu(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), a.getDevice(), a.requiresGrad());

        float[] x = contig(a);
        float[] y = contig(b);

        parallelFor(y.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                y[i] = Math.max(0.0f, x[i]);
            }
        });

        return b;
    }

    /**
     * Compute the backward of a relu
     * @param a the tensor
     * @param grad the gradient
     * @see tensor.backend.TensorBackend#reluBackward(tensor.Tensor, tensor.Tensor)
     */
    public Tensor reluBackward(Tensor a, Tensor grad) {
        checkElementwise(a, grad);
        Tensor b = Tensor.zeroes(a.getShape(), Device.CPU, false);

        float[] x = contig(a);
        float[] g = contig(grad);
        float[] y = contig(b);

        parallelFor(y.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                y[i] = x[i] > 0.0f ? g[i] : 0.0f;
            }
        });

        return b;

    }


    /**
     * Sum a tensor
     * @param a tensor
     * @see tensor.backend.TensorBackend#sum(tensor.Tensor)
     */
    public double sum(Tensor a) {
        float[] x = floats(a);
        final double[] acc = {0.0};

        parallelFor(x.length, (s, e) -> {
            double local = 0.0;
            for (int i = s; i < e; i++) {
                local += x[i];
            }

            synchronized (acc) {
                acc[0] += local;
            }
        });

        return acc[0];
    }

    /**
     * Fill a tensor with a value in place
     * @param a tensor
     * @param val the value
     * @see tensor.backend.TensorBackend#fill_(tensor.Tensor, float)
     */
    public void fill_(Tensor a, float val) {
        float[] x = floats(a);
        parallelFor(x.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                x[i] = val;
            }
        });
    }

    /**
     * Get the dot product of two tensors
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#dot(tensor.Tensor, tensor.Tensor)
     */
    public Tensor dot(Tensor a, Tensor b) {
        checkElementwise(a, b);

        float[] x = contig(a);
        float[] y = contig(b);
        final double[] acc = {0.0};

        parallelFor(x.length, (s, e) -> {
            double local = 0.0;
            for (int i = s; i < e; i++) {
                local += x[i] * y[i];
            }
            synchronized (acc) {
                acc[0] += local;
            }
        });

        return new Tensor((float) acc[0]);
    }

    /**
     * Add two tensors in place
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#add_(tensor.Tensor, tensor.Tensor)
     */
    public void add_(Tensor a, Tensor b) {
        checkElementwise(a, b);

        float[] x = floats(a);
        float[] y = contig(b);

        parallelFor(x.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                x[i] += y[i];
            }
        });
    }

    /**
     * Subtract two tensors in place
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#subtract_(tensor.Tensor, tensor.Tensor)
     */
    public void subtract_(Tensor a, Tensor b) {
        checkElementwise(a, b);

        float[] x = floats(a);
        float[] y = contig(b);

        parallelFor(x.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                x[i] -= y[i];
            }
        });
    }

    /**
     * Use the exp function on a tensor
     * @param a tensor
     * @see tensor.backend.TensorBackend#exp(tensor.Tensor)
     */
    public Tensor exp(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CPU, a.requiresGrad());

        float[] x = contig(a);
        float[] y = floats(b);

        parallelFor(x.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                y[i] = (float) Math.exp((double) x[i]);
            }
        });

        return b;
    }

    /**
     * Use the log function on a tensor
     * @param a tensor
     * @see tensor.backend.TensorBackend#log(tensor.Tensor)
     */
    public Tensor log(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CPU, a.requiresGrad());
        float[] x = contig(a);
        float[] y = floats(b);

        parallelFor(x.length, (s, e) -> {
            for (int i = s; i < e; i++) {
                y[i] = (float) Math.log((double) x[i]);
            }
        });

        return b;
    }

    /**
     * Get the mean of a tensor
     * @param a tensor
     * @see tensor.backend.TensorBackend#mean(tensor.Tensor)
     */
    public Tensor mean(Tensor a) {
        Tensor b = Tensor.zeroes(new int[]{1}, Device.CPU, a.requiresGrad());
        fill_(b, (float) (sum(a) / Tensor.flatDimension(a.getShape())));
        return b;
    }

    /**
     * Broadcast a scalar tensor to a shape
     * @param shape the target shape
     * @param a the scalar tensor
     * @see tensor.backend.TensorBackend#broadcast(int[], tensor.Tensor)
     */
    public Tensor broadcast(int[] shape, Tensor a) {
        if (Tensor.flatDimension(a.getShape()) != 1) {
            throw new IllegalStateException(
                    "Broadcasting tensor must be scalar :("
            );
        }

        float[] data = new float[Tensor.flatDimension(shape)];
        Arrays.fill(data, a.get(new int[]{0}));
        return new Tensor(shape, data, a.getDevice(), a.requiresGrad());
    }

    /**
     * Compute the backward of a mean
     * @param a the tensor
     * @param gradOut the gradient
     * @see tensor.backend.TensorBackend#meanBackward(tensor.Tensor, tensor.Tensor)
     */
    public Tensor meanBackward(Tensor a, Tensor gradOut) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CPU, false);
        fill_(b, floats(gradOut)[0] / Tensor.flatDimension(a.getShape()));
        return b;
    }

}
