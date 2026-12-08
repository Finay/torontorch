package tensor.backend;

import jcuda.driver.JCudaDriver;
import tensor.Device;
import tensor.Tensor;

import java.util.EnumMap;
import java.util.HashMap;
import java.util.Map;

import jcuda.Pointer;
import jcuda.driver.CUfunction;
import jcuda.driver.CUmodule;
import tensor.storage.CudaStorage;

import java.io.InputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Arrays;

/**
 * The Cuda implementation of the backend interface
 * CudaBackend
 */
public class CudaBackend implements TensorBackend {


    private final Map<KernelModule, CUmodule> modules = new EnumMap<>(KernelModule.class);
    private final Map<String, CUfunction> functions = new HashMap<>();

    /**
     * Get a module for a kernel module
     * @param module
     * @return the module
     */
    private CUmodule module(KernelModule module) {
        return modules.computeIfAbsent(module, key -> {
            CUmodule currModule = new CUmodule();
            try (InputStream in = KernelModule.class.getResourceAsStream(module.path())) {
                if (in == null) {
                    throw new IllegalStateException("Missing kernel: " + module.path());
                }
                byte[] ptx = in.readAllBytes();
                byte[] terminated = Arrays.copyOf(ptx, ptx.length + 1);
                JCudaDriver.cuModuleLoadData(currModule, terminated);
                return currModule;
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
    
    }

    /**
     * Get the function for a module and kernel name
     * @param module
     * @param kernelName
     * @return the function
     */
    private CUfunction function(KernelModule module, String kernelName) {
        return functions.computeIfAbsent(module.path() + ":" + kernelName, key -> {
            CUmodule currModule = module(module);
            CUfunction function = new CUfunction();
            JCudaDriver.cuModuleGetFunction(function, currModule, kernelName);
            return function;
        });
    }

    /**
     * Launch a kernel
     * @param module
     * @param kernelName
     * @param kernelParameters
     * @param n
     */
    private void launchKernel(KernelModule module, String kernelName, Pointer kernelParameters, int n) {

        JCudaDriver.cuLaunchKernel(function(module, kernelName),
                (n + 255) / 256, 1, 1,
                256, 1, 1,
                0, null, kernelParameters, null);

        JCudaDriver.cuCtxSynchronize();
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
            throw new IllegalArgumentException("shape mismatch :(");
        }

        int rows = as[0];
        int inner = as[1];
        int cols = bs[1];

        Tensor x = a.contiguous();
        Tensor y = b.contiguous();
        Tensor c = Tensor.zeroes(new int[]{rows, cols}, Device.CUDA, a.requiresGrad() || b.requiresGrad());

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) x.getStorage()).pointer()),
                Pointer.to(((CudaStorage) y.getStorage()).pointer()),
                Pointer.to(((CudaStorage) c.getStorage()).pointer()),
                Pointer.to(new int[]{rows}),
                Pointer.to(new int[]{cols}),
                Pointer.to(new int[]{inner})
        );

        JCudaDriver.cuLaunchKernel(function(KernelModule.MATMUL, "tiled_register_matmul"),
                (cols + 127) / 128, (rows + 127) / 128, 1,
                16, 16, 1,
                0, null, kernelParameters, null);

        JCudaDriver.cuCtxSynchronize();
        return c;
    }

    /**    
     * Add two tensors
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#add(tensor.Tensor, tensor.Tensor)
     */
    public Tensor add(Tensor a, Tensor b) {
        Tensor c = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = c.getStorage().size();

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(((CudaStorage) c.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "add", kernelParameters, n);
        return c;
    }

      /**    
     * Subtract two tensors
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#subtract(tensor.Tensor, tensor.Tensor)
     */
    public Tensor subtract(Tensor a, Tensor b) {
        Tensor c = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = c.getStorage().size();

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(((CudaStorage) c.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "subtract", kernelParameters, n);
        return c;
    }

    /**    
     * Divide two tensors
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#divide(tensor.Tensor, tensor.Tensor)
     */
    public Tensor divide(Tensor a, Tensor b) {
        Tensor c = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = c.getStorage().size();

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(((CudaStorage) c.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "divide", kernelParameters, n);
        return c;
    }

    /**    
     * Sum a tensor
     * @param a
     * @see tensor.backend.TensorBackend#sum(tensor.Tensor)
     */
    public double sum(Tensor a) {
        int n = a.getStorage().size();
        CudaStorage total = new CudaStorage(1);

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(total.pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "sum", kernelParameters, n);

        double result = total.get(0);
        total.close();
        return result;
    }


    /**    
     * Get the dot product of two tensors
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#dot(tensor.Tensor, tensor.Tensor)
     */
    public Tensor dot(Tensor a, Tensor b) {
        int n = a.getStorage().size();
        Tensor c = Tensor.zeroes(new int[]{1}, Device.CUDA, false);

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(((CudaStorage) c.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "dot", kernelParameters, n);
        return c;
    }


     /**    
     * Add two tensors in place
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#add_(tensor.Tensor, tensor.Tensor)
     */
    public void add_(Tensor a, Tensor b) {
        int n = a.getStorage().size();

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "add_", kernelParameters, n);
    }

    /**    
     * Subtract two tensors in place
     * @param a first tensor
     * @param b second tensor
     * @see tensor.backend.TensorBackend#subtract_(tensor.Tensor, tensor.Tensor)
     */
    public void subtract_(Tensor a, Tensor b) {
        int n = a.getStorage().size();

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "subtract_", kernelParameters, n);
    }


    /**    
     * Use the exp function on a tensor
     * @param a tensor
     * @see tensor.backend.TensorBackend#exp(tensor.Tensor)
     */
    public Tensor exp(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = b.getStorage().size();

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "expKernel", kernelParameters, n);
        return b;
    }

    /**    
     * Use the log function on a tensor
     * @param a tensor
     * @see tensor.backend.TensorBackend#log(tensor.Tensor)
     */
    public Tensor log(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = b.getStorage().size();

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "logKernel", kernelParameters, n);
        return b;
    }

    /**    
     * Multiply two tensors (pointwise)
     * @param a tensor
     * @param b tensor
     * @see tensor.backend.TensorBackend#multiply(tensor.Tensor, tensor.Tensor)
     */
    public Tensor multiply(Tensor a, Tensor b) {
        Tensor c = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = c.getStorage().size();

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(((CudaStorage) c.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "multiply", kernelParameters, n);
        return c;
    }

    /**    
     * Negate a tensor
     * @param a tensor
     * @see tensor.backend.TensorBackend#negate(tensor.Tensor)
     */
    public Tensor negate(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = b.getStorage().size();

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "negate", kernelParameters, n);
        return b;
    }

    /**    
     * Use ReLU on a tensor
     * @param a tensor
     * @see tensor.backend.TensorBackend#relu(tensor.Tensor)
     */
    public Tensor relu(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = b.getStorage().size();

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "relu", kernelParameters, n);
        return b;
    }

    /**
     * Compute the backward of a relu
     * @param a the tensor
     * @param gradOut the gradient
     * @see tensor.backend.TensorBackend#reluBackward(tensor.Tensor, tensor.Tensor)
     */
    public Tensor reluBackward(Tensor a, Tensor gradOut) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = b.getStorage().size();

        Pointer kernelParameters = Pointer.to(
                Pointer.to(((CudaStorage) a.getStorage()).pointer()),
                Pointer.to(((CudaStorage) gradOut.getStorage()).pointer()),
                Pointer.to(((CudaStorage) b.getStorage()).pointer()),
                Pointer.to(new int[]{n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "reluBackward", kernelParameters, n);
        return b;
    }

    /**
     * Get the mean of a tensor
     * @param a tensor
     * @see tensor.backend.TensorBackend#mean(tensor.Tensor)
     */
    public Tensor mean(Tensor a) {
        Tensor b = Tensor.zeroes(new int[]{1}, Device.CUDA, a.requiresGrad());
        fill_(b, (float) (sum(a) / Tensor.flatDimension(a.getShape())));
        return b;
    }

    /**
     * Compute the backward of a mean
     * @param a the tensor
     * @param gradOut the gradient
     * @see tensor.backend.TensorBackend#meanBackward(tensor.Tensor, tensor.Tensor)
     */
    public Tensor meanBackward(Tensor a, Tensor gradOut) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        float grad = ((CudaStorage) gradOut.getStorage()).get(0);
        fill_(b, grad / Tensor.flatDimension(a.getShape()));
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
            throw new IllegalStateException("Broadcasting tensor must be scalar :(");
        }

        Tensor b = Tensor.zeroes(shape, Device.CUDA, a.requiresGrad());
        fill_(b, a.get(new int[]{0}));
        return b;
    }

    /**
     * Fill a tensor with a value in place
     * @param a tensor
     * @param val the value
     * @see tensor.backend.TensorBackend#fill_(tensor.Tensor, float)
     */
    public void fill_(Tensor a, float val) {
        CudaStorage storage = (CudaStorage) a.getStorage();
        JCudaDriver.cuMemsetD32(storage.pointer(), Float.floatToRawIntBits(val), storage.size());
    }
}
