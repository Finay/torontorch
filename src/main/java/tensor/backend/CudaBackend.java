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

public class CudaBackend implements TensorBackend {


    private final Map<KernelModule, CUmodule> modules = new EnumMap<>(KernelModule.class);
    private final Map<String, CUfunction> functions = new HashMap<>();

    private CUmodule module(KernelModule module) {
        return modules.computeIfAbsent(module, key -> {
            CUmodule currModule = new CUmodule();
            JCudaDriver.cuModuleLoad(currModule, module.path());
            return currModule;
        });
    } 
    private CUfunction function(KernelModule module, String kernelName) {
        return functions.computeIfAbsent(module.path() + ":" + kernelName, key -> {
            CUmodule currModule = module(module);
            CUfunction function = new CUfunction();
            JCudaDriver.cuModuleGetFunction(function, currModule, kernelName);
            return function;
        });
    }

    private void launchKernel(KernelModule module, String kernelName, Pointer kernelParameters, int n) {

        JCudaDriver.cuLaunchKernel(function(module, kernelName),
            (n + 255) / 256, 1, 1,
            256, 1, 1,
            0, null, kernelParameters, null);

        JCudaDriver.cuCtxSynchronize();
    }

    public Tensor matmul(Tensor a, Tensor b) {
        int[] as = a.getShape();
        int[] bs = b.getShape();

        if (as.length != 2 || bs.length != 2 || as[1] != bs[0]) {
            throw new IllegalArgumentException("shape mismatch :(");
        }

        int M = as[0];
        int K = as[1];
        int N = bs[1];

        Tensor x = a.contiguous();
        Tensor y = b.contiguous();
        Tensor c = Tensor.zeroes(new int[]{M, N}, Device.CUDA, a.requiresGrad() || b.requiresGrad());

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) x.getStorage()).pointer()),
            Pointer.to(((CudaStorage) y.getStorage()).pointer()),
            Pointer.to(((CudaStorage) c.getStorage()).pointer()),
            Pointer.to(new int[] {M}),
            Pointer.to(new int[] {N}),
            Pointer.to(new int[] {K})
        );

        JCudaDriver.cuLaunchKernel(function(KernelModule.MATMUL, "tiled_register_matmul"),
        (N + 127) / 128, (M + 127) / 128, 1,
        16, 16, 1,
        0, null, kernelParameters, null);

        JCudaDriver.cuCtxSynchronize();
        return c;
    }

    public Tensor add(Tensor a, Tensor b) {
        Tensor c = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = c.getStorage().size();

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(((CudaStorage) c.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "add", kernelParameters, n);
        return c;
    }

    public Tensor subtract(Tensor a, Tensor b) {
        Tensor c = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = c.getStorage().size();

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(((CudaStorage) c.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "subtract", kernelParameters, n);
        return c;
    }

    public Tensor divide(Tensor a, Tensor b) {
        Tensor c = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = c.getStorage().size();

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(((CudaStorage) c.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "divide", kernelParameters, n);
        return c;
    }

    public double sum(Tensor a) {
        int n = a.getStorage().size();
        CudaStorage total = new CudaStorage(1);

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(total.pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "sum", kernelParameters, n);
        
        double result = total.get(0);
        total.close();
        return result;
    }

    public Tensor dot(Tensor a, Tensor b) {
        int n = a.getStorage().size();
        Tensor c = Tensor.zeroes(new int[] {1}, Device.CUDA, false);

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(((CudaStorage) c.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "dot", kernelParameters, n);
        return c;
    }

    public void add_(Tensor a, Tensor b) {
        int n = a.getStorage().size();

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "add_", kernelParameters, n);
    }

    public void subtract_(Tensor a, Tensor b) {
        int n = a.getStorage().size();

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "subtract_", kernelParameters, n);
    }

    public Tensor exp(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = b.getStorage().size();

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "expKernel", kernelParameters, n);
        return b;
    }

    public Tensor log(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = b.getStorage().size();

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "logKernel", kernelParameters, n);
        return b;
    }

    public Tensor multiply(Tensor a, Tensor b) {
        Tensor c = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = c.getStorage().size();

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(((CudaStorage) c.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "multiply", kernelParameters, n);
        return c;
    }

    public Tensor negate(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = b.getStorage().size();

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "negate", kernelParameters, n);
        return b;
    }

    public Tensor relu(Tensor a) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = b.getStorage().size();

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "relu", kernelParameters, n);
        return b;
    }

    public Tensor reluBackward(Tensor a, Tensor gradOut) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        int n = b.getStorage().size();

        Pointer kernelParameters = Pointer.to(
            Pointer.to(((CudaStorage) a.getStorage()).pointer()),
            Pointer.to(((CudaStorage) gradOut.getStorage()).pointer()),
            Pointer.to(((CudaStorage) b.getStorage()).pointer()),
            Pointer.to(new int[] {n})
        );

        launchKernel(KernelModule.ELEMENTWISE, "reluBackward", kernelParameters, n);
        return b;
    }

    public Tensor mean(Tensor a) {
        Tensor b = Tensor.zeroes(new int[]{1}, Device.CUDA, a.requiresGrad());
        fill_(b, (float) (sum(a) / Tensor.flatDimension(a.getShape())));
        return b;
    }

    public Tensor meanBackward(Tensor a, Tensor gradOut) {
        Tensor b = Tensor.zeroes(a.getShape(), Device.CUDA, false);
        float grad = ((CudaStorage) gradOut.getStorage()).get(0);
        fill_(b, grad / Tensor.flatDimension(a.getShape()));
        return b;
    }

    public Tensor broadcast(int[] shape, Tensor a) {
        if (Tensor.flatDimension(a.getShape()) != 1) {
            throw new IllegalStateException("Broadcasting tensor must be scalar :(");
        }

        Tensor b = Tensor.zeroes(shape, Device.CUDA, a.requiresGrad());
        fill_(b, a.get(new int[]{0}));
        return b;
    }

    public void fill_(Tensor a, float val) {
        CudaStorage storage = (CudaStorage) a.getStorage();
        JCudaDriver.cuMemsetD32(storage.pointer(), Float.floatToRawIntBits(val), storage.size());
    }
}