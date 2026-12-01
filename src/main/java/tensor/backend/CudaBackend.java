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
        throw new UnsupportedOperationException("Not implemented yet");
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
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public Tensor log(Tensor a) {
        throw new UnsupportedOperationException("Not implemented yet");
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
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public Tensor relu(Tensor a) {
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public Tensor reluBackward(Tensor a, Tensor gradOut) {
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public Tensor mean(Tensor a) {
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public Tensor meanBackward(Tensor a, Tensor gradOut) {
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public Tensor broadcast(int[] shape, Tensor a) {throw new UnsupportedOperationException("Not implemented yet");}

    public void fill_(Tensor a, float val) {
        throw new UnsupportedOperationException("Not implemented yet");
    }
}