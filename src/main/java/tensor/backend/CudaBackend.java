package tensor.backend;

import jcuda.driver.JCudaDriver;
import tensor.Device;
import tensor.Tensor;

import java.util.HashMap;
import java.util.Map;

import jcuda.Pointer;
import jcuda.driver.CUfunction;
import jcuda.driver.CUmodule;
import tensor.storage.CudaStorage;

public class CudaBackend implements TensorBackend {


    private final Map<String, CUmodule> modules = new HashMap<>();
    private final Map<String, CUfunction> functions = new HashMap<>();

    private CUmodule module(String ptxSrc) {
        return modules.computeIfAbsent(ptxSrc, key -> {
            CUmodule module = new CUmodule();
            JCudaDriver.cuModuleLoad(module, ptxSrc);
            return module;
        });
    } 
    private CUfunction function(String ptxSrc, String kernelName) {
        return functions.computeIfAbsent(ptxSrc + ":" + kernelName, key -> {
            CUmodule module = module(ptxSrc);
            CUfunction function = new CUfunction();
            JCudaDriver.cuModuleGetFunction(function, module, kernelName);
            return function;
        });
    }
    private void launchKernel(String ptxSrc, String kernelName, Pointer kernelParameters, int n) {

        JCudaDriver.cuLaunchKernel(function(ptxSrc, kernelName),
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

        launchKernel("src/main/resources/ptx/elementwise.ptx", "add", kernelParameters, n);
        return c;
    }

    public Tensor subtract(Tensor a, Tensor b) {
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public Tensor divide(Tensor a, Tensor b) {
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public double sum(Tensor a) {
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public double dot(Tensor a, Tensor b) {
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public void add_(Tensor a, Tensor b) {
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public void subtract_(Tensor a, Tensor b) {
        throw new UnsupportedOperationException("Not implemented yet");
    }

    public Tensor multiply(Tensor a, Tensor b) {
        throw new UnsupportedOperationException("Not implemented yet");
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

    public void fill_(Tensor a, float val) {
        throw new UnsupportedOperationException("Not implemented yet");
    }
}