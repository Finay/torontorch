package tensor.storage;

import jcuda.driver.CUcontext;
import jcuda.driver.CUdevice;
import jcuda.driver.JCudaDriver;

public final class CudaContext {
    private static CUcontext context;

    public static synchronized void init() {
        if (context != null) {
            return;
        }
        JCudaDriver.setExceptionsEnabled(true);
        JCudaDriver.cuInit(0);
        CUdevice device = new CUdevice();
        JCudaDriver.cuDeviceGet(device, 0);
        context = new CUcontext();
        JCudaDriver.cuCtxCreate(context, 0, device);
    }

    static CUcontext context() {
        return context;
    }
}
