package tensor.storage;

import jcuda.driver.CUcontext;
import jcuda.driver.CUdevice;
import jcuda.driver.JCudaDriver;

/**
 * CudaContext for the JCUDA Library
 * CudaContext
 */
public final class CudaContext {
    private static CUcontext context;

    /**
     * Initialize the Context
     */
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
