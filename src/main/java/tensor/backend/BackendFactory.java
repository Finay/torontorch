package tensor.backend;

import tensor.Device;

/**
 * Provides the backend for a given device
 * BackendFactory
 */
public class BackendFactory {

    private static final TensorBackend CUDA_BACKEND = new CudaBackend();
    private static final TensorBackend CPU_BACKEND = new CpuBackend();


    /**
     * Get the backend for a device
     * @param device the target device
     * @return the backend
     */
    public static TensorBackend backendFor(Device device) {
        switch (device) {
            case CPU:
                return CPU_BACKEND;
            case CUDA:
                return CUDA_BACKEND;
            default:
                throw new IllegalArgumentException("Invalid Device");
        }
    }
}
