package tensor.storage;

import jcuda.Pointer;
import jcuda.Sizeof;
import jcuda.driver.CUdeviceptr;
import jcuda.driver.JCudaDriver;
import tensor.Device;

public class CudaStorage implements Storage {

    private final CUdeviceptr deviceptr;
    private final int size;
    private final long memorySize;

    public CudaStorage(int size) {
        CudaContext.init();
        this.size = size;
        this.memorySize = (long) size * Sizeof.FLOAT;
        this.deviceptr = new CUdeviceptr();
        JCudaDriver.cuMemAlloc(this.deviceptr, this.memorySize);
        JCudaDriver.cuMemsetD32(deviceptr, 0, size);
    }

    public int size() {
        return this.size;
    }

    public Device device() {
        return Device.CUDA;
    }

    public float[] toHostArray() {
        float[] out = new float[this.size];
        JCudaDriver.cuMemcpyDtoH(Pointer.to(out), this.deviceptr, this.memorySize);
        return out;
    }

    public void close() {
        JCudaDriver.cuMemFree(this.deviceptr);
    }

    public float get(int i) {
        float[] out = new float[1];
        JCudaDriver.cuMemcpyDtoH(Pointer.to(out), 
            this.deviceptr.withByteOffset((long) i * Sizeof.FLOAT), Sizeof.FLOAT);
        return out[0];
    }

    public void set(int i, float val) {
        JCudaDriver.cuMemcpyHtoD(
            this.deviceptr.withByteOffset((long) i * Sizeof.FLOAT),
            Pointer.to(new float[]{val}), Sizeof.FLOAT);
    }

    public CUdeviceptr pointer() {
        return this.deviceptr;
    }

    public void copyFromHost(float[] src) {
        if (src.length != this.size) {
            throw new IllegalArgumentException(
                "Length Mistmatch");
        }

        JCudaDriver.cuMemcpyHtoD(this.deviceptr, Pointer.to(src), this.memorySize);
    }

}
