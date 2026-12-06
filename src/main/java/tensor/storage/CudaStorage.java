package tensor.storage;

import jcuda.Pointer;
import jcuda.Sizeof;
import jcuda.driver.CUdeviceptr;
import jcuda.driver.JCudaDriver;
import tensor.Device;
import java.lang.ref.Cleaner;
import java.util.concurrent.atomic.AtomicLong;

public class CudaStorage implements Storage {

    private static final Cleaner CLEANER = Cleaner.create();
    private static final AtomicLong LIVE_BYTES = new AtomicLong();
    private static final long GC_THRESHOLD = 1L << 30;
    private final Cleaner.Cleanable cleanable;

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

        if (LIVE_BYTES.addAndGet(memorySize) > GC_THRESHOLD) {
            System.gc();
        }

        this.cleanable = CLEANER.register(this, new Free(deviceptr, memorySize));
    }

    private static final class Free implements Runnable {
        private final CUdeviceptr ptr;
        private final long bytes;

        Free(CUdeviceptr ptr, long bytes) {
            this.ptr = ptr;
            this.bytes = bytes;
        }

        @Override 
        public void run() {
            JCudaDriver.cuCtxSetCurrent(CudaContext.context());
            JCudaDriver.cuMemFree(ptr);
            LIVE_BYTES.addAndGet(-bytes);
        }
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


    @Override
    public void close() {
        cleanable.clean();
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
