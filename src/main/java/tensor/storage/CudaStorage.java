package tensor.storage;

import jcuda.Pointer;
import jcuda.Sizeof;
import jcuda.driver.CUdeviceptr;
import jcuda.driver.JCudaDriver;
import tensor.Device;
import java.lang.ref.Cleaner;
import java.util.concurrent.atomic.AtomicLong;


/**
 * an implementation of the Storage interface for CUDA
 * CudaStorage
 */
public class CudaStorage implements Storage {

    private static final Cleaner CLEANER = Cleaner.create();
    private static final AtomicLong LIVE_BYTES = new AtomicLong();
    private static final long GC_THRESHOLD = 1L << 30;
    private final Cleaner.Cleanable cleanable;

    private final CUdeviceptr deviceptr;
    private final int size;
    private final long memorySize;


    /**
     * Initialize the storage object
     * @param size
     */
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


    /**
     * A static class that allows memory to be garbage collected and freed
     * Free
     */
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


    /**
     * Get the size of the storage
     * @see tensor.storage.Storage#size()
     * @return the size
     */
    public int size() {
        return this.size;
    }


    /**
     * Get the storage Device
     * @see tensor.storage.Storage#device()
     * @return the device (Device.CUDA)
     */
    public Device device() {
        return Device.CUDA;
    }


    /**
     * Get the data from the storage object
     * @see tensor.storage.Storage#toHostArray()
     * @return a float ontaining the data
     */
    public float[] toHostArray() {
        float[] out = new float[this.size];
        JCudaDriver.cuMemcpyDtoH(Pointer.to(out), this.deviceptr, this.memorySize);
        return out;
    }


    @Override
    /**
     * Close the storage object
     * @see tensor.storage.Storage#close()
     */
    public void close() {
        cleanable.clean();
    }


    /**
     * Get the data at an index
     * @see tensor.storage.Storage#get(int)
     * @return a float containing the data
     */
    public float get(int i) {
        float[] out = new float[1];
        JCudaDriver.cuMemcpyDtoH(Pointer.to(out),
                this.deviceptr.withByteOffset((long) i * Sizeof.FLOAT), Sizeof.FLOAT);
        return out[0];
    }


    /**
     * Set the data at a specific index to be val
     * @param i the index
     * @param val the value
     * @see tensor.storage.Storage#set(int, float)
     */
    public void set(int i, float val) {
        JCudaDriver.cuMemcpyHtoD(
                this.deviceptr.withByteOffset((long) i * Sizeof.FLOAT),
                Pointer.to(new float[]{val}), Sizeof.FLOAT);
    }

    /**
     * Get the device pointer
     * @return the device pointer
     */
    public CUdeviceptr pointer() {
        return this.deviceptr;
    }

    /**
     * Copy data to the GPU
     * @param src the source data
     * @see tensor.storage.Storage#copyFromHost(float[])
     */
    public void copyFromHost(float[] src) {
        if (src.length != this.size) {
            throw new IllegalArgumentException(
                    "Length Mistmatch");
        }

        JCudaDriver.cuMemcpyHtoD(this.deviceptr, Pointer.to(src), this.memorySize);
    }

}
