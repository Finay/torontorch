package tensor.storage;

import tensor.Device;

/**
 * The Implementation of the Storage interface for CPU
 * CpuStorage
 */
public final class CpuStorage implements Storage {

    private final float[] data;

    /**
     * Allocate a CPU Storage object
     * @param size the size of the data
     */
    public CpuStorage(int size) {
        this.data = new float[size];
    }

    /**    
     * Get the amount of data stored in the object
     * @see tensor.storage.Storage#size()
     * @return the amount of data
     */
    public int size() {
        return data.length;
    }

    /**
     * Get the device
     * @see tensor.storage.Storage#device()
     * @return Device.CPU
     */
    public Device device() {
        return Device.CPU;
    }

    /**
     * Clone the array on the host
     * @return an array that is the clone
     * @see tensor.storage.Storage#toHostArray()
     */
    public float[] toHostArray() {
        return data.clone();
    }

    /**
     * Close the storage object (Not implemented - auto closes)
     * @see tensor.storage.Storage#close()
     */
    public void close() {
    }

    /**
     * Get the data at an index
     * @param i the index
     * @return the data
     * @see tensor.storage.Storage#get(int)
     */
    public float get(int i) {
        return data[i];
    }


    /**
     * Set the data at an index to be val
     * @param i the index
     * @param val the value
     * @see tensor.storage.Storage#set(int, float)
     */
    public void set(int i, float val) {
        data[i] = val;
    }


    /**
     * Get the floats contained in the storage object
     * @return the floats
     */
    public float[] floats() {
        return data;
    }


    /**
     * Copy the data from the host
     * @param src the float source
     * @see tensor.storage.Storage#copyFromHost(float[])
     */
    public void copyFromHost(float[] src) {
        if (src.length != data.length) {
            throw new IllegalArgumentException("Length Mistmatch");
        }
        System.arraycopy(src, 0, data, 0, src.length);
    }
}
