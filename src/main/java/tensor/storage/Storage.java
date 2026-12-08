package tensor.storage;

import tensor.Device;

/**
 * An interface that defines a way of storing a collection of numbers
 * Storage
 */
public interface Storage extends AutoCloseable {
    int size();

    Device device();

    void copyFromHost(float[] src);

    float[] toHostArray();

    float get(int i);

    void set(int i, float val);

    @Override
    void close();
}
