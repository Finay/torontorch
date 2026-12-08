package tensor.backend;

/**
 * Get the path to the kernels
 * KernelModule
 */
public enum KernelModule {
    ELEMENTWISE("/ptx/elementwise.ptx"),
    MATMUL("/ptx/matmul.ptx");

    private final String path;

    /**
     * Build the path
     * @param path
     */
    KernelModule(String path) {
        this.path = path;
    }

    /**
     * Get the path
     * @return the path
     */
    public String path() {
        return path;
    }
}
