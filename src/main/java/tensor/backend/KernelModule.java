package tensor.backend;

public enum KernelModule {
    ELEMENTWISE("src/main/resources/ptx/elementwise.ptx"),
    MATMUL("src/main/resources/ptx/matmul.ptx");

    private final String path;

    KernelModule(String path) {
        this.path = path;
    }

    public String path() {
        return path;
    }
}
