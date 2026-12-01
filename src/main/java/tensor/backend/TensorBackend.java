package tensor.backend;

import tensor.Tensor;

public interface TensorBackend {
    Tensor matmul(Tensor a, Tensor b);

    Tensor add(Tensor a, Tensor b);

    Tensor subtract(Tensor a, Tensor b);

    Tensor divide(Tensor a, Tensor b);

    Tensor multiply(Tensor a, Tensor b);

    Tensor negate(Tensor a);

    Tensor exp(Tensor a);

    Tensor log(Tensor a);

    Tensor relu(Tensor a);

    Tensor reluBackward(Tensor a, Tensor gradOut);

    Tensor mean(Tensor a);

    Tensor meanBackward(Tensor a, Tensor gradOut);

    Tensor dot(Tensor a, Tensor b);

    Tensor broadcast(int[] shape, Tensor a);

    double sum(Tensor a);

    void fill_(Tensor a, float val);

    void add_(Tensor a, Tensor b);

    void subtract_(Tensor a, Tensor b);
}