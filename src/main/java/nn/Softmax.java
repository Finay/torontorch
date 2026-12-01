package nn;

import tensor.Tensor;
import nn.Functions;

import java.util.List;

public class Softmax extends Module{
    @Override
    public Tensor forward(Tensor input) {
        return Functions.softmax(input);
    }

    @Override
    public List<Tensor> parameters() {
        return List.of();
    }
}
