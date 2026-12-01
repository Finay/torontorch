package nn;

import tensor.Tensor;
import tensor.TensorOps;
import tensor.Device;

import java.util.ArrayList;
import java.util.List;

public class Linear extends Module {
    Tensor weights;
    Tensor bias;

    public Linear(int in_features, int out_features, Device device) {
        weights = Tensor.random(new int[]{out_features, in_features}, device, true);
        bias = Tensor.zeroes(new int[]{out_features}, device, true);
    }

    @Override
    public Tensor forward(Tensor input) {
        return TensorOps.add(TensorOps.matmul(weights, input), bias);
    }

    @Override
    public List<Tensor> parameters() {
        ArrayList<Tensor> params = new ArrayList<>();
        params.add(weights);
        params.add(bias);
        return params;
    }
}
