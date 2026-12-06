package nn;

import tensor.Tensor;
import tensor.TensorOps;
import tensor.Device;

import java.util.List;
import java.util.Random;

public class Linear extends Module {
    Tensor weights;
    Tensor bias;

    public Linear(int in_features, int out_features, Device device) {
        this(in_features, out_features, device, new Random());
    }

    public Linear(int in_features, int out_features, Device device, Random random) {
        double std = Math.sqrt(2.0 / in_features);
        float[] w = new float[out_features * in_features];
        for (int i = 0; i < w.length; i++) {
            w[i] = (float) (random.nextGaussian() * std);
        }
        weights = new Tensor(new int[]{out_features, in_features}, w, device, true);
        bias = Tensor.zeroes(new int[]{out_features, 1}, device, true);
    }

    @Override
    public Tensor forward(Tensor input) {
        int batch = input.getShape()[1];
        Tensor ones = Tensor.ones(new int[]{1, batch}, input.getDevice(), false);
        return TensorOps.add(TensorOps.matmul(weights, input), TensorOps.matmul(bias, ones));
    }

    @Override
    public List<Tensor> parameters() {
        return List.of(weights, bias);
    }
}
