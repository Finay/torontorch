package nn;

import tensor.Tensor;
import tensor.TensorOps;
import tensor.Device;

import java.util.Arrays;

public class Functions {
    public static Tensor cross_entropy_loss(Tensor pred, Tensor target) {
        return TensorOps.multiply(TensorOps.dot(target, TensorOps.log(Functions.softmax(pred))), new Tensor(-1f));
    }

    public static Tensor mse_loss(Tensor pred, Tensor target) {
        Tensor d = TensorOps.subtract(target, pred);
        return TensorOps.mean(TensorOps.multiply(d, d));
    }

    public static Tensor softmax(Tensor input) {
        float[] z = input.getStorage().toHostArray();
        float max = z[0];
        for (float v : z) max = Math.max(max, v);

        Tensor shift = TensorOps.broadcast(input.getShape(), new Tensor(max));
        Tensor exp = TensorOps.exp(TensorOps.subtract(input, shift));
        Tensor sum = TensorOps.dot(exp, Tensor.ones(input.getShape(), input.getDevice(), false));
        return TensorOps.divide(exp, TensorOps.broadcast(input.getShape(), sum));
    }

    public static Tensor one_hot(int size, int[] indexes, Device device, Boolean requires_grad) {
        Tensor t = Tensor.zeroes(new int[]{size}, device, requires_grad);
        for (int idx : indexes) {
            t.set(new int[]{idx}, 1f);
        }
        return t;
    }

    public static Tensor relu(Tensor input) {
        return TensorOps.relu(input);
    }
}
