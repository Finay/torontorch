package nn;

import tensor.Tensor;
import tensor.Device;
import tensor.TensorOps;

import java.util.List;

public class Embedding extends Module {
    Tensor embeds;

    public Embedding(int num_embeddings, int embedding_dim, Device device) {
        this.embeds = Tensor.random(new int[]{embedding_dim, num_embeddings}, device, true);
    }

    @Override
    public Tensor forward(Tensor input) {
        return TensorOps.matmul(embeds, input);
    }

    @Override
    public List<Tensor> parameters() {
        return List.of(embeds);
    }
}
