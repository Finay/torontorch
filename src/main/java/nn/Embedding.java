package nn;

import tensor.Tensor;
import tensor.Device;
import tensor.TensorOps;

import java.util.List;

/**
 * A lookup table of learnable vectors.
 *
 * <p>The table holds {@code num_embeddings} vectors of length {@code embedding_dim}, stored as the columns of a
 * matrix of shape {@code [embedding_dim, num_embeddings]}. {@link #forward(Tensor)} multiplies the table by its
 * input, so an input column with a single {@code 1} (a one-hot column) selects the matching column of the table,
 * and a column with several non-zero entries returns their weighted sum. Unlike PyTorch's {@code nn.Embedding},
 * the input is therefore a matrix of one-hot columns, not a list of integer indices.
 *
 * <p>The table is initialized from a standard normal distribution (mean 0, standard deviation 1) and requires
 * gradients. Only the columns that were selected receive a gradient.
 *
 * <p>Example:
 * <pre>{@code
 * Embedding emb = new Embedding(5, 3, Device.CPU);   // 5 items, 3-dimensional vectors
 * float[] item = new float[5];
 * item[3] = 1f;                                      // look up item 3
 * Tensor vector = emb.forward(new Tensor(new int[]{5, 1}, item));   // shape [3, 1]
 * }</pre>
 *
 * @see Linear
 */
public class Embedding extends Module {
    /** The table of vectors, of shape {@code [embedding_dim, num_embeddings]}. */
    Tensor embeds;

    /**
     * Creates a table of randomly initialized vectors.
     *
     * @param num_embeddings the number of items in the table (the vocabulary size)
     * @param embedding_dim  the length of each item's vector
     * @param device         the device on which the table is created
     */
    public Embedding(int num_embeddings, int embedding_dim, Device device) {
        this.embeds = Tensor.random(new int[]{embedding_dim, num_embeddings}, device, true);
    }

    /**
     * Looks up the vectors selected by the columns of the input.
     *
     * @param input a 2-D tensor of shape {@code [num_embeddings, k]} with one one-hot column per lookup
     * @return a new tensor of shape {@code [embedding_dim, k]} whose columns are the selected vectors
     * @throws IllegalArgumentException if {@code input} is not a 2-D tensor with {@code num_embeddings} rows
     */
    @Override
    public Tensor forward(Tensor input) {
        return TensorOps.matmul(embeds, input);
    }

    /**
     * Returns the embedding table.
     *
     * @return a list holding the single tensor of shape {@code [embedding_dim, num_embeddings]}
     */
    @Override
    public List<Tensor> parameters() {
        return List.of(embeds);
    }
}
