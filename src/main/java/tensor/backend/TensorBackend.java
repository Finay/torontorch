package tensor.backend;

import tensor.Tensor;

/**
 * An interface defining the operations a backend should support
 * TensorBackend
 */
public interface TensorBackend {
    /**
     * Matrix multiply two tensors
     * @param a first tensor
     * @param b second tensor
     * @return the product
     */
    Tensor matmul(Tensor a, Tensor b);

    /**
     * Add two tensors
     * @param a first tensor
     * @param b second tensor
     * @return the sum
     */
    Tensor add(Tensor a, Tensor b);

    /**
     * Subtract two tensors
     * @param a first tensor
     * @param b second tensor
     * @return the difference
     */
    Tensor subtract(Tensor a, Tensor b);

    /**
     * Divide two tensors
     * @param a first tensor
     * @param b second tensor
     * @return the quotient
     */
    Tensor divide(Tensor a, Tensor b);

    /**
     * Multiply two tensors (pointwise)
     * @param a first tensor
     * @param b second tensor
     * @return the product
     */
    Tensor multiply(Tensor a, Tensor b);

    /**
     * Negate a tensor
     * @param a tensor
     * @return the negated tensor
     */
    Tensor negate(Tensor a);

    /**
     * Use the exp function on a tensor
     * @param a tensor
     * @return the result
     */
    Tensor exp(Tensor a);

    /**
     * Use the log function on a tensor
     * @param a tensor
     * @return the result
     */
    Tensor log(Tensor a);

    /**
     * Use ReLU on a tensor
     * @param a tensor
     * @return the result
     */
    Tensor relu(Tensor a);

    /**
     * Compute the backward of a relu
     * @param a the tensor
     * @param gradOut the gradient
     * @return the gradient with respect to a
     */
    Tensor reluBackward(Tensor a, Tensor gradOut);

    /**
     * Get the mean of a tensor
     * @param a tensor
     * @return the mean as a one element tensor
     */
    Tensor mean(Tensor a);

    /**
     * Compute the backward of a mean
     * @param a the tensor
     * @param gradOut the gradient
     * @return the gradient with respect to a
     */
    Tensor meanBackward(Tensor a, Tensor gradOut);

    /**
     * Get the dot product of two tensors
     * @param a first tensor
     * @param b second tensor
     * @return the dot product as a one element tensor
     */
    Tensor dot(Tensor a, Tensor b);

    /**
     * Broadcast a scalar tensor to a shape
     * @param shape the target shape
     * @param a the scalar tensor
     * @return the broadcasted tensor
     */
    Tensor broadcast(int[] shape, Tensor a);

    /**
     * Sum a tensor
     * @param a tensor
     * @return the sum
     */
    double sum(Tensor a);

    /**
     * Fill a tensor with a value in place
     * @param a tensor
     * @param val the value
     */
    void fill_(Tensor a, float val);

    /**
     * Add two tensors in place
     * @param a first tensor
     * @param b second tensor
     */
    void add_(Tensor a, Tensor b);

    /**
     * Subtract two tensors in place
     * @param a first tensor
     * @param b second tensor
     */
    void subtract_(Tensor a, Tensor b);
}
