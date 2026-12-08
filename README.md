# torontorch

![Java](https://img.shields.io/badge/Java-11+-orange?logo=openjdk)
![CUDA](https://img.shields.io/badge/CUDA-Ampere+-76B900?logo=nvidia)
![Maven](https://img.shields.io/badge/build-Maven-C71A36?logo=apachemaven)
![JCuda](https://img.shields.io/badge/JCuda-12.6-blue)

## Team Information

### Team Members
- Kian Benner
- Aarav Kolhi
- Surya Sriram Kumaran
- David Canelea

## Project Description

**torontorch** is a minimal deep learning library for Java, built around a reverse-mode autograd engine.

### Domain

The library features the following built in components:
- *Tensors* with automatic differentiation, and arbitrary dimension support
- *CPU and CUDA backends* that allow you to manipulate Tensors on either a CPU, or an NVIDIA GPU (Ampere or newer)
- *Neural network building blocks* that allow you to easily define neural networks without worrying about the mathematics behind them. Saving utilities are also included.
- *Data loaders* for CSVs and MNIST, supporting batched delivery
- *GUI tools* to visualize system telemetry and loss curves

## User Stories

| User Story
| :---
| As a developer, I want to create a Tensor that stores its data on a CPU or GPU and runs fast operations on the device the data is stored on.
| As a developer, I want Tensors to apply and track operations, and compute gradients automatically, so I can train models without writing back propagation by hand.

| As a developer, I want a high-level and modular way to design neural networks, load training/testing data

| As a developer, I want to visualize training data such as accuracy and loss in graphs, and track the hardware usage



## Use Cases

| Use Cases
| :---
| Use Case # 1 
| Use Case # 2 
| Use Case # 3
| Use case # 4

## Minimal Viable Product (MVP)
| Team Member | MVP Use Case |
|-------------|--------------|
| Aarav | Use Case |
| Kian | Use Case |
| Surya | Use Case |
| David | Use Case |

## Entities
### Entity 1
### Entity 2
### Entity 3

---
## API Usage
**API Name:**
**Documentation:** [Link]
**How it is used in the program:**
---
## Design Diagrams
### UML Class Diagram
### Sequence Diagrams
---

## How to Run



---
## Notes
[Any additional project information.]


# External API Information

## JCUDA

## TODO: ADD YOURS

# Demos

# Legacy - Infodump

Our tensor is a multidimensional matrix of floats supporting a variety of mathematical operations with corresponding
gradient
propagation methods.

To support operations being performed on a variety of devices, a tensor object stores its data and calls operations
through Storage and Backend interfaces.

Let's say we want to matrix multiply a nxm matrix by a mxl matrix.

1. We initialize the first tensor by passing an array of floats of length n*m, the desired shape of the matrix, and the
   device operations will be performed on to the tensor constructor.
    1. `StorageFactory` will create storage on the specified device to store the input floats.
2. The second tensor is created in the same way.
3. Use the `TensorOps.matmul` static method on the two matrices.
    1. A Backend for the input tensor's device is created by the `BackendFactory`.
    2. The Backend performs the calculations for matmul and produces a result tensor.
    3. The backwards propagation method of the result tensor is set to propagate its gradients to the input tensors.
    4. Result tensor is returned.
 
