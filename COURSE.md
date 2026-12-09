# CSC207 Relevant Info

## Team Information

### Team Members
- Kian Benner
- Aarav Kolhi
- Surya Sriram Kumaran
- David Canelea

## Project Description

**torontorch** is a minimal deep learning library for Java, built around a reverse-mode autograd engine.

### Domain: Development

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
| As a developer, I want a high-level and modular way to design neural networks, load training/testing data.
| As a developer, I want to visualize training data such as accuracy and loss in graphs, and track the hardware usage.



## Use Cases

| Use Cases # 1
| :---
| Save/load a developer designed module

Primary actor: Developer using our package

Preconditions: 
- The developer correctly implemented the forward and parameter methods of a module they designed
- Developer calls save or load on the module with a file path

Success outcome: The parameters of the module are saved to the file path specified and can be loaded when passed the same path.

Main success scenario: 
- The developer make a class extending module
- The developer implements the parameter method
- The developer calls Module.toFile
- The system traverses the module/tensor tree and writes each tensor to a file
- The developer calls Module.fromFile
- The system loads each tensor the Module depends on from the file

Extensions:
- The system detects tensor shape disagreements

| Use Cases # 2
| :---
| Chain Tensor Operations and Compute Gradients

Primary actor: Developer using our package

Preconditions:
- The developer has initialized the hardware configuration.
- The developer has created valid tensors with gradient tracking enabled.
- The tensors have compatible shapes and are on the same computational device.

Success outcome: The chained tensor operations produce the expected result, and gradients are automatically calculated and accumulated in the appropriate tensors.

Main success scenario:
1. The developer creates tensors with gradient tracking enabled.
2. The developer chains mathematical operations using TensorOps.
3. The system automatically constructs a computational graph and registers backward functions.
4. The developer calls backward() on the resulting tensor, supplying an initial gradient if required.
5. The system traverses the computational graph and calculates gradients.
6. The developer retrieves the accumulated gradients using getGrad().

Extensions:
- The system detects a missing initial gradient for a non-scalar tensor and throws an exception.

  
| Use Case # 3
| :---
| Perform Fast Tensor Math

Primary actor: Developer using our package.

Preconditions:
- The developer has initialized the hardware configuration.
- The selected computational device (CPU or CUDA) is available.
- The developer has created tensors with compatible dimensions.

Success outcome: Mathematical operations are successfully executed on the selected computational device using multithreaded CPU computation or GPU acceleration.

Main success scenario:
1. The developer selects a computational device.
2. The developer creates tensors on the selected device.
3. The system allocates the appropriate device-specific storage.
4. The developer requests a mathematical operation through TensorOps.
5. The system obtains the appropriate computational backend.
6. The backend executes the requested mathematical operation.
7. The resulting tensor is returned to the developer.

Extensions:


| Use case # 4
| :---
| Visualize Training Data and Hardware Metrics

Primary actor: Developer using our package.

Preconditions:
- The developer has instantiated the graphical windows.
- The developer has configured the graphs, lines or hardware metrics to be displayed.

Success outcome: Training data is visualized through graphs that update in real time, while hardware utilization metrics are displayed as the model trains.

Main success scenario:
1. The developer instantiates the graphical interface.
2. The developer creates and configures graph panels and hardware monitoring windows.
3. The developer begins training a neural network.
4. The developer supplies new training data to the graph panels.
5. The system updates the graphs as new data is received.
6. The hardware window displays computational resource utilization.
7. The developer monitors training progress and hardware performance.

Extensions:
- The developer can display multiple training metrics using different graphs or lines.
- If no new training data is supplied, no additional data points are plotted.

## Minimal Viable Product (MVP)
| Team Member | MVP Use Case |
|-------------|--------------|
| Aarav | Use Case #3 |
| Kian | Module implemented + Use case #1 |
| Surya | SinTraining Demo + Use Case #2|
| David | Use Case #4 |

## Entities
### Tensor
### Device
### Storage

---
## API Usage
**API Name:JCUDA**
**Documentation:** [Link](http://www.jcuda.org/jcuda/doc/index.html)
**How it is used in the program: Invoke custom kernels for operations with GPU tensors. It is also used to allocate and free storage on the GPU directly**
---
## Design Diagrams
![CA](./resources/images/CA.png)
### UML Class Diagram
![UML](./resources/images/UML.png)
### Sequence Diagrams
![SD](./resources/images/SD.png)
---

## How to Run
Refer to our [Quickstart](https://github.com/Finay/torontorch/wiki/Quickstart) and wiki to use our code. 
Demos that use our package:
- [MNIST CPU DEMO](https://github.com/Finay/torontorch-mnist-demo/tree/main)

---
## Notes
Published as a Github package!
