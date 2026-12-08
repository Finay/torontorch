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

| Use Cases
| :---
| Use Case # 1: Save/load a developer designed module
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
| Use Case # 2 
| Use Case # 3
| Use case # 4

## Minimal Viable Product (MVP)
| Team Member | MVP Use Case |
|-------------|--------------|
| Aarav | Use Case |
| Kian | Module implemented + Use case #1 |
| Surya | Use Case |
| David | Use Case |

## Entities
### Tensor
### TensorOp

---
## API Usage
**API Name:JCUDA**
**Documentation:** [Link](http://www.jcuda.org/jcuda/doc/index.html)
**How it is used in the program:** Invoke custom kernels for operations with GPU tensors.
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