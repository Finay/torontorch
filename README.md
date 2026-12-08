# torontorch

![Java](https://img.shields.io/badge/Java-11+-orange?logo=openjdk)
![CUDA](https://img.shields.io/badge/CUDA-Ampere+-76B900?logo=nvidia)
![Maven](https://img.shields.io/badge/build-Maven-C71A36?logo=apachemaven)
![JCuda](https://img.shields.io/badge/JCuda-12.6-blue)

**torontorch** is a minimal, PyTorch-inspired deep learning library for Java. It gives you tensors with automatic
differentiation, a small set of neural-network layers and losses, dataset loaders, and optional CUDA acceleration.

Full documentation is on the **[wiki](https://github.com/Finay/torontorch/wiki)**.

## Features

- **Tensors** of `float` with any number of dimensions and reverse-mode automatic differentiation: mark a tensor
  with `requiresGrad`, call `backward()`, read `getGrad()`.
- **CPU and CUDA backends.** Create a tensor on `Device.CPU` or on an NVIDIA GPU with `Device.CUDA`; operations run on
  the device that holds the data.
- **Neural-network building blocks** in `nn`: `Module`, `Linear`, `Embedding`, `Sequential`, `ReLU`, `Softmax`,
  `LogSoftmax`, and functions such as `cross_entropy_loss`, `mse_loss` and `one_hot`. Models can be saved to a file
  and loaded back.
- **Data loaders** in `data` for MNIST (downloaded on first use) and for CSV files, serving random batches. Extend
  `Dataloader` to add your own.
- **GUI tools** in `gui` to plot loss curves and watch CPU, memory and GPU usage while a model trains.

## Installation

torontorch is published to **GitHub Packages**. Pick a version from the
[releases page](https://github.com/Finay/torontorch/releases); the release tag is the version number.

Add the repository and the dependency to your `pom.xml`:

```xml
<repositories>
    <repository>
        <id>github</id>
        <url>https://maven.pkg.github.com/Finay/torontorch</url>
    </repository>
</repositories>

<dependencies>
    <dependency>
        <groupId>io.github.finay</groupId>
        <artifactId>torontorch</artifactId>
        <version>0.2.1</version>
    </dependency>
</dependencies>
```

GitHub Packages needs a token even for public packages. Create a personal access token with the `read:packages`
scope (or run `gh auth refresh -h github.com -s read:packages` with the GitHub CLI), and add it to
`~/.m2/settings.xml` under the same `github` id:

```xml
<settings>
    <servers>
        <server>
            <id>github</id>
            <username>YOUR_GITHUB_USERNAME</username>
            <password>YOUR_TOKEN</password>
        </server>
    </servers>
</settings>
```

Never commit a token. To keep it out of files, use `${env.GITHUB_ACTOR}` and `${env.GITHUB_TOKEN}` in `settings.xml`
and set those environment variables. See the [Installation](https://github.com/Finay/torontorch/wiki/Installation)
page for details and troubleshooting.

Requires JDK 11 or newer.

## Quick start

### Tensors and gradients

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor x = new Tensor(new int[]{3}, new float[]{1f, 2f, 3f}, true);   // requiresGrad = true
Tensor w = new Tensor(new int[]{3}, new float[]{4f, 5f, 6f}, true);

Tensor y = TensorOps.dot(x, w);    // shape [1], value 32
y.backward();

x.getGrad();    // [4, 5, 6]
w.getGrad();    // [1, 2, 3]
```

Operations are static methods on `TensorOps` (`add`, `subtract`, `multiply`, `divide`, `matmul`, `dot`, `exp`, `log`,
`relu`, `mean`, `broadcast`). Gradients accumulate on tensors you create, so call `zeroGrad()` between training steps.

### Building and training a model

A `Linear` layer treats the **columns** of its input as examples, so a `[features, n]` matrix holds `n` examples.
This trains a small network on XOR:

```java
import nn.Functions;
import nn.Linear;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import tensor.Device;
import tensor.Tensor;
import tensor.TensorOps;

import java.util.List;
import java.util.Random;

public class Xor {
    // torontorch has no optimizer yet: w = w - lr * grad, written into the parameter's storage
    static void sgdStep(List<Tensor> params, float lr) {
        for (Tensor p : params) {
            Tensor scaled = TensorOps.multiply(p.getGrad(), TensorOps.broadcast(p.getShape(), new Tensor(lr)));
            Tensor updated = TensorOps.subtract(p, scaled);
            p.getStorage().copyFromHost(updated.getStorage().toHostArray());
            p.zeroGrad();
        }
    }

    public static void main(String[] args) {
        Random random = new Random(1);
        Module model = new Sequential(new Module[]{
                new Linear(2, 8, Device.CPU, random),
                new ReLU(),
                new Linear(8, 1, Device.CPU, random)
        });

        // four examples, one per column
        Tensor inputs = new Tensor(new int[]{2, 4}, new float[]{0, 0, 1, 1,
                                                                 0, 1, 0, 1});
        Tensor targets = new Tensor(new int[]{1, 4}, new float[]{0, 1, 1, 0});

        for (int step = 0; step < 2000; step++) {
            Tensor loss = Functions.mse_loss(model.forward(inputs), targets);
            loss.backward();
            sgdStep(model.parameters(), 0.05f);
        }

        float[] predictions = model.forward(inputs).getStorage().toHostArray();   // close to [0, 1, 1, 0]
    }
}
```

For classification, `Functions.cross_entropy_loss(scores, target)` takes the raw scores of **one** example and a
one-hot target of the same shape. See the [MNIST demo](https://github.com/Finay/torontorch-mnist-demo) for a complete
batched training loop.

### Loading data

```java
import data.Dataloader;
import data.MNISTLoader;
import tensor.Device;

import java.nio.file.Paths;
import java.util.Random;

MNISTLoader train = new MNISTLoader(Paths.get("data", "mnist"),
        "https://ossci-datasets.s3.amazonaws.com/mnist/", true, Device.CPU, new Random(42));

Dataloader.Batch batch = train.getBatch(32);
batch.getImages();    // shape [784, 32]: each column is one flattened image, pixels in [0, 1]
batch.getLabels();    // shape [32]: the digit of each image
```

`CSVLoader` reads inputs and targets from two CSV files in the same way.

### Saving and loading a model

```java
import nn.Linear;
import tensor.Device;

Linear model = new Linear(2, 1, Device.CPU);
model.toFile("model.bin");

// later: build the same architecture, then load the values into it
Linear restored = new Linear(2, 1, Device.CPU);
restored.fromFile("model.bin");
```

The file holds the parameter values only, not the architecture. Load into a model built with the same layers and sizes.

### Plotting while you train

```java
import gui.DisplayWindow;
import gui.GUI;
import gui.GraphPanel;

GraphPanel graph = new GraphPanel("Loss", "step", "loss");
GraphPanel.Line line = graph.addLine("train", new double[]{1}, new double[]{2.3});

DisplayWindow window = GUI.createWindow("Training");
window.addComponent(graph);
window.show();

line.update(new double[]{1, 2, 3}, new double[]{2.3, 1.1, 0.7});   // redraw with new data

GUI.createHardwareWindow().show();    // live CPU, memory and GPU usage
```

## Things to know

- **Examples are columns.** `Linear` maps `[in, n]` to `[out, n]`. This differs from PyTorch, where examples are rows.
- **No broadcasting.** Element-wise operations need tensors of the same shape. Use `TensorOps.broadcast` to expand a
  single value.
- **`softmax`, `log_softmax` and `cross_entropy_loss` work over the whole tensor,** not along an axis. Pass one
  example (one column) at a time.
- **No optimizer, no `no_grad`, no reshape or slicing yet.** The Quick start shows the short helper you need for
  gradient descent.
- **Import `nn.Module` explicitly.** `import nn.*;` is ambiguous because `java.lang.Module` is always in scope.
- All data is 32-bit `float`, including class labels.

## CUDA

Pass `Device.CUDA` when creating tensors, layers and loaders to run on an NVIDIA GPU.

- Needs an NVIDIA GPU with a recent driver. The bundled kernels target Ampere (compute capability 8.6) and newer.
- Uses [JCuda](http://www.jcuda.org/) 12.6 and always selects GPU 0. Native libraries come with the dependency for
  Linux and Windows (x86-64). macOS has no CUDA support, so use `Device.CPU` there.
- All tensors in one operation must be on the same device. Create tensors on the device you want; there is no `to()`.

## Examples

- [torontorch-mnist-demo](https://github.com/Finay/torontorch-mnist-demo): trains an MNIST digit classifier, with
  optional live graphs.
- `demos.SinTrainingDemo`: fits `sin(x)` with a tiny network, using only tensor operations.

## Documentation and help

- **[Wiki](https://github.com/Finay/torontorch/wiki)**: tutorials and a reference for every class, including
  differences from PyTorch and troubleshooting.
- Public classes and methods are documented with Javadoc.
- Found a bug or have a question? Open an [issue](https://github.com/Finay/torontorch/issues).
