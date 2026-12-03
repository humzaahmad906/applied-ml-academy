# Homework: Module 14, PyTorch Essentials

One block per lesson. Read the lesson first, then do the task.

## 01. Tensors

Lesson: [01-tensors.md](01-tensors.md)

Create a tensor `x = torch.arange(24, dtype=torch.float32)`. Reshape it into a `(2, 3, 4)` tensor. Then:

1. Print its shape and total number of elements.
2. Compute the mean over the last dimension (hint: `x.mean(dim=-1)`) and print the resulting shape.
3. Reshape it back to a 2D tensor with 6 rows using `-1` for the columns.
4. Multiply it by a broadcasted row vector of length equal to your column count and confirm the shape is unchanged.

## 01b. Broadcasting and Shape Debugging

Lesson: [01b-broadcasting-and-shapes.md](01b-broadcasting-and-shapes.md)

Start with `x = torch.randn(8, 3, 32, 32)` — a batch of 8 RGB 32x32 images.

1. Print its `.shape` and `.ndim`. Name each axis out loud.
2. Flatten each image into a vector using `reshape` so the result is `(8, 3072)`. Confirm `3 * 32 * 32 == 3072`.
3. Add a bias vector `b = torch.randn(3072)` to it via broadcasting and confirm the shape is unchanged. What shape does `b` need to be for this to work — and what happens if you use `b = torch.randn(8)` instead? (Read the error.)
4. Permute the original `x` to channels-last `(8, 32, 32, 3)` with `permute`, then try to `view` it as `(8, 3072)`. Observe the contiguity error, then fix it two ways.
5. Multiply the flattened `(8, 3072)` batch by a weight matrix `W = torch.randn(3072, 10)` using `@` and confirm you get `(8, 10)` class scores.

## 02. Autograd

Lesson: [02-autograd.md](02-autograd.md)

Fit a line by hand. Create `w = torch.tensor(0.0, requires_grad=True)` and `b = torch.tensor(0.0, requires_grad=True)`. Given inputs `x = torch.tensor([1., 2., 3., 4.])` and targets `y = torch.tensor([3., 5., 7., 9.])` (which follow `y = 2x + 1`):

1. In a loop, compute `pred = w * x + b` and `loss = ((pred - y) ** 2).mean()`.
2. Call `loss.backward()`, then update `w` and `b` with gradient descent inside `torch.no_grad()`.
3. Zero both gradients each iteration.
4. After enough steps, print `w` and `b` and confirm they approach 2 and 1.

## 03. nn.Module and Layers

Lesson: [03-nn-module-and-layers.md](03-nn-module-and-layers.md)

Build a small classifier for 28×28 grayscale images flattened to 784 features, with 10 output classes:

1. Subclass `nn.Module` with two `nn.Linear` layers (784 → 128, then 128 → 10) and a `nn.ReLU` between them.
2. Create a fake batch `x = torch.randn(16, 784)` and run it through the model.
3. Confirm the output shape is `(16, 10)`.
4. Print the total number of parameters, then rewrite the same model using `nn.Sequential` and confirm the parameter count matches.

## 04. Datasets and DataLoaders

Lesson: [04-datasets-and-dataloaders.md](04-datasets-and-dataloaders.md)

Build a classification pipeline from scratch:

1. Create `x = torch.randn(500, 8)` and integer labels `y = torch.randint(0, 4, (500,))`.
2. Wrap them in a `TensorDataset` and split into 80% train / 20% validation with `random_split`.
3. Make a training `DataLoader` with `batch_size=32, shuffle=True` and a validation loader with `shuffle=False`.
4. Iterate one epoch over the training loader, printing each batch's feature and label shapes, and confirm the total number of examples seen equals your training split size.

## 04b. Real Datasets, Schedulers, and Safe Loading

Lesson: [04b-real-datasets-and-schedulers.md](04b-real-datasets-and-schedulers.md)

Build a real end-to-end setup:

1. Load MNIST with a `Compose` of `ToTensor` and `Normalize((0.1307,), (0.3081,))`, and wrap it in a `DataLoader` with `batch_size=64, shuffle=True`. Print the shape of one batch and confirm it is `(64, 1, 28, 28)`.
2. Create an `SGD` optimizer at `lr=0.1` and a `CosineAnnealingLR` with `T_max=10`. Loop for 10 epochs calling only `scheduler.step()` each epoch, and print `scheduler.get_last_lr()[0]` — watch it curve down toward zero.
3. Save a model's `state_dict` twice: once with `torch.save` and once with `safetensors.torch.save_file`. Load each back (`weights_only=True` for the torch file) and confirm the reloaded weights match the originals.

## 05. The Training Loop

Lesson: [05-training-loop.md](05-training-loop.md)

Train a classifier end to end:

1. Generate `x = torch.randn(800, 4)` and labels `y = (x.sum(dim=1) > 0).long()` (a binary task).
2. Build a `TensorDataset` and `DataLoader`, and a 3-layer MLP ending in 2 output units.
3. Use `nn.CrossEntropyLoss` and `optim.Adam`, and train for 20 epochs, printing the loss each epoch.
4. After training, compute and print the accuracy on the full dataset using `argmax`. Aim to get well above 90%.

## 06. Saving and Loading

Lesson: [06-saving-and-loading.md](06-saving-and-loading.md)

Practice the full save/load cycle:

1. Define and briefly train any small model on synthetic data (reuse the training loop from the previous lesson).
2. Save a checkpoint dictionary containing the model state, optimizer state, and final epoch.
3. In a fresh model and optimizer, load the checkpoint and confirm training resumes without a loss spike.
4. Separately, save just the state_dict, reload it into a new model, switch to `eval()`, run one input through `torch.no_grad()`, and verify the output matches the original model's output on the same input.

## 07. Devices and GPUs

Lesson: [07-devices-and-gpus.md](07-devices-and-gpus.md)

Make a training loop device-agnostic:

1. Take the classifier training loop from the earlier lesson.
2. Add the device-detection block at the top and move the model to the device once.
3. Inside the loop, move each `batch_x` and `batch_y` to the device before the forward pass.
4. Log the per-epoch loss using `.item()`, and after training move the predictions back to the CPU and convert to NumPy.
5. Confirm the script runs unchanged whether `device` resolves to CPU, CUDA, or MPS.

## 07b. torch.compile and Mixed Precision

Lesson: [07b-compile-and-mixed-precision.md](07b-compile-and-mixed-precision.md)

Upgrade the device-agnostic training loop from the previous lesson:

1. Add a `torch.autocast(device_type="cuda", dtype=torch.bfloat16)` context around the forward pass and loss, keeping `backward()` and `step()` outside it.
2. Wrap the model in `torch.compile(model)`. Time the first training step and the tenth — confirm the first is much slower and the rest are faster.
3. Switch the dtype to `torch.float16` and add a `torch.amp.GradScaler("cuda")` with the three scaler calls. Confirm training is still stable.
4. Run `TORCH_LOGS="graph_breaks" python train.py` and check whether your model has any graph breaks in the forward pass.
5. Do a fixed-batch parity check: compare the FP32 eager output to the bf16 compiled output and confirm the max absolute difference is small.
