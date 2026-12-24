# 5.6 Modules, Data and the Training Loop

Here is a training loop with one line missing:

```python
for images, labels in loader:
    loss = loss_fn(model(images), labels)
    loss.backward()
    optimizer.step()
```

It runs without a warning. The loss may even fall for a while. But nobody clears the gradients, so every step uses the sum of all gradients since the start.

A training loop is about ten lines long, and most mistakes in it are silent like this one. So we build each piece ourselves, and end up with a small file that the rest of the course imports.

By the end you will be able to:

- write a layer, and explain how PyTorch finds its weights
- predict how many batches a loader gives
- write the training and validation loop from memory, and say what breaks if a line goes missing
- save a model and load it safely (continuing a stopped run exactly is optional)

**You need:** gradients and the backward pass ([5.3](03-gradient-engine.md)), logits and cross-entropy ([5.4](04-many-classes.md)), and tensor shapes ([5.5](05-tensors-and-shapes.md)). **Time:** about 3 hours with the lab.

The code is in [`code/training_lab.py`](../code/training_lab.py).

## 1. What the missing line does

Take the smallest model there is: one weight $w$, with loss $(w-3)^2$. The best value is 3. The slope is $2(w-3)$. Start at 0 with a learning rate of 0.1.

PyTorch **adds** each new gradient to what is already stored in `.grad`. It has to: if a weight is used twice, its two gradients must be summed (5.3). So you must clear the store yourself.

| Step | Cleared: gradient | Cleared: $w$ after | Not cleared: stored sum | Not cleared: $w$ after |
|---|---|---|---|---|
| 1 | -6 | 0.6 | -6 | 0.6 |
| 2 | -4.8 | 1.08 | -6 - 4.8 = -10.8 | 1.68 |
| 3 | -3.84 | 1.464 | -10.8 - 2.64 = -13.44 | 3.024 |
| 4 | -3.072 | 1.7712 | -13.44 + 0.048 = -13.392 | 4.3632 |

The broken version looks *faster* at first. After three steps it is almost at the best value. Then it flies straight past, because the stored sum still says "go right".

You have seen this rule before. Momentum (lesson [2.21](../../02-maths-for-ml/intermediate/21-momentum-and-adam.md)) keeps a running sum too: $v \leftarrow \beta v + g$, usually with $\beta = 0.9$. Forgetting to clear is the same rule with $\beta = 1$. Old gradients never fade.

Does it settle in the end? For our loss, no. Let $e = w - 3$ be the error. Two steps of the rule combine into

$$
e_{t+1} = (2 - 2\eta)\,e_t - e_{t-1}
$$

where $\eta$ is the learning rate. To solve it, try $e_t = r^t$, which gives $r^2 - (2-2\eta)r + 1 = 0$. The two solutions multiply to 1, the last term. For a small $\eta$ they are a complex pair, so each has size exactly 1. The error swings back and forth for ever and never shrinks. With $\beta = 0.9$ the last term is 0.9, the sizes are below 1, and the swing dies out.

It is an optimiser with no brakes. The sign: **fast early progress, then a loss that will not settle.**

## 2. A module: a box that knows its weights

A layer needs some numbers (weights) and a rule. The optimiser needs a list of all the weights in the model. `nn.Module` keeps that list for you. Here is our own linear layer:

```python
class Linear(nn.Module):
    """The same job as nn.Linear: (B, n_in) -> (B, n_out)."""

    def __init__(self, n_in, n_out):
        super().__init__()
        spread = 1 / math.sqrt(n_in)
        self.weight = nn.Parameter(torch.empty(n_out, n_in).uniform_(-spread, spread))
        self.bias = nn.Parameter(torch.empty(n_out).uniform_(-spread, spread))

    def forward(self, x):
        return x @ self.weight.T + self.bias
```

- **`nn.Parameter`** marks a tensor as "train me". It switches on gradient tracking.
- **`self.weight = ...`** looks like a normal Python assignment, but `nn.Module` watches it. When the value is a parameter, or another module, the module writes its name in a list. This is called **registering**.
- **`super().__init__()`** creates those lists, so it comes first.
- **`forward`** is the rule. You call `layer(x)`, not `layer.forward(x)`, because the call also runs hooks: extra functions that tools attach to a layer.
- The weight has shape (outputs, inputs), which is the layout of the library's `nn.Linear`. The starting range $\pm 1/\sqrt{n_{in}}$ is the library's default too. Lesson [5.16](../intermediate/16-signals-and-initialisation.md) explains when to change it.

Is ours correct? `check_linear` in the script copies our weights into the library's layer, feeds both the same input, and requires the same answer.

Modules can contain modules. `model.parameters()` walks through all of them:

```python
def mlp_model(hidden=256):
    return nn.Sequential(nn.Flatten(), Linear(784, hidden), nn.ReLU(), Linear(hidden, 10))
```

**Count the weights by hand** before you trust any model. Layer one has $784 \times 256 + 256 = 200{,}960$. The second has $256 \times 10 + 10 = 2{,}570$. Together 203,530. A plain linear model has $784 \times 10 + 10 = 7{,}850$, about 26 times fewer. Compare with `sum(p.numel() for p in model.parameters())`.

### The layer that nobody trains

```python
class Broken(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [Linear(784, 256), Linear(256, 10)]   # a plain list
```

A plain list is neither a parameter nor a module, so nothing gets registered. Here the optimiser refuses to start, because it receives no weights. That is the lucky case. If the output layer alone *is* registered, the optimiser trains that one and leaves the others at their random starting values. The loss still falls, because an output layer on random features does learn something. The hidden layers are also missing from the saved file.

The repair is `nn.ModuleList([...])`, which is a list that registers its content. The check is the count above.

### Buffers: numbers that travel but do not train

Some numbers belong to the model but are not trained, such as the running averages in BatchNorm, a layer that rescales its input ([5.17](../intermediate/17-normalisation.md)), or the mean and spread used to scale the input:

```python
class Scale(nn.Module):
    def __init__(self, mean, spread):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean))
        self.register_buffer("spread", torch.tensor(spread))

    def forward(self, x):
        return (x - self.mean) / self.spread
```

| | Trained by the optimiser | Moves with `model.to(device)` | Saved in `state_dict()` |
|---|---|---|---|
| `nn.Parameter` | yes | yes | yes |
| buffer | no | yes | yes |
| plain tensor attribute | no | **no** | **no** |

Putting the input scaling *inside* the model as a buffer removes a common production bug. Whoever loads the file cannot forget it.

## 3. Data: one example, then a batch

A **dataset** answers two questions: how many examples are there, and what is example number $i$?

```python
class ImageSet(Dataset):
    def __init__(self, images, labels):          # images: uint8, (N, 28, 28)
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i].unsqueeze(0).float() / 255, self.labels[i]
```

Why convert one image at a time? Because of memory. Fashion-MNIST has 60,000 training images of $28 \times 28 = 784$ pixels. At one byte per pixel that is about 47 MB. As `float32`, four bytes per pixel, it is about 188 MB. Both are fine here, so our shared code converts everything once and uses the ready-made `TensorDataset`. With large photos neither would fit, and `__getitem__` would open a file from the disk instead.

A **data loader** draws indices, calls the dataset for each one, and stacks the results into a batch. It also shuffles. Shuffling matters because each step only sees one batch. If the data is sorted by class, each step pulls the model towards whatever it saw last.

**Predict the number of batches.** We keep 5,000 of the 60,000 training images for validation, which leaves 55,000. With batches of 128:

$$
55{,}000 / 128 = 429.7 \quad\Rightarrow\quad 430 \text{ batches}, \qquad 55{,}000 - 429 \times 128 = 88 \text{ images in the last one}
$$

A learning-rate schedule needs the total: 4,300 steps in ten epochs. (An **epoch** is one pass through the training data.)

### The averaging mistake

That short last batch causes a quiet error. Take five images, in a batch of 4 with mean loss 1.0 and a batch of 1 with loss 3.0.

- Mean of the batch means: $(1.0 + 3.0)/2 = 2.0$
- True mean over the images: $(4 \times 1.0 + 1 \times 3.0)/5 = 1.4$

The single image counted four times as much as it should. Our validation set has the same problem: 5,000 images give 39 full batches and a last one with 8 images. Each of those 8 images would count $128/8 = 16$ times as much as any other.

The repair is to multiply each batch mean by its size, add up, and divide by the number of images. It works for any score that is a mean over images. It does *not* work for scores such as F1 or IoU, which are ratios of totals. For those, add up the counts and divide once.

### A split that stays put

`fashion_loaders` shuffles the official training images once with its own random generator, and takes the first 5,000 for validation. So the split depends only on `seed`, not on what ran earlier in the program. Otherwise one new line that draws a random number would move images from training to validation. The `limit` setting shortens only the training part. The test images come from the official test files, and nothing in the training code looks at them.

## 4. The five steps

| Step | Line | Reads | Changes |
|---|---|---|---|
| 1 Clear | `optimizer.zero_grad()` | | `.grad` of every weight |
| 2 Forward | `loss = loss_fn(model(inputs), targets)` | weights, batch | builds the graph |
| 3 Backward | `loss.backward()` | the graph | adds to `.grad` |
| 4 Clip (optional) | `clip_grad_norm_(...)` | `.grad` | shrinks `.grad` if it is too long |
| 5 Update | `optimizer.step()` | `.grad` | the weights |

Clearing may happen anywhere except between backward and update. Clipping belongs between those two. A scheduler, which sets the learning rate, comes after the update.

Here is the core of `fit`:

```python
for epoch in range(epochs):
    model.train()
    loss_sum, seen = 0.0, 0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), targets)
        loss.backward()
        if clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()                     # once per batch
        loss_sum += loss.item() * len(targets)
        seen += len(targets)
```

Details:

- **`model.train()` is inside the epoch loop.** Validation switches the model to its other mode.
- **`loss.item()`, not `loss`.** `loss` is a tensor that holds on to its whole graph. Adding it up as a tensor would keep the graphs of all 430 batches alive. `.item()` gives a plain number.
- **`inputs = inputs.to(device)`** needs the assignment, because `.to` on a tensor returns a new one. On a module, `model.to(device)` changes the module itself.
- **`scheduler.step()` once per batch** is a choice. The schedule must be built with the same unit. A cosine schedule planned for 10 epochs but stepped per batch reaches its end after 10 of the 4,300 steps.

**The training loss is not measured like the validation loss.** It is an average over an epoch in which the weights kept changing, with dropout on. (Dropout switches off random units during training, see [5.7](07-overfitting.md).) So a validation loss slightly *below* the training loss is not proof of a bug.

## 5. Validation: change nothing

Validation must not affect training. It needs two different switches, and people mix them up.

```python
was_training = model.training
model.eval()
with torch.no_grad():
    ...                              # add up loss x batch size, score x batch size
model.train(was_training)
```

- **`model.eval()`** changes how some layers *behave*. Dropout stops dropping. BatchNorm uses its stored averages and stops updating them. It does not touch gradients.
- **`torch.no_grad()`** stops the *graph* from being built. It saves memory and time. It does not touch dropout or BatchNorm.

You need both. With only `no_grad`, BatchNorm would keep updating its averages from validation images, which leaks validation data into the model.

`evaluate` puts the model back in the mode it found. Otherwise a call in the middle of an epoch would switch dropout off for the rest of it.

### Keep the best epoch

At the end, `fit` loads the weights of the epoch with the lowest validation loss. One line deserves attention:

```python
best_state = copy.deepcopy(model.state_dict())
```

`state_dict()` returns the *same* tensors that the optimiser keeps changing. Without the copy, you would always "restore" the last epoch.

Because we *chose* this epoch by its validation loss, that number is a little too good. The honest score comes from the test set, once, at the end. Lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) shows how large this effect can get.

## 6. Checkpoints

A **checkpoint** is a file from which you can use a model or continue a run. We save the `state_dict`, a dictionary from names to tensors, and not the model object. A saved object points at your class by name. Rename the class, and the file no longer opens.

```python
def load_checkpoint(path, model, optimizer=None) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])            # strict: a missing or extra name is an error
    ...
```

**`weights_only=True`.** `torch.save` uses Python's pickle format, and a pickle file can contain instructions that run when it is opened. A model file from a stranger is a program from a stranger. With `weights_only=True`, PyTorch only rebuilds tensors, simple types, dictionaries, and types you have allowed. It has been the default since version 2.6. Keep PyTorch up to date too: in versions up to 2.5.1 this protection [could be bypassed](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6) (checked 2026-12-23), and the documentation still says never to load data from an untrusted source. For weights that you share or download, the [safetensors](https://huggingface.co/docs/safetensors/index) format stores tensors without pickle.

So `extra` may hold only plain numbers, strings, lists and dictionaries. A NumPy number saves without complaint and then fails on *loading*. Convert with `float(x)` first.

**`map_location="cpu"`.** Without it, a tensor that was saved from a GPU wants to go back to that GPU, and fails on a laptop that has none. `load_state_dict` then copies the values to wherever the model lives.

**Strict loading.** If a name is missing or unexpected, loading stops. With `strict=False` it continues, and the missing layers keep their random weights. If you really need a partial load, as for a new output layer in [5.10](10-transfer-learning.md), compare the returned list of missing names with the list you expect.

**Save to a second file, then rename.** `save_checkpoint` writes a `.partial` file and swaps it in with `os.replace`. If the machine stops halfway, the old checkpoint is still whole.

### Continuing a run exactly (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

To *use* a model you need its weights. To *continue* a run as if nothing had happened, you need everything that affects the next step:

| Saved | If you forget it |
|---|---|
| weights | you start again |
| optimiser state | momentum and Adam's averages restart at zero, so the first steps differ and the loss may jump |
| scheduler state | the learning rate goes back to its starting value, or repeats its warm-up |
| position (epoch) | the run is too long or too short |
| random state | another batch order and other dropout masks: a fair run, but not the *same* run |

`fit` ends by loading the *best* weights, while the optimiser stands at the *last* epoch. Those two do not belong together. So to continue exactly, train one epoch per call. Then the best is also the last:

```python
for epoch in range(start, epochs):
    fit(model, train, val, loss_fn, optimizer, 1, device, scheduler=scheduler)
    save_checkpoint("runs/last.pt", model, optimizer, extra={
        "epoch": epoch + 1,
        "scheduler": scheduler.state_dict(),
        "shuffle": train.generator.get_state().tolist(),
        "torch_rng": torch.get_rng_state().tolist(),
    })
```

When you come back, build everything as before, move the model to its device *before* you load the optimiser state, and put the four extras back:

```python
extra = load_checkpoint("runs/last.pt", model, optimizer)
start = extra["epoch"]
scheduler.load_state_dict(extra["scheduler"])
train.generator.set_state(torch.tensor(extra["shuffle"], dtype=torch.uint8))
torch.set_rng_state(torch.tensor(extra["torch_rng"], dtype=torch.uint8))
```

You now have to remember the best epoch yourself, in a second file such as `best.pt`. Dropout on a GPU uses that device's own random state, which needs saving as well. Even then, PyTorch [does not promise](https://docs.pytorch.org/docs/2.16/notes/randomness.html) fully repeatable results across versions or platforms. On a CPU you can test it: train four epochs in one go, then two plus two with a restart, and compare the weights. Project [5.21](../intermediate/21-project-trainer.md) makes this a required test.

## 7. The shared file

The rest of the course imports these functions. `fashion_loaders` downloads on its first call, never on import, and gives images `(B, 1, 28, 28)` from 0 to 1. `fit` returns with the best epoch's weights loaded.

```python
set_seed(0)
device = pick_device()
train, val, test = fashion_loaders()
model = mlp_model()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
history = fit(model, train, val, nn.CrossEntropyLoss(), optimizer, epochs=10, device=device)
```

At work you will also meet PyTorch Lightning, or the `Trainer` class in Hugging Face Transformers. They hide this loop, and add logging, restarts and training on several GPUs. When a run goes wrong, you still debug these five steps.

## 8. The lab: does a hidden layer earn its place?

**Compared:** a linear model (7,850 weights) against the MLP (203,530 weights).

**Data:** Fashion-MNIST, small grey pictures of clothes in ten classes, with 10,000 test images, under the [MIT licence](https://github.com/zalandoresearch/fashion-mnist) (checked 2026-12-23). The test classes are balanced, so always guessing one class scores 10%.

**Kept honest by:**

- the same split, the same batch size and the same ten epochs for both
- the same three learning rates for both, chosen by validation loss
- three seeds per model, which change the starting weights and the batch order
- one look at the test set, after all choices are made

**Score:** test accuracy. For each image we take the share of seeds that got it right, subtract linear from MLP image by image, and resample the images to get a 95% range. This paired comparison (7.5) covers the luck of *which images* are in the test set. It does not cover the luck of the seed, so read the accuracies per seed next to it.

> Run it yourself: `python code/training_lab.py --quick`, then `python code/training_lab.py`. Use the quick one only to see that everything works.

**How to read it:**

- **The range is above zero, and every MLP seed beats every linear seed.** The hidden layer helps on this task.
- **The range includes zero, or the seeds overlap.** You have not shown a gain. Compare the training losses. If the MLP's training loss is clearly lower but its validation loss is not, it is memorising (5.7). If its training loss is no lower, it was not trained well: more epochs, or another rate.
- **The chosen rate is the largest or smallest of the three.** The best rate may lie outside your list. Widen it for *both* models.
- **The best epoch is the last one.** Train longer.
- **Accuracy near 10%.** That is guessing. Go to [5.18](../intermediate/18-broken-training.md).

The last lines save the MLP, load it into a *new* model with other random weights, and print the validation loss of both. They should agree up to tiny rounding. If not, something the model needs is not in the file, usually a tensor that should have been a buffer.

## 9. Where it breaks

| Mistake | What you see | Check |
|---|---|---|
| Gradients not cleared | good start, then a loss that will not settle | look for `zero_grad` before `backward` |
| Layers in a plain list | learns less than it should | count the parameters |
| Optimiser built, then a layer replaced | the new layer never changes | build the optimiser last |
| `eval()` forgotten | scores change when you ask twice | evaluate twice and compare |
| Continuing without the optimiser state | the loss jumps after a restart | compare with a run that never stopped |

About the third row: the optimiser holds references to the tensors it was given. After `model[3] = Linear(256, 5)` it still updates the old layer.

## Exercises

**1. Batches.** You train on 10,000 images with batches of 64, for 5 epochs. How many steps does the scheduler need, and how big is the last batch? (Answer: 157 batches per epoch, so 785 steps. The last batch has $10{,}000 - 156 \times 64 = 16$ images.)

**2. No clearing, one step further.** Continue the table in section 1 to step 5 for the broken loop. (Answer: the gradient is $2 \times 1.3632 = 2.7264$, the sum is $-10.6656$, and $w = 5.42976$. It is still moving away.)

**3. Use accumulation on purpose.** Your memory only fits batches of 32, but you want the gradient of a batch of 128. Write the loop. (Answer: run four small batches, call `(loss / 4).backward()` for each, then step and clear once. The mean over 128 is the mean of the four means, so we divide. With BatchNorm it is still not identical, because each small batch is normalised by itself.)

**4. Harder: a clean restart (optional, end of section 6).** Write the CPU test from section 6. For a model without dropout, one of the saved items does not matter. Which one? (Answer: `torch_rng`, because the shuffle uses its own generator, and no other random number changes the weights.)

## Check yourself

<details>
<summary>A saved model gives other predictions after loading. The weights are all equal. Where do you look?</summary>

First at the mode: is `eval()` missing? Then at anything that is not a parameter or a buffer: a plain tensor attribute, or input scaling that was done outside the model.
</details>

<details>
<summary>Your model scores 0.90 with batches of 128 and 0.89 with batches of 500. What is wrong?</summary>

Either the code averages batch means without weights, or the model is still in training mode, so that BatchNorm depends on the batch. Check both.
</details>

## Summary

- A module registers parameters and buffers when you assign them. Plain lists and plain tensors are invisible to it.
- The loop is: clear, forward, backward, clip if needed, update. Not clearing is momentum that never fades.
- Weigh every batch by its size. Validation needs `eval()` and `no_grad()`, and must change nothing.
- Copy the best weights, and remember that the best validation number flatters you.
- Save names and tensors, load them strictly and with `weights_only=True`. To continue a run exactly, you need more than the weights (optional part of section 6).

**Next: [5.7 Overfitting and What to Do](07-overfitting.md).** The network now learns its training images. Perhaps too well: it can learn them by heart and still know nothing about new ones.

## Further reading

- [PyTorch: Serialization semantics](https://docs.pytorch.org/docs/2.16/notes/serialization.html). What `weights_only` allows, and its limits.
- [PyTorch: Reproducibility](https://docs.pytorch.org/docs/2.16/notes/randomness.html). What cannot be promised.
- [Andrej Karpathy: A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) (2019). Why silent failure is the normal case.
