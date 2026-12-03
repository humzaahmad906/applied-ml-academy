# Homework: Course 13, Deep Learning & Neural Nets

One block per lesson. Read the lesson first, then do the task.

## 01. From Linear Models to Neurons

Lesson: [01-from-linear-to-neurons.md](01-from-linear-to-neurons.md)

Implement a single neuron in numpy that takes two inputs and applies a step nonlinearity: output 1 if `z >= 0`, else 0. By hand, pick weights and a bias so the neuron computes the **AND** function (output 1 only when both inputs are 1). Test it on all four input pairs `(0,0), (0,1), (1,0), (1,1)`. Then try to find weights for **XOR** with a single neuron — convince yourself it's impossible, and note what a second layer would need to add.

## 02. Activation Functions

Lesson: [02-activation-functions.md](02-activation-functions.md)

Plot all three activations and their gradients over the range `z ∈ [-6, 6]` using numpy (compute the values; sketch or print them). For each function, find the range of `z` where the gradient is essentially zero. Then explain in one sentence why a network built entirely from sigmoid hidden layers would train more slowly than one built from ReLU.

## 03. The Forward Pass

Lesson: [03-forward-pass.md](03-forward-pass.md)

Extend the two-layer example above to a three-layer network: 2 inputs → 4 hidden (ReLU) → 3 hidden (ReLU) → 1 output (sigmoid). Initialize the weight matrices with small random numbers (`np.random.randn(...) * 0.1`) and the biases with zeros. Run a forward pass on `x = [1.0, -1.0]` and print the shape of `z` and `a` at every layer. Confirm the shapes chain correctly — each layer's output length must match the next layer's expected input length.

## 04. Backpropagation

Lesson: [04-backpropagation.md](04-backpropagation.md)

Take the single-neuron example and add a second neuron in front of it (so: input → neuron A → neuron B → loss, both with sigmoid). Pick numbers, run the forward pass saving all intermediates, then compute `∂loss/∂w_A` by hand using the chain rule across both neurons. Verify your gradient numerically: nudge `w_A` by a tiny `ε = 1e-5`, recompute the loss, and check that `(loss_new - loss_old) / ε` matches your analytic gradient. They should agree to several decimal places.

## 05. Loss Functions and Optimizers

Lesson: [05-loss-and-optimizers.md](05-loss-and-optimizers.md)

Take the single neuron from the backpropagation module and wire in a full training step. Use MSE loss, compute the gradient by hand (you already did), and implement plain gradient descent: `w = w - lr * grad_w`, `b = b - lr * grad_b`. Run 100 steps with `lr = 0.5` on a fixed input/target pair and print the loss every 10 steps — watch it fall. Then rerun with `lr = 5.0` and `lr = 0.001` and describe what goes wrong in each case.

## 06. Training Loops and Batching

Lesson: [06-training-loops-and-batching.md](06-training-loops-and-batching.md)

Write a complete training loop around the two-layer network from earlier modules (2→3→1). Generate a small synthetic dataset — say, points where the label is 1 if `x1 + x2 > 0` — split it 70/15/15 into train/val/test, and train for 50 epochs with batch size 16. Log train and validation loss each epoch. Then deliberately break it two ways: (1) remove the per-epoch shuffle, and (2) set the learning rate 100x too high. Describe what each change does to your loss curves.

## 07. Regularization

Lesson: [07-regularization.md](07-regularization.md)

Take your trained two-layer network and deliberately overfit it: use a tiny training set (say 20 examples), a large hidden layer, and train for many epochs until validation loss clearly rises while training loss keeps dropping — plot both curves to confirm. Then add each technique one at a time: (1) weight decay with `lam = 1e-2`, (2) dropout at rate 0.3 on the hidden layer, (3) early stopping with patience 5. Note how each changes the gap between the training and validation curves.

## 07b. Normalization and Initialization

Lesson: [07b-normalization-and-initialization.md](07b-normalization-and-initialization.md)

Extend the numpy demo above to compare initializations *and* activations. First, run the 10-layer stack with `tanh` instead of ReLU under both He and Xavier init, and watch which one keeps the variance stable — you should see the opposite winner from the ReLU case. Then, in PyTorch, build a 20-layer MLP two ways: once with default `nn.Linear` weights and no normalization, once with explicit `kaiming_normal_` init and an `nn.LayerNorm` before each layer. Feed a batch through both and print the gradient norm of the *first* layer after one backward pass. Notice how the unnormalized, badly-initialized network's early-layer gradient is orders of magnitude smaller — that's the vanishing gradient you just learned to prevent.

## 08. Your First Neural Network

Lesson: [08-first-neural-network.md](08-first-neural-network.md)

Run the full network above and reproduce the curves. Then experiment: (1) shrink the hidden layer to 2 neurons — does it still solve XOR, and how does the curve change? (2) Set the learning rate to 5.0 and to 0.01 — watch one diverge and the other crawl. (3) Add the L2 weight decay from earlier and see whether the curves shift. For each, write one sentence on what the training curve told you before you even checked the final predictions.

## 08b. Modern Activations and What's Next

Lesson: [08b-modern-activations-and-whats-next.md](08b-modern-activations-and-whats-next.md)

Take the PyTorch snippet above and (1) swap `nn.GELU()` for `nn.ReLU()` and then `nn.SiLU()` — plot each activation over the range `-4` to `4` with `torch.linspace` and eyeball how ReLU's hard corner differs from the two smooth curves. (2) Print the gradient norm *before* clipping (`clip_grad_norm_` returns it) across a few steps — on this tiny problem it'll sit well under 1.0, so clipping never fires; that's the point of a seatbelt. (3) Write yourself two sentences: which architecture family you'd reach for if your next dataset were photographs, and which if it were sentences — and why the plain MLP would be the wrong tool for both.

---

*Sources on the current landscape: [SwiGLU: The Activation Function Powering Modern LLMs](https://saeedmehrang.github.io/blogs/language-modeling/llm-2025-overview/swiglu/), [SiLU / Swish — Sebastian Raschka](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/), [Activation Functions — ReLU, GELU, SiLU, and SwiGLU](https://tutorialq.com/ai/dl-foundations/activation-functions).*
