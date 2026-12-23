# Course 5 build plan: Deep Learning, Vision and RL

Read `docs/agents/writer-rules.md`, then this whole file. Do only your letter's lessons. Lessons go in `05-deep-learning-vision-rl/`, code in `code/`, figures in `images/`.

## 1. Goal and size

At the end the reader can build a network and its gradient engine from nothing, train in PyTorch, explain a broken run, build and score vision models, generate small images, and train an agent with PPO.

**28 lessons, 5 parts, 3 projects.** Parts: A networks from scratch (5.1 to 5.7), B PyTorch (5.8 to 5.12), C vision (5.13 to 5.21), D generating images (5.22, 5.23), E reinforcement learning (5.24 to 5.28). Projects: 5.12, 5.21, 5.28 (final).

**Merged:** 13/01 with 13/02; 13/03 and 13/08 into the first network; 13/06 with 14/03, 14/04, 14/04b, 14/05 and 14/06 into one training lesson; 14/07 with 14/07b; 15/01 with 15/02; 15/12 (the VAE half) into latent diffusion; 18/01 with 18/02.

**Dropped, with the reason:**
- 15/10 video, 15/14 3D vision: each needs its own course.
- 15/11 self-supervised learning: contrastive loss is owned by 7.5 and 7.21. Lesson 5.20 gives masked pretraining one paragraph.
- 15/15 vision and language: owned by 7.21 to 7.24.
- 15/16 scale and frontier: course 6 owns distributed training; the rest is a survey.
- 15/12 GANs: half a page in 5.22, as the contrast to diffusion. No GAN code.
- 15/09: only Grad-CAM (5.21) and one adversarial exercise (5.16) stay.
- 18/06 RL for LLMs: theory in course 6, practice in 7.18.

## 2. Writers

|Writer|Lessons|
|---|---|
|A|5.1, 5.2, 5.3|
|B|5.4, 5.7|
|C|5.5, 5.6, 5.10|
|D|5.8, 5.9, 5.11|
|E|5.12, 5.16, 5.21|
|F|5.13, 5.14, 5.15|
|G|5.17, 5.18|
|H|5.19, 5.20|
|I|5.22, 5.23|
|J|5.24, 5.25|
|K|5.26, 5.27, 5.28|

All start together. Code against section 4 exactly.

**No outputs.** No printed results or result comments, even for snippets. Hand sums and exercise answers stay. Write `> Run it yourself: python <file>.py` and explain how to read each possible result, not what it will be.

**Data for the whole course.** Fashion-MNIST (small, grey, 10 classes) for classifiers and diffusion; Oxford-IIIT Pet for transfer learning and segmentation; shapes drawn by the script for detection; a grid and CartPole for RL. Do not use CIFAR-10 or COCO training.

**Devices.** All scripts must work on `cuda`, `mps` and `cpu`, with a `--quick` flag that uses a small subset. Never give running times.

## 3. Which lesson owns which idea

|Idea|Owner|
|---|---|
|Neuron, hidden layer, activations (sigmoid, ReLU, GELU)|5.1|
|Computation graph, reverse-mode differentiation, gradient check|5.2|
|Softmax for many classes, logits, stable log-softmax, batches as matrices|5.3|
|Momentum, Adam, AdamW, schedules, warm-up|5.4|
|Vanishing and exploding signals, Xavier and He initialisation|5.5|
|BatchNorm, LayerNorm, RMSNorm, train and eval mode in norms|5.6|
|Weight decay as a regulariser, dropout, early stopping|5.7|
|Tensor shapes, views, reading shape errors|5.8|
|`nn.Module`, `DataLoader`, training loop, checkpoints|5.9|
|Gradient clipping, one-batch test, reading broken curves|5.10|
|Devices, 16-bit training, loss scaling, `torch.compile`|5.11|
|Kernel, stride, padding, weight sharing|5.13|
|Pooling, receptive field, where parameters sit|5.14|
|Residual connections|5.15|
|Augmentation, frozen or tuned backbones|5.16|
|Boxes, IoU, NMS, average precision|5.17|
|Box targets, class imbalance in detection, focal loss|5.18|
|Pixel labels, transposed convolution, U-Net, Dice|5.19|
|Patches, position embeddings for images, CNN or ViT|5.20|
|Grad-CAM, error analysis on images|5.21|
|Forward noise, noise prediction, DDPM and DDIM sampling|5.22|
|VAE, latent diffusion, classifier-free guidance|5.23|
|MDP, return, discount, Bellman, value iteration|5.24|
|TD error, Q-learning, exploration, replay, target network|5.25|
|Policy gradient, reward-to-go, baseline|5.26|
|Actor-critic, GAE, clipped objective|5.27|

**Owned elsewhere. Use it and point there in one line.**

|Idea|Owner|
|---|---|
|NumPy and basic broadcasting|course 1|
|Derivatives, chain rule, plain gradient descent, cross-entropy, KL|course 2|
|Logistic regression, splits, leakage, precision and recall, calibration|course 4|
|Attention in full, transformer blocks, many-GPU training, RL theory for LLMs|course 6|
|Test-set size, bootstrap ranges, McNemar, Wilson|7.3|
|Contrastive loss 7.5, CLIP 7.21, vision-language models 7.22, GRPO 7.18|course 7|

## 4. Shared code

Only these cross from one writer to another. Importing a file must not download anything or start training. Tensors are `float32` unless stated.

### `code/training_lab.py` (D, lesson 5.9)

```python
def set_seed(seed: int) -> None
def pick_device() -> torch.device          # cuda, then mps, then cpu
def fashion_loaders(batch_size=128, val_size=5000, seed=0, root="data",
                    limit=None) -> tuple[DataLoader, DataLoader, DataLoader]
def accuracy(outputs, targets) -> float
def evaluate(model, loader, loss_fn, device, score_fn=accuracy) -> tuple[float, float]
def fit(model, train_loader, val_loader, loss_fn, optimizer, epochs, device,
        scheduler=None, clip=None, score_fn=accuracy) -> dict
def save_checkpoint(path, model, optimizer=None, extra=None) -> None
def load_checkpoint(path, model, optimizer=None) -> dict
```

- `fashion_loaders` gives train, validation, test. Images are `(B, 1, 28, 28)` in the range 0 to 1, labels `(B,)` of `int64`. Validation comes out of the official 60,000 training images by seed. `limit` keeps the first N training images after the seeded shuffle; validation and test do not change.
- `score_fn(outputs, targets)` returns the mean score of one batch. `evaluate` returns `(mean loss, mean score)`, both weighted by batch size, and leaves the model in the mode it found it in.
- `fit` steps `scheduler` once per batch, clips the total gradient norm to `clip` if given, moves the model to `device`, and loads the weights with the lowest validation loss at the end. It returns lists `train_loss`, `val_loss`, `val_score`, and the integer `best_epoch` (from 0).
- `load_checkpoint` uses `weights_only=True` and strict loading, and returns `extra` or `{}`. `extra` holds only plain numbers, strings, lists and dicts.

Example: `history = fit(model, train, val, nn.CrossEntropyLoss(), opt, epochs=5, device=pick_device())`

### `code/cnn_lab.py` (F, lesson 5.14)

```python
class SmallCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=10)   # forward: (B,C,H,W) -> (B,num_classes)
```

Two blocks of 3x3 convolution with padding 1, ReLU and 2x2 max pooling, with 32 then 64 channels; then global average pooling and one linear layer. No normalisation. Example: `SmallCNN()(images)`

### `code/residual_lab.py` (F, lesson 5.15)

```python
class SmallResNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=10, width=32, blocks=(2, 2, 2), residual=True)
```

`(B,C,H,W)` to `(B,num_classes)`. `residual=False` removes only the additions. Example: `logits = SmallResNet(width=16)(images)`

### `code/segmentation_lab.py` (H, lesson 5.19)

```python
def pet_mask_loaders(size=128, batch_size=16, val_fraction=0.15, seed=0, root="data",
                     limit=None) -> tuple[DataLoader, DataLoader, DataLoader]
class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, width=16)   # (B,C,H,W) -> (B,num_classes,H,W)
def mask_scores(pred, target, ignore=255) -> dict
```

- Loaders give images `(B,3,size,size)` in the range 0 to 1 and masks `(B,size,size)` of `int64`: 0 background, 1 pet, 255 the unclear border. Validation comes out of the official `trainval` split, stratified by breed. The official `test` split is the third loader. Augmentation is applied to the training part only, and a flip moves image and mask together.
- `size` must be divisible by 8. `pred` and `target` are label maps `(B,H,W)`. `mask_scores` returns `iou` and `dice` for class 1, pooled over the pixels passed in. If prediction and truth are both empty, both are 1.0.

Example: `scores = mask_scores(UNet()(images).argmax(1), masks)`

### `code/grid_lab.py` (J, lesson 5.24)

```python
class GridWorld:
    size: int; n_states: int; n_actions: int = 4; goal: int
    def __init__(self, size=5, walls=((1,1),(2,1),(3,3)), goal=(4,4),
                 slip=0.0, max_steps=50, seed=0)
    def free_states(self) -> list[int]                 # not walls, goal included
    def reset(self, start=None, goal=None) -> int
    def step(self, action) -> tuple[int, float, bool, bool]
    def transitions(self, state, action) -> list[tuple[float, int, float, bool]]
    def render(self, cell=8) -> np.ndarray             # uint8, (size*cell, size*cell, 3)
def value_iteration(env, gamma=0.95, tol=1e-8) -> tuple[np.ndarray, np.ndarray]
```

- State id is `row * size + col`. Actions: 0 up, 1 down, 2 left, 3 right. Moving into a wall or the edge leaves the agent in place. With probability `slip` the agent also stays in place.
- Reward is 1.0 on entering the goal and 0.0 otherwise. `step` returns `(next_state, reward, terminated, truncated)`. `truncated` is true when `max_steps` is reached without the goal.
- `reset` takes state ids. With `start=None` it draws a free cell that is not the goal. `goal=None` keeps the current goal.
- `transitions` lists `(probability, next_state, reward, terminated)`. The goal is terminal and returns itself with reward 0.
- `render` draws agent, goal and walls in different colours.
- `value_iteration` returns values `(n_states,)` and greedy actions `(n_states,)` for the current goal. Walls and goal have value 0 and action 0.

Example: `env = GridWorld(); s = env.reset(); s2, r, terminated, truncated = env.step(1)`

## 5. The lessons

Each entry: opening, cover, sums by hand (checked), code and tool, lab, where it breaks, done when. Every lab uses several seeds, equal tuning effort per method, and choices made on validation.

### Part A. Networks from scratch (NumPy)

**5.1 One neuron and what it cannot do** · `01-one-neuron.md`, `code/neuron_lab.py` · 13/01, 13/02
- Open: XOR. A line needs b < 0, w1+b > 0, w2+b > 0, w1+w2+b < 0; adding the middle two gives a contradiction.
- Cover: weights, bias, sigmoid, ReLU, GELU, dead ReLU; stacked linear layers stay linear.
- Hand: h1 = ReLU(x1+x2), h2 = ReLU(x1+x2-1), h1 - 2h2 gives 0, 1, 1, 0. One step: x (2,1), w (1,-1), b 0, target 0: z 1, p 0.731, loss 1.313, gradient (1.462, 0.731), bias 0.731.
- Lab: train a neuron on XOR and on separable data. Breaks: a network that can represent XOR may still not learn it.
- Done when the reader can say what the hidden layer adds.

**5.2 A gradient engine from scratch** · `02-gradient-engine.md`, `code/autograd_lab.py` · 13/04, 14/02
- Open: nudging a million weights one by one needs a million extra forward passes.
- Cover: graph, local slopes, backward order, adding gradients, forward against reverse mode.
- Hand: f = ab + a at (2,3): 8, slopes 4 and 2. Then h = ReLU(w1x+b1), o = w2h+b2, L = (o-y)^2 with x 2, w1 0.5, b1 1, w2 3, b2 -1, y 4: h 2, o 5, L 1; gradients w2 4, b2 2, w1 12, b1 6.
- Code: `Value` with `backward()`, central-difference check, same sum in PyTorch. Lab: gradient error against nudge size.
- Breaks: a second backward without clearing; checking at the ReLU corner. Done when the reader can add an operation.

**5.3 A classifier for many classes** · `03-many-classes.md`, `code/softmax_lab.py` · 13/03, 13/05, 13/08
- Open: ten separate sigmoids all say yes.
- Cover: logits, softmax, cross-entropy, batches as matrices, derive "probability minus one-hot".
- Hand: logits (2,1,0): 0.665, 0.245, 0.090; class 0 right: loss 0.408, gradient (-0.335, 0.245, 0.090).
- Code: two-layer network with matrix backpropagation, stable log-softmax, gradient check; then `CrossEntropyLoss`. Lab: three-arm spiral, linear model against network, majority baseline.
- Breaks: softmax twice; logits of 1000. Done when all backward shapes are listed.

**5.4 Optimisers: from SGD to AdamW** · `04-optimisers.md`, `code/optimiser_lab.py` · 13/05, 14/04b
- Open: a narrow valley, (x^2 + 25y^2)/2, where plain descent needs a rate below 0.08.
- Cover: mini-batch noise, momentum, Adam, bias correction, AdamW, warm-up, cosine decay.
- Hand: v = 0.9v + g: 4,4,4 gives 4, 7.6, 10.84; 4,-4,4 gives 4, -0.4, 3.64. Adam's first step is the same for gradients 4 and 0.04. With w 10, gradient 0, rate 0.001, decay 0.01: AdamW moves 0.0001, Adam with L2 about 0.001.
- Code: each rule, checked against `torch.optim`. Lab: same number of rate trials each; a tie with SGD is a valid result.
- Breaks: scheduler stepped in the wrong unit. Done when the reader can say why Adam ignores gradient size.

**5.5 Keeping signals alive** · `05-signals-and-initialisation.md`, `code/signals_lab.py` · 13/07b, 13/08b
- Open: ten linear layers, width 100, weight spread 0.01: each multiplies by 0.1, leaving 1e-10.
- Cover: equal weights stay clones, forward and backward size, Xavier, He.
- Hand: ReLU keeps half the second moment, so width x Var(w) / 2 = 1; width 100 gives variance 0.02, spread 0.141.
- Code: sizes per layer through 30 layers; `nn.init`. Lab: train a 20-layer MLP from three starts.
- Breaks: it holds only at step zero. Done when He is derived for a new width.

**5.6 Normalisation layers** · `06-normalisation.md`, `code/norms_lab.py` · 13/07b
- Open: a model gives one image another answer because `eval()` was forgotten.
- Cover: BatchNorm, running averages, LayerNorm, RMSNorm, GroupNorm, placement; why it helps is debated.
- Hand: rows (1,10), (3,20): BatchNorm (-1,-1), (1,1); LayerNorm (-1,1), (-1,1). (1,2,3,6): LayerNorm (-1.069, -0.535, 0, 1.604); RMSNorm (0.283, 0.566, 0.849, 1.697).
- Code: three layers, checked in both modes. Lab: norms at batch 2, 16, 128.
- Breaks: batch of 1; running averages that move in a frozen backbone. Done when the reader names the averaged axes for images.

**5.7 Overfitting and what to do** · `07-overfitting.md`, `code/overfitting_lab.py` · 13/07
- Open: a large network can fit random labels.
- Cover: more data, weight decay, inverted dropout, early stopping, capacity.
- Hand: (4,6,2,8), keep 0.5, mask (1,0,1,0) gives (8,0,4,0). Validation 0.60, 0.50, 0.45, 0.47, 0.46, 0.48 with patience 3 stops after epoch 6, keeps epoch 3.
- Code: dropout and early stopping. Lab: 1,000 Fashion-MNIST images, each remedy against four times the data; paired ranges (7.3).
- Breaks: regularising an underfit model. Done when the reader picks a remedy from two curves.

### Part B. PyTorch

**5.8 Tensors, shapes and shape errors** · `08-tensors-and-shapes.md`, `code/shapes_lab.py` · 14/01, 14/01b, 14/02
- Open: predictions `(3,1)`, targets `(3,)`, both 1, 2, 3: squared error is 12/9 = 1.333, not 0, with no error raised.
- Cover: dtype, stride, `view`, `reshape`, `permute`, batched products, `gather`, `detach`, `no_grad`. Read errors in four steps: operation, shapes, axis, last correct line.
- Hand: strides of a `(2,3)` tensor are (3,1), of its transpose (1,3); show why `view` refuses.
- Code: `expect(tensor, "B 1 28 28")`, six broken functions and repairs. Lab: predict shapes, then run.
- Breaks: `reshape` where `permute` was needed scrambles silently. Done when the bad axis is found without guessing.

**5.9 Modules, data and the training loop** · `09-training-loop.md`, `code/training_lab.py` · 13/06, 14/03 to 14/06, 14/04b
- Open: a loop that forgets to clear gradients and still runs.
- Cover: parameters, buffers, `Dataset`, `DataLoader`, the five steps, validation, checkpoints, safe loading.
- Hand: batches of 4 and 1 with losses 1.0 and 3.0: true mean 1.4, mean of means 2.0. 55,000 images at 128 give 430 batches, the last with 88.
- Code: section 4; build `Linear` first. Lab: MLP against linear model; save, load, compare validation loss.
- Breaks: layers in a plain list are not registered; resuming without optimiser state. Done when signatures match and importing downloads nothing.

**5.10 When training goes wrong** · `10-broken-training.md`, `code/broken_training_lab.py` · 13/08b, 14/05
- Open: the loss becomes NaN and a lower rate only hides why.
- Cover: ordered checks: look at a batch, starting loss near ln 10 = 2.303, fit one batch, gradient norm per layer, update against weight size, curves; clipping.
- Hand: (3,4,12) has norm 13; clipped to 6.5 it is (1.5,2,6). Clipping each value gives (3,4,6.5), a new direction.
- Code: self-contained norm logger and `clip`, checked against `clip_grad_norm_`. Lab: a healthy run and five faults: high rate, shuffled labels, uncleared gradients, double softmax, forgotten eval mode.
- Breaks: constant clipping hides a bad rate. LLM faults: 7.16. Done when each fault has one check that proves it.

**5.11 Faster training: 16-bit and compile** · `11-faster-training.md`, `code/speed_lab.py` · 14/07, 14/07b
- Open: a GPU waiting for the data loader.
- Cover: timing with sync, float16, bfloat16, autocast, loss scaling, unscale before clipping, `torch.compile`, graph breaks, parity check.
- Hand: smallest positive float16 is 5.96e-8, so 1e-8 becomes 0; times 1024 it survives. bfloat16 rounds 1 + 2^-9 to 1. Loading 60 of 100 ms: doubling model speed gives 80 ms.
- Code: a timer and four loops, skipped with a message if unsupported. Lab: speed, memory, score and output difference together; small models may gain nothing.
- Breaks: changing shapes recompile. Done when each tool is matched to its bottleneck.

**5.12 Project 1: a trainer you can trust** · `12-project-trainer.md`, `code/project_trainer/` · 13/08, 14/homework
- Task: one command trains and tests a Fashion-MNIST classifier from a config. Uses `training_lab`, `SmallCNN`.
- Steps: linear baseline, MLP, CNN, at most 12 planned trials, one test run.
- Must have: seeds, resume, tests for one-batch fitting and save/load, recall per class, 20 errors read by hand, blank report form.
- Pass mark: resume matches on CPU; the CNN beats the linear model with a paired range above zero, or the report explains why not.
- Breaks: near-copies across splits; choosing by test score.

### Part C. Vision

**5.13 Convolution by hand** · `13-convolution.md`, `code/convolution_lab.py` · 15/01, 15/02
- Open: 224x224x3 inputs to 1,000 dense units need 150,528,000 weights.
- Cover: image layout, kernels, channels, stride, padding, weight sharing, shift equivariance.
- Hand: five rows (0,0,1,1,1), kernel rows (1,0,-1): 3x3 map with rows (-3,-3,0). Size = floor((n+2p-k)/s)+1: 28, 3, 1, 2 gives 14.
- Code: loops, then channels, checked against `F.conv2d`. Lab: shift then filter, against filter then shift.
- Breaks: stride and edges spoil equivariance. Done when a map is filled on paper.

**5.14 A small CNN** · `14-small-cnn.md`, `code/cnn_lab.py` · 15/03, 15/04
- Open: one 3x3 layer sees edges, never the whole shoe.
- Cover: pooling, receptive field, flatten or global average, LeNet to VGG.
- Hand: conv, conv, pool, twice: field 3, 5, 6, 10, 14, 16. Parameters 320 + 18,496 + 650 = 19,466; a flattened 3,136-128-10 head makes 421,642. At 64 channels, one 5x5 has 102,400 weights, two 3x3 have 73,728.
- Code: section 4, plus a field calculator. Lab: against an MLP of similar size, at several data sizes and on shifted test images.
- Breaks: global pooling discards position (see 5.28). Done when shapes, parameters and field are predicted.

**5.15 Residual connections** · `15-residual-networks.md`, `code/residual_lab.py` · 15/04
- Open: a deeper plain network with worse **training** error.
- Cover: F(x) + x, slope 1 + F'(x), size changes, block order, what the paper says about the cause.
- Hand: 20 slopes of 0.5 leave 9.54e-7; 20 of 1 + 0.1 give 6.73. Additions stop vanishing, not growth.
- Code: `SmallResNet`; read `torchvision` ResNet-18. Lab: about 8, 20, 44 layers with and without additions, training loss first.
- Breaks: additions that broadcast by accident. Done when optimisation failure and overfitting are told apart.

**5.16 Transfer learning and augmentation** · `16-transfer-learning.md`, `code/transfer_lab.py` · 15/05, 15/09
- Open: 37 breeds, about 200 images each.
- Cover: frozen or tuned, smaller backbone rate, the weights' own transforms, BatchNorm when frozen, label-safe augmentation.
- Hand: new head 512x37+37 = 18,981 weights; ResNet-18 backbone 11,176,512.
- Code: parameter groups, own breed loaders. Lab: scratch, frozen, tuned at 5, 20 and all images per breed. ImageNet contains cats and dogs, so say this case is friendly.
- Breaks: wrong normalisation raises no error. Exercise: derive FGSM. Done when freeze or tune is chosen from data.

**5.17 Scoring a detector: IoU, NMS and mAP** · `17-iou-nms-map.md`, `code/boxes_lab.py` · 15/06
- Open: every dog found, five boxes on each. What is the accuracy?
- Cover: box formats, matching, precision and recall, AP, thresholds 0.50 to 0.95.
- Hand: A (0,0,10,10), B (2,0,12,10), C (5,5,15,15): IoU AB 0.667, AC 0.143, BC 0.212; scores 0.9, 0.8, 0.7, NMS at 0.5 keeps A, C. Four objects; hit, miss, hit, hit, miss: precision 1, 0.5, 0.667, 0.75, 0.6; recall 0.25, 0.25, 0.5, 0.75, 0.75; envelope area 0.625; 101-point rule 0.629.
- Code: `iou_matrix`, `nms`, `average_precision`, checked against `torchvision.ops`. Lab: predict how one change moves AP.
- Breaks: real overlapping objects. Done when AP is worked on paper.

**5.18 Build a one-stage detector** · `18-one-stage-detector.md`, `code/detector_lab.py` · 15/06
- Open: a CNN with four outputs meets two objects.
- Cover: grid, assignment, encoding, losses, focal loss, decoding; two-stage and DETR compared briefly.
- Hand: 64x64 image, stride 8, centre (30,20), size 16x24: column 3, row 2, offsets 0.75, 0.5, log sizes 0.693, 1.099. Focal, gamma 2: p 0.9: 0.105 to 0.00105; p 0.1: 2.303 to 1.865. One object leaves 63 of 64 cells empty.
- Code: script-drawn shapes, up to three per image; a pretrained `torchvision` detector. Lab: plain against focal loss, average-box baseline, then smaller shapes.
- Breaks: two centres in one cell; keep those in the test. Done when decode undoes encode.

**5.19 Segmentation with a U-Net** · `19-segmentation.md`, `code/segmentation_lab.py` · 15/06
- Open: "all background" scores 90%.
- Cover: semantic and instance masks, encoder, decoder, joined skips, upsampling, Dice loss.
- Hand: 100 pixels, 10 object, 6 hits, 2 false, 4 missed: accuracy 94%, IoU 0.5, Dice 0.667 = 2 IoU/(1+IoU). Transposed convolution of (1,2) with (1,1,1), stride 2: (1,1,3,2,2).
- Code: section 4; when to use SAM. Lab: with and without skips; baselines all background, all pet, centre ellipse; per image and pooled.
- Breaks: smooth resizing of masks invents classes. Done when a high-accuracy useless mask is explained.

**5.20 Vision transformers** · `20-vision-transformers.md`, `code/vit_lab.py` · 15/07, 15/11
- Open: two far corners that a CNN's early layers cannot compare.
- Cover: patches, positions, class token or mean, cost, weak built-in assumptions, masked pretraining in one paragraph. One small attention head only; course 6 owns the rest.
- Hand: query (1,0), keys (1,0), (0,1), (1,1), values (10,0), (0,10), (5,5): weights 0.401, 0.198, 0.401, output (6.017, 3.983). 32x32, patch 4: 64 tokens, 65 with class, 4,225 pairs.
- Code: patch embedding as strided convolution, small ViT with library attention. Lab: against a CNN at 1,000, 10,000 and all images; without positions.
- Breaks: new image sizes. Done when the reader can argue both ways.

**5.21 Project 2: a pet photo inspector** · `21-project-pet-inspector.md`, `code/project_pets/` · 15/08, 15/09
- Task: photo in; breed, mask and "not sure" out. Uses `UNet`, `pet_mask_loaders`, `mask_scores`, ResNet-18.
- Question: does removing the background help? Compare full photo, true mask (a ceiling, not usable live), predicted mask.
- Steps: one split for both models; "not sure" threshold on validation; one test run; error against share kept.
- Teach Grad-CAM. Hand: weights 2, -1, values 3, 4: 6 - 4 = 2, kept by ReLU. A heatmap is not proof.
- Pass mark: paired range, 30 errors sorted by cause, blank report form. Breaks: photos with no pet.

### Part D. Generating images

**5.22 Diffusion from scratch** · `22-diffusion.md`, `code/diffusion_lab.py` · 15/13, 15/12
- Open: squared error draws the average shoe, a blur. GANs in half a page.
- Cover: closed-form noising by induction, noise prediction, time embedding, DDPM, DDIM.
- Hand: betas 0.1, 0.2, 0.5: products 0.9, 0.72, 0.36. x0 1, noise 0.5, step 2: x 1.113; recover x0; DDIM step to 0.9: 1.107; DDPM mean 1.033. Explain the difference.
- Code: 2D points, then Fashion-MNIST at 32x32 with its own small U-Net. Lab: 10, 50, all steps from the same noise; classifier features and nearest training image; compare with real images.
- Breaks: images scaled 0 to 1; falling loss, poor samples. Done when the last-step indices are right.

**5.23 Latent diffusion and guidance** · `23-latent-diffusion.md`, `code/latent_diffusion_lab.py` · 15/12, 15/13
- Open: 512x512x3 is 786,432 numbers; a 64x64x4 latent is 16,384, 48 times fewer.
- Cover: autoencoder gaps, VAE loss, latent scaling, class conditioning, guidance, flow matching in one paragraph.
- Hand: mean 1, variance 0.25: KL 0.818. Noise 0.2 without, 0.5 with condition: scale 1 gives 0.5, scale 3 gives 1.1.
- Code: VAE 32x32x1 to 8x8x4, conditional latent model; `diffusers` with a checked licence. Lab: guidance 1, 3, 7, class match and variety apart; pixel diffusion at equal budget. Latents may not help here.
- Breaks: VAE errors set a ceiling. Done when each network's job is stated.

### Part E. Reinforcement learning

**5.24 Values and the Bellman equation** · `24-values-and-bellman.md`, `code/grid_lab.py` · 18/01, 18/02
- Open: a greedy agent takes the small reward and misses the large one.
- Cover: state, policy, return, discount, Markov, V, Q, value iteration, contraction, policy iteration in brief.
- Hand: 3x3 grid, corner goal, discount 0.9, whole-sweep updates: neighbours 1, then 0.9; far corner 0.9^3 = 0.729 after sweep 4 (four moves, first reward undiscounted). Corridor A, B, C, goal, stay chance 0.2: (0,0,0.8), (0,0.576,0.944), (0.415,0.783,0.970); limits 0.752, 0.857, 0.976.
- Code: section 4. Lab: vary discount and slip; random, greedy, optimal.
- Breaks: one frame of a moving ball. Done when code agrees with the hand sums.

**5.25 Q-learning and DQN** · `25-q-learning.md`, `code/q_learning_lab.py` · 18/03
- Open: the same grid without the transition table.
- Cover: TD error, off-policy learning, epsilon-greedy, replay, target network, Double DQN.
- Hand: corridor, always forward, no slip, rate 0.5, discount 0.9: (0,0,0.5), (0,0.225,0.75), (0.101,0.45,0.875). Two actions worth 0, estimates +1 or -1: expected maximum 0.5.
- Code: table on `GridWorld`, DQN on CartPole. Lab: table against optimum; DQN with and without each fix, five seeds, separate greedy tests.
- Breaks: a time limit is not terminal: keep the next value. Done when the reader explains what `max` learns.

**5.26 Policy gradients derived** · `26-policy-gradients.md`, `code/pg_lab.py` · 18/04
- Open: rock-paper-scissors punishes every fixed choice.
- Cover: log-derivative trick line by line, why the environment drops out, reward-to-go, proof that a state baseline is unbiased, REINFORCE.
- Hand: two actions at 0.5, rewards 3 and 1: samples 1.5, -0.5, mean 0.5, variance 1; baseline 2: 0.5, 0.5, variance 0.
- Code: exact against sampled gradient, then CartPole. Lab: gradient variance at a fixed policy, then curves with no, mean and learned baseline.
- Breaks: scaling returns per episode hides which one was good. Done when it is derived from a blank page.

**5.27 Actor-critic and PPO** · `27-ppo.md`, `code/ppo_lab.py` · 18/05
- Open: ten steps on one batch; after the first, the data is stale.
- Cover: critic, GAE, ratio, clip and minimum, entropy, approximate KL. The clip is not a hard limit.
- Hand: rewards 1,1,1, values 2,1.5,1, discount 0.9, lambda 0.5: errors 0.35, 0.4, 0; advantages 0.53, 0.4, 0. If only cut off with next value 2, the last error is 1.8. Clip 0.2, (ratio, advantage): (1.5,2) 2.4 flat; (1.1,2) 2.2; (0.5,2) 1.0 active; (1.5,-1) -1.5 active; (0.5,-1) -0.8 flat.
- Code: `compute_gae(rewards, values, next_values, terminated, ended, gamma, lam)` (`terminated` drops the next value, `ended` stops the sum), `ppo_loss(new_logp, old_logp, advantages, clip)`, `train_ppo(make_env, model, total_steps, seed)`; `model(obs)` returns `(logits, value)`. Check with one maintained library.
- Lab: REINFORCE with a value, PPO without clip, PPO; same steps. PPO for LLMs: course 6; GRPO: 7.18.
- Breaks: old log-probabilities recomputed late. Done when all five clip cases are explained by slope.

**5.28 Final project: an agent that sees** · `28-final-project.md`, `code/final_project/` · 18/07, new
- Task: from the 40x40 picture of `GridWorld.render()` alone, reach a goal that moves each episode.
- Data: 22 free cells give 462 start and goal pairs; split into train, validation, closed test.
- Ladder: random; PPO from coordinates; PPO from pixels; the same with an encoder first trained to name agent and goal cells. `value_iteration` gives the ceiling.
- The encoder must flatten; ask why `SmallCNN` would fail.
- Scores: success rate, and steps over shortest path on successes; ranges over pairs and five seeds. Stress: slip 0.1, new colour, moved walls.
- Pass mark: beats random with a clear range, states the gap to the ceiling, shows 10 failures, and says whether seeing or acting failed. Blank report form.

## 6. Mistakes in the old material

- **18/03:** Says the start value of the 4x4 grid is 0.95^6 = 0.735. Six moves discount the reward five times: 0.95^5 = 0.774. *Instead:* Use 5.24's rule.
- **18/03:** `argmax` on an all-zero table always picks "up". *Instead:* Break ties at random.
- **18/05:** `compute_gae` ignores episode ends. *Instead:* Use 5.27's signature.
- **18/07:** Treats the CartPole time limit as a real end; standardises returns in each episode, so the critic learns a moving, meaningless target. *Instead:* Handle both cases as in 5.25 and 5.26.
- **15/04:** Compares a 56-layer with a 34-layer plain net, and blames vanishing gradients. The paper pairs 56 with 20 on CIFAR-10 and 34 with 18 on ImageNet, and argues that vanishing is unlikely with BatchNorm. *Instead:* Quote the paper correctly.
- **15/13:** `noise_image` takes one time, but `train_step` passes a batch; shapes `(B,)` and `(B,C,H,W)` do not broadcast as meant. *Instead:* Reshape to `(B,1,1,1)`.
- **15/08:** Accuracies such as 95% and "about 70%" with no run behind them. *Instead:* Give no scores.
- **13/07:** Penalty lambda w^2 has slope 2 lambda w, but the update uses lambda w. Also treats L2 and weight decay as equal for all optimisers. *Instead:* Use lambda/2, link 5.4.
- **13/07b:** Says He keeps the variance stable. *Instead:* It is the second moment.
- **13/05:** Says cross-entropy pushes classifiers to calibrate. *Instead:* A network can still be overconfident; link course 4.
- **13/08:** Printed losses and "sharp drop at epoch 100". *Instead:* Remove.
- **14/07b:** Says `GradScaler` does nothing by itself for bfloat16. It does not know the dtype. *Instead:* Set `enabled=False` or leave it out.
- **14/04b:** Says most schedulers are per epoch. *Instead:* The unit is a choice; it must match the planned step count.

## 7. Facts to check

"Seen" means the planner opened the page on 2026-12-23.

- (D) Stable PyTorch docs point to 2.16. `torch.cuda.amp` forms are deprecated; use `torch.amp` with a device name (seen): https://docs.pytorch.org/docs/2.16/amp.html
- (D) Autocast on `mps`: the page above does not mention it. Test availability in code: MPS notes
- (D) `torch.compile` modes and `mps` support; `torch.load` default for `weights_only`: same site
- (D, F, I) Fashion-MNIST: 60,000 train, 10,000 test, 28x28, 10 classes, MIT licence (seen): https://github.com/zalandoresearch/fashion-mnist
- (E, H) Oxford-IIIT Pet: 37 breeds, about 200 images each, trimaps, CC BY-SA 4.0; image owners keep copyright (seen): https://www.robots.ox.ac.uk/~vgg/data/pets/
- (H) Trimap numbers: which value is pet, background, border; official split sizes: `torchvision` dataset docs and the data's README
- (E, G) `torchvision` has Faster R-CNN, RetinaNet, FCOS, SSD, SSDlite; weights may carry the terms of their training data (seen): https://docs.pytorch.org/vision/stable/models.html
- (F) Residual paper: 20 against 56 and 18 against 34 layers; vanishing gradients called "unlikely" as the cause (seen): https://arxiv.org/abs/1512.03385
- (G) COCO rule: 101 recall points, thresholds 0.50 to 0.95: https://cocodataset.org/#detection-eval
- (H) Latest SAM version and licence: Meta's official repository
- (I) Licence and name of any `diffusers` model used: its model card
- (J, K) CartPole-v1: +1 per step, ends beyond 12 degrees or 2.4 units, cut at 500 steps (seen): https://gymnasium.farama.org/environments/classic_control/cart_pole/
- (J, K) Gymnasium `reset`, `step`, and automatic reset in vector environments (changed between versions): https://gymnasium.farama.org/
- (K) PPO library still maintained: its repository
