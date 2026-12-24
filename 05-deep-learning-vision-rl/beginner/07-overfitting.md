# 5.7 Overfitting and What to Do

A network can learn its training images by heart and still know nothing. This lesson is about noticing that, and about the tools against it: more data, a smaller network, weight decay, dropout and early stopping. We work out what each one does to the weights. Then we plan an experiment that asks an uncomfortable question: do the clever tools come close to simply having more data?

By the end you will be able to:

- tell overfitting from underfitting with two curves
- explain weight decay and early stopping with the same small formula
- write dropout, and say what changes between training and use
- choose a remedy, and test whether it helped

**You need:** lesson [5.4](04-many-classes.md) (a network for many classes) and lesson [5.6](06-training-loop.md) (the training loop). Splits come from lesson 4.3 (Splits and leakage). **Time:** about 3 hours with the lab.

The lab trains with **AdamW**. That is Adam from lesson [2.21](../../02-maths-for-ml/intermediate/21-momentum-and-adam.md) with one addition: in each step it also makes every weight a little smaller. Section 4 shows what that does. Why the two parts are kept apart is the subject of lesson [5.15](../intermediate/15-optimisers.md).

The code is [`code/overfitting_lab.py`](../code/overfitting_lab.py). Its data loader, `fashion_loaders`, is the one from lesson 5.6.

## 1. The problem: a network can memorise noise

Take a set of photos and throw away the labels. Give each photo a new label at random. Now no rule connects the picture to its label, so on new photos nobody can beat guessing.

[Zhang et al.](https://arxiv.org/abs/1611.03530) did this with CIFAR-10, which has 50,000 training images in ten classes. One of their networks had a single hidden layer of 512 units and about 1.2 million parameters. Their Table 1 reports (read on 2026-12-23):

| Training labels | Training accuracy | Test accuracy |
|---|---|---|
| Real | 100.0% | 50.51% |
| Random | 99.34% | 10.61% |

With random labels, the network got nearly every training image "right". It had stored 50,000 meaningless answers. On the test images it scored about one in ten, which is guessing.

Two lessons:

1. **A low training loss proves nothing about new data.** The network had it in both rows.
2. **Size alone does not decide the result.** The same network, with the same ability to memorise, did learn something useful from the real labels.

**Overfitting** means that the network does much better on its training data than on new data, because it learned details that only hold for the training examples. The difference between the two scores is called the **gap**. The opposite is **underfitting**: the network is bad on both, because it has not captured the pattern.

## 2. Read the two curves first

After every epoch (one pass over the training data), record the loss on the training set and on the validation set. They tell you which problem you have:

| Training loss | Validation loss | What it means | What to try |
|---|---|---|---|
| High | High, close to training | Underfitting | Larger network, longer training, better rate, *less* regularisation |
| Low | Much higher, or rising | Overfitting | The tools in this lesson |
| Low | Low, close to training | Fine | Stop here |
| Higher than validation | Low | Often dropout or augmentation, which make only the training side harder. Sometimes a leak | Measure training loss again with dropout off, then check the split |

"High" needs something to compare with. Use the loss of a simple model, or the score a person gets.

### When loss and accuracy disagree

Sometimes the validation loss climbs while the validation accuracy stays flat, or even improves. Take one image that the network gets wrong. Early on, it gives the true class a probability of 0.30. The loss is $-\ln 0.30 = 1.20$. Later it becomes more sure of itself, and gives the true class 0.01. The loss is now $-\ln 0.01 = 4.61$. The answer was wrong before and is wrong now, so accuracy did not move.

So a rising loss with flat accuracy usually means that the network is **becoming overconfident on its mistakes**. If you only use the top answer, this may not matter. If anybody uses the probabilities, it does. Decide which score matters to your user, and watch that one. Lesson 4.12 (Can you trust the probability?) shows how to repair probabilities afterwards.

## 3. More data, and a smaller network

### More data

More examples attack the cause. A detail that holds by chance in 1,000 images is unlikely to hold in 4,000.

But labels cost money, so ask first whether more of them would help. You can test this with the data you already have. Train on a quarter of it, on half, and on all of it, and score each on the same validation set. If the score is still climbing clearly from half to all, more data will probably continue to help. If it is flat, new examples *of the same kind* will not. Look at the errors instead: perhaps the labels are poor, or one kind of image is missing.

If you cannot collect images, you can change the ones you have: shift, flip or crop them in ways that do not change the label. This is **augmentation**. You can also start from a network trained on a much larger dataset. Both are in lesson 5.10, and with few images they are worth trying before the next three sections.

### A smaller network

Our lab uses two hidden layers of 512 units on images of 784 pixels. Count the parameters:

- first layer: $784 \times 512 + 512 = 401{,}920$
- second layer: $512 \times 512 + 512 = 262{,}656$
- output: $512 \times 10 + 10 = 5{,}130$

That makes 669,706 parameters for 1,000 images, or about 670 per image. With 32 units per layer it would be 26,506.

A smaller network has less room for details. It also has less room for the pattern, so push too far and you underfit. And the relation is not simple. [Nakkiran et al.](https://arxiv.org/abs/1912.02292) showed cases of **double descent**: as a network grows, its test error first falls, then rises, and then falls again. So do not assume that a smaller network overfits less. Treat width as one more setting, and choose it on validation data.

## 4. Weight decay: small unless the data insists

Weight decay adds a price for large weights:

$$
\text{total loss} = \text{data loss} + \frac{\lambda}{2}\sum_i w_i^2
$$

The slope of the extra term is $\lambda w$, so each step pulls every weight towards zero. The data has to pull back, or the weight disappears.

One weight is enough to see what this does. Suppose the data loss near its minimum is $\frac{h}{2}(w - w^*)^2$. Here $w^*$ is the value the training data wants, and $h$ is the curvature: how strongly the data cares. Set the slope of the total to zero:

$$
h(w - w^*) + \lambda w = 0 \quad\Longrightarrow\quad w = \frac{h}{h + \lambda}\,w^*
$$

With $\lambda = 1$:

| How much the data cares, $h$ | Share of $w^*$ that is left |
|---|---|
| 10 | 0.909 |
| 1 | 0.500 |
| 0.1 | 0.091 |

**Weight decay does not shrink everything equally.** A direction that matters to many examples has a large $h$ and is hardly touched. A direction that changes the training loss only a little has a small $h$ and is nearly removed. Memorised details often live in such weak directions, because each of them helps only a few images. That is the hope behind weight decay. It is not a guarantee: a weak direction can also hold a rare but real pattern.

Some practical points:

- Decay the weight matrices, not the biases. With Adam, use AdamW, for the reasons in [lesson 5.15](../intermediate/15-optimisers.md).
- The effect depends on $\lambda$ times the sum of all learning rates. Our lab makes 1,000 updates at a rate of 0.001, so that sum is 1. PyTorch's default of $\lambda = 0.01$ would leave $e^{-0.01} = 0.99$ of a weight that the data does not care about. That is almost no regularisation. This is why the lab tries 0.3, 1 and 3, which would leave 0.74, 0.37 and 0.05.

## 5. Early stopping: do not finish the job

Training starts with small weights and moves towards what the training data wants. **Early stopping** ends the trip before it is over: watch the validation loss, and keep the weights from the epoch where it was lowest.

### Why it works like weight decay

Use the same single weight. Start at 0 and take steps of size $\eta$. Each step closes a share $\eta h$ of the distance to $w^*$, so after $t$ steps

$$
w_t = \left(1 - (1 - \eta h)^t\right) w^*
$$

Take $\eta = 0.1$ and $t = 10$, and put the result next to weight decay with $\lambda = 1$:

| $h$ | Stopped after 10 steps | Weight decay, $\lambda = 1$ |
|---|---|---|
| 10 | 1.000 | 0.909 |
| 1 | 0.651 | 0.500 |
| 0.1 | 0.096 | 0.091 |

Check one: $1 - 0.99^{10} = 0.096$. The two columns tell the same story. What the data cares about is learned first, and what it cares little about has barely moved when we stop. A useful rule for this simple case is $\lambda \approx 1/(\eta t)$, and here $1/(0.1 \times 10) = 1$. **Training longer is like using less weight decay.**

So do not expect much from adding both. They do similar work.

### Patience

The validation loss is noisy, so one bad epoch is no reason to stop. We allow a number of epochs without a new best, called the **patience**. With patience 3:

| Epoch | Validation loss | Best so far | Epochs since best |
|---|---|---|---|
| 1 | 0.60 | 0.60 (epoch 1) | 0 |
| 2 | 0.50 | 0.50 (epoch 2) | 0 |
| 3 | 0.45 | 0.45 (epoch 3) | 0 |
| 4 | 0.47 | 0.45 (epoch 3) | 1 |
| 5 | 0.46 | 0.45 (epoch 3) | 2 |
| 6 | 0.48 | 0.45 (epoch 3) | 3, stop |

We stop after epoch 6 and go back to the weights of **epoch 3**. Epoch 5 beat epoch 4 but not the best, so the count went on.

```python
class EarlyStopping:
    def __init__(self, patience):
        self.patience = patience
        self.best_loss, self.best_epoch, self.epoch = float("inf"), 0, 0
        self.best_state = None

    def update(self, val_loss, model=None):
        self.epoch += 1
        if val_loss < self.best_loss:
            self.best_loss, self.best_epoch = val_loss, self.epoch
            if model is not None:
                self.best_state = copy.deepcopy(model.state_dict())
        return self.epoch - self.best_epoch >= self.patience
```

The `deepcopy` matters. `state_dict()` hands out references to the live weights. Without a copy, your "best" weights keep changing, and you restore the last epoch without knowing it.

Two costs. First, you need validation data that you do not train on. Second, 0.45 is now the *lowest of six noisy numbers*, so it is a little too good. Report the score on a test set that played no part in stopping.

## 6. Dropout: never rely on one unit

**Dropout** switches off hidden units at random during training. Each unit is kept with probability $k$, and a new random mask is drawn for every example at every step. When the network is used, all units are on.

That creates a mismatch. With $k = 0.5$, the next layer gets about half its usual input in training, and suddenly all of it in use. The fix is to divide the kept values by $k$ while training:

$$
\tilde h_i = \frac{m_i\,h_i}{k} \qquad m_i = 1 \text{ with probability } k,\ \text{else } 0
$$

The average of $\tilde h_i$ is $k \cdot h_i / k + (1-k) \cdot 0 = h_i$, so the next layer sees the right size on average. This version is called **inverted dropout**, and nothing special is needed at test time.

**By hand.** Values $(4, 6, 2, 8)$, $k = 0.5$, mask $(1, 0, 1, 0)$. The kept values double: $(8, 0, 4, 0)$. The sum was 20 and is now 12. On another draw it might be 28. Only the average over many masks is 20.

![Dropout in training and in use](../images/dropout-train-and-use.svg)

### What it does to the weights (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

For a single linear unit we can work it out. The output is $\sum_i w_i x_i m_i / k$. Its average is the normal output $\hat y$. The variance of $m_i/k$ is $k(1-k)/k^2 = (1-k)/k$. The average squared error is the squared error of the average plus the variance:

$$
E\left[(y - \text{output})^2\right] = (y - \hat y)^2 + \frac{1-k}{k}\sum_i w_i^2\,x_i^2
$$

So here dropout *is* a penalty on squared weights, scaled by the size of each input. See what it prefers. Two inputs are both 1, the target is 1, and $k = 0.5$. Compare two solutions that are both perfect without dropout:

- **Rely on one input**, weights $(1, 0)$: the output is 2 or 0, each half of the time. The error is always 1.
- **Share the work**, weights $(0.5, 0.5)$: the output is 2, 1, 1 or 0. The average squared error is $(1 + 0 + 0 + 1)/4 = 0.5$.

Sharing wins. This is the usual explanation made exact: dropout stops the network from depending on one particular unit. A deep network has no such neat formula, but the idea carries over.

### Build it

```python
class Dropout(nn.Module):
    def __init__(self, drop):
        super().__init__()
        self.drop = drop

    def forward(self, x):
        if not self.training or self.drop == 0:
            return x
        keep = 1 - self.drop
        mask = torch.rand_like(x) < keep
        return x * mask / keep
```

`nn.Module` gives us `self.training`. Calling `model.train()` sets it to true, and `model.eval()` sets it to false.

At work you use [`nn.Dropout(p)`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Dropout.html). **There, `p` is the share that is dropped**, not the share that is kept (checked 2026-12-23). Some papers and older code give the keep share. At 0.5 the mix-up is invisible. But if you want to drop 10% and pass the keep share, 0.9, you throw away 90% of the layer.

Dropout goes after the activation of a hidden layer, never on the final class scores. It adds noise to the gradient, so training often needs more steps.

> Run it yourself: `python code/overfitting_lab.py --check`

This checks every hand sum in the lesson, and compares our dropout with PyTorch's. It needs no data.

## 7. The lab: remedies against more data

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) has 60,000 training and 10,000 test images of clothing in ten classes. We pretend that we own only 1,000 training images, and train the 669,706-parameter network for 100 epochs in six ways:

| Version | Settings tried |
|---|---|
| Nothing | none |
| Weight decay | 0.3, 1, 3 |
| Dropout after both hidden layers | 0.2, 0.4, 0.6 |
| Early stopping | patience 3, 10, 20 |
| Smaller network | 32, 64, 128 units per layer |
| Four times the data | none, just 4,000 images |

**How it stays honest:**

- Every remedy gets three settings and the same three tuning seeds. The best mean validation accuracy wins.
- The winners run on ten *new* seeds. A seed picks the training images, the starting weights and the batch order. All versions share these for a given seed, except that a smaller network must have its own starting weights. The 4,000 images contain the 1,000.
- The test images are scored only in this last step.
- The comparison is **paired**. We take the gain over "nothing" seed by seed, and give a 95% range for its mean, as in [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md).
- Training loss is measured again at the end with dropout off, so that all versions are comparable.

One choice favours the larger data set. It also gets four times as many updates, because all versions see each image 100 times.

> Run it yourself: `python code/overfitting_lab.py`

Start with `--quick`, which only shows that it works. The full comparison trains 96 networks. Then read it like this:

1. **The "nothing" row.** Compare training loss with test loss. If the training loss is not close to zero, there is little overfitting to repair, and the rest of the table means little.
2. **Each gain with its range.** A range completely above zero means that the remedy helped here. A range that contains zero means you cannot tell. A range below zero means it did harm.
3. **Loss next to accuracy.** A remedy can lower the test loss and leave accuracy where it was. Then it repaired overconfidence, not the answers (section 2).
4. **Each remedy against the data row.** Divide the gain of a remedy by the gain of four times the data. That share tells you how much of the value of 3,000 new labels you got for free. If it is small, spend your next week on labels.

In the paper from section 1, weight decay moved the test accuracy of that 512-unit network from 50.51% to 50.39%. For a convolutional network, Inception, random cropping moved it from 85.75% to 89.31%. So test a penalty before you trust it.

To see the memorising, shuffle the 1,000 training labels and train the same network. Compare its accuracy on the shuffled labels, and on the test images, with 10%.

> Run it yourself: `python code/overfitting_lab.py --random-labels`

## 8. Where it breaks

**Regularising a model that underfits.** The validation score is poor, so somebody adds dropout and decay. But the training score was poor as well. Every tool in sections 4 to 6 makes fitting *harder*, so both scores usually get worse. If the network cannot fit the training data, take regularisation away.

**Forgetting `model.eval()`.** Dropout stays on, so the same image gets a different answer each time. The score drops and nothing crashes. Test it: run one batch twice. The outputs must be identical.

**Validation data that is not new.** If near-copies of the training images are in the validation set, memorising looks like learning. The gap is small, and the model fails in use. Fix the split first.

**Tuning too much on too little.** Trying 50 combinations on 1,000 validation images means picking the luckiest. With an accuracy near 0.8, one score on 1,000 images has a standard error of $\sqrt{0.8 \times 0.2 / 1000} = 0.013$. Differences of a point are mostly noise.

**New data of another kind.** All of this protects you on data that looks like your training data. If the photos in use are darker, a small gap promises nothing.

### Which one first?

1. Check the split, and read both curves.
2. If it overfits, ask whether you can get more data, use augmentation, or start from a pretrained network.
3. Keep the best epoch. You already compute the validation loss, so this is nearly free.
4. Then try weight decay, and then dropout in large fully connected layers. Change one thing at a time, and keep it only if the range says so.

## Exercises

**1. By hand.** Values $(3, 5, 10)$, drop share 0.2, mask $(1, 1, 0)$. What comes out in training, and what in use? (Answer: divide by 0.8, so $(3.75, 6.25, 0)$ in training. In use $(3, 5, 10)$.)

**2. Patience.** The validation losses are 0.9, 0.7, 0.72, 0.71, 0.65, 0.66, 0.67. When does patience 2 stop, and which epoch does it keep? And patience 3? (Answer: patience 2 stops after epoch 4 and keeps epoch 2, so it misses the better epoch 5. Patience 3 is still running after epoch 7, with epoch 5 as its best.)

**3. How much is left?** A weight has $h = 0.5$ and $w^* = 4$. Where does it settle with $\lambda = 1.5$? Which number of steps at $\eta = 0.01$ gives roughly the same strength of regularisation? (Answer: $0.5/2 \times 4 = 1$. From $\lambda \approx 1/(\eta t)$, $t \approx 1/(0.01 \times 1.5) = 67$ steps.)

**4. Read the curves.** Model A has training loss 0.02 and validation loss 0.80. Model B has 0.75 and 0.78. The simple baseline has a validation loss of 0.60. What do you do with each? (Answer: A overfits, so try data, augmentation or a remedy. B underfits: it is worse than the baseline even on its own training data. Look for a bug or a bad learning rate.)

**5. Harder.** Add a version that uses weight decay *and* dropout, with nine combinations. Is it fair to compare it with remedies that had three tries each? Change the lab so that it is. (Answer: no, nine tries give luck more chances. Give every version nine settings, or pick three combinations in advance.)

## Check yourself

<details>
<summary>A network reaches 100% training accuracy. Is it overfitting?</summary>

You cannot tell from that number. Compare it with validation data. In section 1, one network with near-perfect training accuracy was useful on new images, and one was guessing.
</details>

<details>
<summary>Why does weight decay remove some directions and spare others?</summary>

A weight keeps the share h / (h + λ) of the value the data wants. If the training loss depends strongly on it, h is large and little is lost. If the loss hardly changes, h is small and the penalty wins.
</details>

<details>
<summary>Why divide by the keep share in dropout?</summary>

So that the average input of the next layer is the same in training and in use. Without it, the next layer would suddenly get larger inputs when all units are switched on.
</details>

<details>
<summary>Your validation loss is lower than your training loss. Is something wrong?</summary>

Often not. With dropout or augmentation, the training loss is measured on a harder task. Measure it again in eval mode on plain images. If validation is still clearly better, check the split for leaks or for an easier validation set.
</details>

## Summary

- A network can memorise random labels, so training loss alone proves nothing. Watch two curves.
- More data attacks the cause. Test on a part of your data whether more would help.
- Weight decay and early stopping both keep what the data cares about strongly, and hold back the rest.
- Dropout makes units share the work. It is on in training, off in use, and `p` is the share dropped.
- Every remedy makes fitting harder. Use one only when the network overfits, and keep it only when a paired range says it helped.

**Next: [5.8 Convolution by Hand](08-convolution.md).** So far every picture was flattened into one long row of numbers. We stop doing that, and slide a small grid of weights over the picture.

## Further reading

- Zhang et al., [*Understanding deep learning requires rethinking generalization*](https://arxiv.org/abs/1611.03530) (2016). The random label experiment.
- Srivastava et al., [*Dropout: A Simple Way to Prevent Neural Networks from Overfitting*](https://jmlr.org/papers/v15/srivastava14a.html) (2014).
- Nakkiran et al., [*Deep Double Descent*](https://arxiv.org/abs/1912.02292) (2019). When bigger is worse, and then better again.
