# Homework: Module 07, Calculus & Gradients

One block per lesson. Read the lesson first, then do the task.

## 01. Functions and Limits

Lesson: [01-functions-and-limits.md](01-functions-and-limits.md)

Consider the function `f(x) = (x - 4)^2`.

1. Build a small table of outputs for `x = 2, 3, 4, 5, 6`. Where is the lowest output, and at what `x`?
2. Sketch the curve. Is it a valley or a hill? Where is the bottom?
3. Estimate the limit of `f(x)` as `x` approaches `3` by trying `x = 2.9, 2.99, 3.01, 3.1`. What value do the outputs close in on?

If you found the bottom sits at `x = 4`, you've just found the answer that a model training on this error function would eventually settle at.

## 02. Derivatives

Lesson: [02-derivatives.md](02-derivatives.md)

For `f(x) = 3x^2 + 2x`:

1. Use the rules to find `f'(x)`.
2. Evaluate `f'(x)` at `x = 0` and `x = 2`. Which point is steeper?
3. Check your answer at `x = 2` with a numeric derivative: compute `(f(2 + h) - f(2)) / h` for `h = 0.001` and confirm it's close to your rule-based answer.

## 03. The Chain Rule

Lesson: [03-chain-rule.md](03-chain-rule.md)

Find the derivative of each, then check one with a numeric derivative:

1. `f(x) = (2x + 5)^2`
2. `f(x) = (x^2 + x)^4`
3. For `f(x) = (2x + 5)^2`, compute the numeric derivative at `x = 1` using `h = 0.001` and confirm it matches your rule-based answer of `2(2x + 5) · 2 = 4(2x + 5)`.

## 04. Partial Derivatives and Gradients

Lesson: [04-partials-and-gradients.md](04-partials-and-gradients.md)

For `f(x, y) = x^2 + 4y^2`:

1. Find `∂f/∂x` and `∂f/∂y` by hand.
2. Write the gradient `∇f` as a vector, then evaluate it at `(2, 1)`.
3. Which direction is steeper at that point — `x` or `y`? Confirm with a numeric check by nudging each input by `h = 0.001`.
4. The bowl's lowest point is `(0, 0)`. What is the gradient there, and why does that value make sense for a minimum?

## 05. Gradient Descent

Lesson: [05-gradient-descent.md](05-gradient-descent.md)

Use the error function `f(x) = (x - 4)^2` from above.

1. Run the gradient-descent loop with `lr = 0.1` and print `x` every 5 steps. Watch it approach `4`.
2. Change `lr` to `1.1`. What happens to `x`? Explain why in terms of overshooting.
3. Change the starting point to `x = 10`. Does it still reach `4`? From which direction does it approach this time, and what sign does the slope have along the way?
4. Bonus: modify the loop to also print `f(x)` each step and confirm the error shrinks toward `0`.

## 06. Backpropagation, Intuitively

Lesson: [06-backprop-intuition.md](06-backprop-intuition.md)

Use the toy network `a = 3x`, `b = a - 2`, `error = b^2`, with input `x = 4`.

1. Do the forward pass by hand: find `a`, `b`, and `error`.
2. Write the three local rates: `d(error)/db`, `db/da`, `da/dx`.
3. Multiply them backward to get `d(error)/dx`.
4. Check your answer with a numeric derivative: compute the error at `x = 4` and at `x = 4.001`, then take `(error_new - error_old) / 0.001`. Does it match your backprop result?

## 06b. Derivatives for ML and Matrix Gradients

Lesson: [06b-derivatives-for-ml-and-matrix-gradients.md](06b-derivatives-for-ml-and-matrix-gradients.md)

1. Use the chain rule to find `d/dx e^(-2x)` and `d/dx ln(5x)`. (Answers: `-2·e^(-2x)` and `1/x`.)
2. Compute `σ(x)·(1-σ(x))` at `x = 0`, `x = 3`, and `x = -3`. Which is largest? What does the pattern tell you about where sigmoid learns fastest?
3. A linear layer has input `x` of length 4 and output `y` of length 2. What shape is `W`? What shape must `dL/dW` be, and why?
4. Adapt the numpy snippet above to check the derivative of `ln(x)` at `x = 2`: compare `1/x` against the two-sided numerical estimate. Do they match?
