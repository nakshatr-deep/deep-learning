# Deep Learning Notes

Personal study notes on deep learning fundamentals—breaking down how neural networks and automatic differentiation actually work under the hood.

---

## Contents

- [How `micrograd` Works (`karpathy/micrograd`)](#how-micrograd-works-karpathymicrograd)
  - [Overview of the Training Loop](#overview-of-the-training-loop)
  - [1. Initialization (Before the Loop Starts)](#1-initialization-before-the-loop-starts)
  - [2. Forward Pass (Building the Graph in RAM)](#2-forward-pass-building-the-graph-in-ram)
  - [3. Zeroing Gradients (`zero_grad()`)](#3-zeroing-gradients-zero_grad)
  - [4. Backward Pass (`loss.backward()`)](#4-backward-pass-lossbackward)
  - [5. Parameter Update & Memory Cleanup](#5-parameter-update--memory-cleanup)
- [Original Notes](#original-notes)

---

## How `micrograd` Works (`karpathy/micrograd`)

Reading PyTorch's full codebase directly is overwhelming when you are trying to understand the core mechanics of deep learning. Andrej Karpathy's [`micrograd`](https://github.com/karpathy/micrograd) strips autograd and neural networks down to their bare essentials so you can trace every step in memory.

### Overview of the Training Loop

```mermaid
flowchart LR
    A["1. Initialization\nAllocate weights & biases"] --> B["2. Forward Pass\nBuild graph in RAM"]
    B --> C["3. Zero Gradients\nReset .grad = 0.0"]
    C --> D["4. Backward Pass\nTopological sort & backprop"]
    D --> E["5. Update & Cleanup\nNudge weights, GC frees graph"]
    E --> B
```

---

### 1. Initialization (Before the Loop Starts)

Before training begins, Python allocates a small list of `Value` objects in memory for the network's weights and biases (for example, `41` `Value` objects in the MLP from the `micrograd` walkthrough).

Each `Value` object starts with:
- `.data`: a random float between `-1` and `1`
- `.grad`: `0.0`

---

### 2. Forward Pass (Building the Graph in RAM)

Python passes your input numbers through the layers of the network.

- Every time an operation (`+`, `*`, or `tanh`) runs, Python creates a **brand-new temporary `Value` object** in RAM.
- Each new `Value` stores pointers (`_prev`) back to the `Value` objects that created it.
- By the time the final `loss` is computed, RAM holds a connected web (computation graph) of hundreds or thousands of linked `Value` objects all funneling into one final `loss` object.

---

### 3. Zeroing Gradients (`zero_grad()`)

Before running backpropagation for the current step, Python loops over the `41` parameter `Value` objects and resets their gradients:

```python
p.grad = 0.0
```

This ensures leftover gradient values from the previous iteration do not accumulate and corrupt the new step.

---

### 4. Backward Pass (`loss.backward()`)

`micrograd` computes gradients across the entire computation graph in four quick steps:

1. **Topological Sort:** Runs a Depth-First Search (DFS) starting from `loss` to order every `Value` node in the graph from inputs to output.
2. **Seed Output Gradient:** Sets `loss.grad = 1.0`.
3. **Reverse Traversal:** Walks the sorted node list in reverse, calling each node's saved `_backward()` function.
4. **Chain Rule Accumulation:** Each `_backward()` multiplies the incoming `.grad` by its local derivative and adds (`+=`) the result to its parent nodes' `.grad`.

Within a few milliseconds, all `41` weight and bias `Value` objects have their `.grad` populated.

---

### 5. Parameter Update & Memory Cleanup

Python loops over the `41` parameters and nudges each weight slightly in the opposite direction of its gradient:

```python
p.data -= 0.05 * p.grad
```

When the training loop restarts and the `loss` variable is overwritten:
- Python's garbage collector deletes the entire temporary computation graph from RAM.
- Only the `41` updated parameter `Value` objects remain.
- A fresh computation graph is built for the next training step.

---

## Original Notes

Raw notes are kept in [`notes/deep learning.txt`](notes/deep%20learning.txt).
