<p align="center">
  <img width="100%" src="images/banner.svg" alt="PyTorch Essentials cover">
</p>

<h1 align="center">PyTorch Essentials</h1>

<p align="center">The framework the deep courses assume: tensors, autograd, modules, and a real training loop.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-14-ee4c2c?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-10-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [Tensors](01-tensors.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | Machine Learning |
| Time | About 10 hours, self-paced |
| Level | Beginner to Intermediate |

## About the course

The framework the deep courses assume: tensors, autograd, modules, and a real training loop.

## Who should join

- Software engineers moving into ML
- Data analysts who want to build models
- Anyone who wants to understand ML end to end

## Prerequisites

None. This course starts from the basics.

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 14.1 [Tensors](01-tensors.md) - Tensors are the core data structure in PyTorch.
- 14.1b [Broadcasting and Shape Debugging](01b-broadcasting-and-shapes.md) - Lesson 01 covered how to reshape a tensor.
- 14.2 [Autograd](02-autograd.md) - Training a neural network means adjusting its parameters to reduce a loss, and doing that requires gradients: how much the loss changes when each parameter changes.
- 14.3 [nn.Module and Layers](03-nn-module-and-layers.md) - You could build a neural network purely out of raw tensors and manual matrix multiplications, but you would spend all your time tracking parameters by hand.
- 14.4 [Datasets and DataLoaders](04-datasets-and-dataloaders.md) - Real training data rarely fits neatly into a single tensor you can pass to a model.
- 14.4b [Real Datasets, Schedulers, and Safe Loading](04b-real-datasets-and-schedulers.md) - Lesson 04 built datasets out of tensors you generated yourself.
- 14.5 [The Training Loop](05-training-loop.md) - This is the lesson everything has been building toward.
- 14.6 [Saving and Loading](06-saving-and-loading.md) - Training a model can take minutes or days.
- 14.7 [Devices and GPUs](07-devices-and-gpus.md) - Everything so far has run on the CPU.
- 14.7b [torch.compile and Mixed Precision](07b-compile-and-mixed-precision.md) - The previous lesson got your model onto a GPU.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../13-deep-learning-foundations/">← Deep Learning &amp; Neural Nets</a> · <a href="../README.md">All courses</a> · <a href="../15-computer-vision/">Computer Vision: CNNs to the Frontier →</a></p>
