<p align="center">
  <img width="100%" src="images/banner.svg" alt="Computer Vision: CNNs to the Frontier cover">
</p>

<h1 align="center">Computer Vision: CNNs to the Frontier</h1>

<p align="center">How machines see, end to end: pixels, convolutions, and vision transformers, then the modern frontier, adversarial examples, video, self-supervised learning, VAEs and GANs, diffusion models, 3D vision, CLIP and vision-language, and training at scale.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-15-14b8a6?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-16-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [Images as Tensors](01-images-as-tensors.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | Machine Learning |
| Time | About 26 hours, self-paced |
| Level | Beginner to Advanced |

## About the course

How machines see, end to end: pixels, convolutions, and vision transformers, then the modern frontier, adversarial examples, video, self-supervised learning, VAEs and GANs, diffusion models, 3D vision, CLIP and vision-language, and training at scale.

## Who should join

- Software engineers moving into ML
- Data analysts who want to build models
- Anyone who wants to understand ML end to end

## Prerequisites

It helps to finish these courses first:

- [13. Deep Learning & Neural Nets](../13-deep-learning-foundations/)
- [14. PyTorch Essentials](../14-pytorch-essentials/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Explain why CNNs beat MLPs on images and read any conv stack's shapes and receptive fields
- Build, train, and evaluate a CNN in PyTorch, then transfer-learn from a pretrained backbone
- Understand detection, segmentation, ViTs, video models, and self-supervised backbones like DINOv2
- Explain how VAEs, GANs, and diffusion models generate images, and how to evaluate them
- Reason about 3D vision (NeRF, Gaussian splatting), CLIP, and scale, and bridge into the VLM course

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 15.1 [Images as Tensors](01-images-as-tensors.md) - Before a neural network can learn anything about a photo, the photo has to become numbers.
- 15.2 [The Convolution Operation](02-the-convolution-operation.md) - The last lesson ended with a promise: instead of connecting every pixel to every neuron, we'll use a small, reusable filter that slides across the image.
- 15.3 [Building a CNN](03-building-a-cnn.md) - We now have the one operation that matters, convolution, and we know why it beats a dense layer on images.
- 15.4 [Classic Architectures](04-classic-architectures.md) - You now know how to stack conv, activation, and pooling into a working CNN.
- 15.5 [Training and Transfer Learning](05-training-and-transfer-learning.md) - Knowing how a CNN is built is one thing; getting one to actually reach good accuracy on your data is another.
- 15.6 [Detection and Segmentation](06-detection-and-segmentation.md) - Everything so far has answered one question about an image: *what is this?*, a single label for the whole picture.
- 15.7 [Vision Transformers](07-vision-transformers.md) - For most of this course, "computer vision" has meant convolutions.
- 15.8 [Project: Build an Image Classifier](08-project-image-classifier.md) - You now have every piece: images as tensors, convolutions, CNN architectures, transfer learning, and an awareness of detection, segmentation, and transformers.
- 15.9 [Visualizing and Attacking CNNs](09-visualizing-and-attacking-cnns.md) - By now you can build a CNN, train it, transfer a pretrained backbone to a new task, and read the outputs of detectors and segmenters.
- 15.10 [Video Understanding](10-video-understanding.md) - Every model so far has taken a single still image: a tensor of shape (N, C, H, W), as you learned back in the tensors lesson.
- 15.11 [Self-Supervised Learning](11-self-supervised-learning.md) - Every model you have built so far leaned on labels.
- 15.12 [Generative Models: VAEs and GANs](12-generative-models-vae-gan.md) - The previous module trained networks to *understand* images without labels, to compress a photo into features that capture what is in it.
- 15.13 [Diffusion Models](13-diffusion-models.md) - The previous module left you with two flawed champions.
- 15.14 [3D Vision](14-3d-vision.md) - Everything so far has lived on the flat image plane, a grid of pixels, (C, H, W), exactly as the first module set up.
- 15.15 [Vision and Language](15-vision-and-language.md) - For fifteen modules you have treated an image as a self-contained object: pixels in, a label or a box or a mask out.
- 15.16 [Scale and Frontier](16-scale-and-frontier.md) - The previous module ended on an uncomfortable fact: CLIP, the diffusion models of module 13, the DINOv2 backbones of module 11, none of them exist without training at...

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../14-pytorch-essentials/">← PyTorch Essentials</a> · <a href="../README.md">All courses</a> · <a href="../16-time-series-forecasting/">Time Series &amp; Forecasting →</a></p>
