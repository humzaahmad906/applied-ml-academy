# Homework: Module 15, Computer Vision: CNNs to the Frontier

One block per lesson. Read the lesson first, then do the task.

## 01. Images as Tensors

Lesson: [01-images-as-tensors.md](01-images-as-tensors.md)

Load any image with PIL (`from PIL import Image`), convert it to a NumPy array, and print its shape and dtype. Then turn it into a normalized PyTorch tensor of shape `(1, 3, H, W)` — channels-first, scaled to `[0, 1]`, with a batch dimension of 1. Finally, compute how many weights a single dense layer of 512 units would need if you flattened this image and fed it to an MLP. Compare that number to the ~5×5×3×64 ≈ 4,800 weights a small convolutional filter bank uses, and write one sentence on why that gap matters.

## 02. The Convolution Operation

Lesson: [02-the-convolution-operation.md](02-the-convolution-operation.md)

Take a grayscale image and apply three hand-built 3×3 kernels with the `convolve2d` function above: a horizontal-edge detector, its transpose (a vertical-edge detector), and a 3×3 box blur (all values 1/9). Print the shape of each feature map and describe what each one emphasizes. Then create an `nn.Conv2d(1, 8, kernel_size=3, padding=1)`, pass a `(1, 1, 28, 28)` tensor through it, and confirm the output shape is `(1, 8, 28, 28)` — explaining where the 8 and the preserved 28×28 come from.

## 03. Building a CNN

Lesson: [03-building-a-cnn.md](03-building-a-cnn.md)

Build the `SmallCNN` above and, after each layer in `self.features`, print the tensor shape (add temporary prints inside `forward`, or run the layers one at a time). Confirm the channels-up / spatial-down pattern with your own eyes. Then change the first conv to `out_channels=16` and the second to `out_channels=32`, fix the `nn.Linear` input size accordingly, and verify the model still produces a `(N, 10)` output. Finally, reason on paper: after two 3×3 convs (no pooling), how many input pixels does one output neuron depend on?

## 04. Classic Architectures

Lesson: [04-classic-architectures.md](04-classic-architectures.md)

Load a pretrained ResNet-18 with `torchvision.models.resnet18(weights="DEFAULT")` and print it. Find the residual blocks and count the layers. Then contrast: instantiate `torchvision.models.vgg16` and compare the two models' parameter counts with `sum(p.numel() for p in m.parameters())`. Which is deeper, and which has more parameters? Write one sentence explaining why the deeper network can have *fewer* parameters than the shallower one.

## 05. Training and Transfer Learning

Lesson: [05-training-and-transfer-learning.md](05-training-and-transfer-learning.md)

Fine-tune a pretrained model on CIFAR-10 (or any small image dataset). Load `resnet18(weights="DEFAULT")`, replace `model.fc` with a 10-class linear layer, and train two versions: one with the backbone frozen (only the head trains), and one fully fine-tuned at `lr=1e-4`. Compare their validation accuracy after 3 epochs, and note which trained faster. Then remove your augmentation transforms and retrain the better model — how much accuracy do you lose without augmentation?

## 06. Detection and Segmentation

Lesson: [06-detection-and-segmentation.md](06-detection-and-segmentation.md)

Load `fasterrcnn_resnet50_fpn(weights="DEFAULT")`, put it in `.eval()` mode, and run it on any photo containing a few objects (use `weights.transforms()` to preprocess). Print the returned `boxes`, `labels`, and `scores`, then keep only detections with score > 0.5 and draw the boxes. Next, implement NMS by hand using the `iou` function above: given several overlapping boxes with scores, keep the highest and suppress any with IoU > 0.5 against it. Verify your result matches `torchvision.ops.nms`.

## 07. Vision Transformers

Lesson: [07-vision-transformers.md](07-vision-transformers.md)

Load a pretrained ViT from torchvision (`vit_b_16(weights="DEFAULT")`) and a ResNet-50, and compare their parameter counts and, if you can, inference speed on one image. Then reason through a scenario: you have 2,000 labeled X-ray images and need a classifier. Which architecture would you start with and why? Now change the scenario to 50 million images with heavy pretraining available — does your answer change? Write two sentences justifying each choice in terms of inductive bias and data.

## 08. Project: Build an Image Classifier

Lesson: [08-project-image-classifier.md](08-project-image-classifier.md)

Run this project end to end on CIFAR-10, then adapt it to your own images: put labeled photos in class-named folders and load them with `torchvision.datasets.ImageFolder` instead of `CIFAR10` — every other step stays identical. Report your test accuracy and confusion matrix. Then deliberately introduce one pitfall (e.g. drop normalization, or set `lr=1e-2`), observe how much accuracy you lose, and explain why. Finally, swap the ResNet-18 backbone for a pretrained ViT (`vit_b_16`) and compare results and training time on your dataset.

## 09. Visualizing and Attacking CNNs

Lesson: [09-visualizing-and-attacking-cnns.md](09-visualizing-and-attacking-cnns.md)

Grab a real photo, preprocess it with `ResNet18_Weights.DEFAULT.transforms()`, and confirm the top-1 prediction. Run the FGSM block above on it (use the true clean prediction as the label) and find the smallest `eps` that flips the label — plot label vs. `eps`. Then compute a Grad-CAM heatmap for the clean image's predicted class and overlay it, and check whether the model was looking at the object or at the background. Write two sentences: one on how small `eps` had to be, one on whether the saliency surprised you.

Next up, [video understanding](10-video-understanding.md): we add a time axis to the tensor and find that everything gets more expensive, fast.

## 10. Video Understanding

Lesson: [10-video-understanding.md](10-video-understanding.md)

Take any short video, decode it to a `(3, T, 224, 224)` tensor, and implement the `sample_clip` function above for `num_frames` of 8, 16, and 32; print the resulting shapes and the total element counts to feel the memory scaling. Then load a pretrained video classifier from `torchvision.models.video` (e.g. `r3d_18` or an S3D/MViT variant), run it on your sampled clips, and check whether the predicted action changes as you vary the number of sampled frames. Write two sentences on how sampling density affected both the prediction and the memory footprint.

Next, [self-supervised learning](11-self-supervised-learning.md) picks up the thread this lesson left dangling — that the correspondence *within* data (a sound and its frames, an image and its own crops) is a free supervision signal — and turns it into the pretraining recipe behind every modern backbone.

## 11. Self-Supervised Learning

Lesson: [11-self-supervised-learning.md](11-self-supervised-learning.md)

Load a pretrained DINOv2 backbone (`torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`), freeze it, and extract features for a small labeled dataset of your choice. Train a single `nn.Linear` on top (a linear probe) and record the accuracy. Then unfreeze and fine-tune the whole model and compare. Separately, implement the SimCLR `nt_xent` loss above and confirm that as you make `z2` a near-copy of `z1`, the loss drops — the positives are being pulled together.

The features you just froze and probed learn *what* is in an image without ever being told. The next question is harder: can a network learn to *generate* new images at all? The [next module](12-generative-models-vae-gan.md) turns from understanding images to creating them, starting with VAEs and GANs — and you will see the encoder-decoder and the adversarial ideas that later power the diffusion models this course builds toward.

## 12. Generative Models: VAEs and GANs

Lesson: [12-generative-models-vae-gan.md](12-generative-models-vae-gan.md)

Build a tiny VAE on MNIST: a two-layer encoder to an 8-dimensional latent, the reparameterization trick, a two-layer decoder, and the reconstruction-plus-KL loss above. Train briefly, then sample `z ~ N(0, I)` and decode — the digits will be recognizable but soft. Next, drop the KL term (set its weight to 0) and watch reconstruction sharpen while prior samples turn to noise, seeing the ELBO's tension directly. If you have time, train the small GAN sketch on the same data and compare which failure you hit first: blur or collapse.

The VAE gave us a samplable latent space; the GAN gave us a learned notion of realism instead of a pixel loss. The [next module](13-diffusion-models.md) shows how diffusion models keep the best of both — a stable, likelihood-flavored training objective *and* sharp, diverse samples — by learning to reverse a gradual noising process, and how they reuse the VAE latent and the U-Net you already know to become the dominant image generators of the era.

## 13. Diffusion Models

Lesson: [13-diffusion-models.md](13-diffusion-models.md)

Load a pretrained latent diffusion pipeline (e.g. `diffusers`' `StableDiffusionPipeline`), seed it, and generate the same prompt at guidance scales 1, 3, 7.5, and 15. Watch how prompt adherence, diversity, and saturation change — you are seeing the equation above in action. Then set the number of inference steps to 5, 20, and 50 and compare quality against wall-clock time. Finally, implement `noise_image` above on a real image and display `x_t` at `t` = 100, 400, and 900 to see the forward process destroy structure.

Next, in [3D vision](14-3d-vision.md), we leave the flat image plane entirely. The recurring lesson there echoes this one — that the *representation* you optimize decides everything — and you will see diffusion and volume rendering reappear as tools for generating and reconstructing three-dimensional scenes.

## 14. 3D Vision

Lesson: [14-3d-vision.md](14-3d-vision.md)

Run a pretrained monocular depth model (Depth Anything V2 via `transformers`, as above) on several of your own photos and visualize the depth maps — note where it succeeds (clear foreground/background) and where it is ambiguous (reflections, flat textures). Then reason on paper about memory: a 512³ voxel grid versus the same scene as a 2-million-point cloud versus a small MLP — write down the storage each needs and which operations (rendering, editing, neural processing) each makes easy or hard. Finally, watch any short Gaussian-splatting capture demo and identify, from this module, why it renders in real time where a NeRF would not.

Next, in [vision and language](15-vision-and-language.md), we reconnect vision to text — how models like CLIP learn a shared image-text space, how that space powers search, zero-shot classification, and the conditioning behind the diffusion models you just met, and how it forms the bridge from pure vision into the [VLMs](../20-vlm-guide/04_vlms.md) that combine seeing and reasoning.

## 15. Vision and Language

Lesson: [15-vision-and-language.md](15-vision-and-language.md)

Install `open_clip_torch`, load a pretrained CLIP checkpoint (e.g. `ViT-B-32`), and reproduce zero-shot classification on a handful of your own photos: write 3–5 class names, wrap them in the `"a photo of a {c}."` template, and print the softmax probabilities. Then measure the effect of prompt engineering — compare accuracy with bare class names against the templated-and-ensembled version, and you should see the templates help. Next, test the bag-of-words failure directly — encode "a cat to the left of a dog" and "a dog to the left of a cat" and compare their cosine similarity to a single image; you should find the model can barely distinguish them. Finally, build a tiny text-to-image search: embed 20 images once, then retrieve the top match for a free-text query and confirm it returns something sensible.

## 16. Scale and Frontier

Lesson: [16-scale-and-frontier.md](16-scale-and-frontier.md)

Take any model and dataset from an earlier module and instrument a training run: log GPU utilization (via `nvidia-smi` or a profiler) alongside loss. Turn on `torch.autocast` with bf16 and measure the change in step time and peak memory. Then wrap the model's blocks in activation checkpointing and see how much larger a batch you can fit. Finally, sketch — on paper is fine — the portfolio project you would build first from the four-step path above: what data, which backbone, what the held-out eval measures, and one failure mode you expect to have to report honestly.
