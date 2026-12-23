# 5.20d From Flat Pictures to 3D

A parcel service wants to read the size of a box from a photo. You train the detector of lesson [5.18](18-one-stage-detector.md). It draws a perfect rectangle around the box: 50 pixels wide. How wide is the box?

You cannot say. With our example camera, a box of 1 metre at 2 metres covers 50 pixels. So does a box of 2 metres at 4 metres. The photo does not hold the answer.

By the end you will be able to:

- calculate where a point in space lands in a photo, and why the way back is lost
- get depth from two photos by hand, or from one photo with a trained model
- choose between voxels, points, meshes, fields and splats
- draw a picture from a 3D scene by hand, and rebuild a scene from photos

**You need:** the training loop ([5.9](09-training-loop.md)), pretrained vision transformers ([5.20](20-vision-transformers.md)) and exponentials. **Time:** about 3 hours with the lab.

The code is [`code/three_d_lab.py`](code/three_d_lab.py). The main lab runs on a CPU.

> Run it yourself: `python three_d_lab.py hand` checks every sum of this lesson. Each line should start with "ok".

## 1. A camera divides by distance

In a **pinhole camera**, light from each point goes in a straight line through a tiny hole and lands on the back wall. Put the hole at (0, 0, 0). $X$ points right, $Y$ points down, $Z$ points into the scene. A point lands at column $u$ and row $v$:

$$
u = f\,\frac{X}{Z} + c_x \qquad v = f\,\frac{Y}{Z} + c_y
$$

$(c_x, c_y)$ is the middle of the picture. $f$ is the **focal length** in pixels: a strong zoom has a large $f$. The formula compares two triangles with equal angles. One is $X$ wide and $Z$ long, the other $u - c_x$ wide and $f$ long. So $(u - c_x)/f = X/Z$.

**By hand.** Take $f = 100$ and the middle at (100, 100). A corner of the small box is at $(0.5, 0.25, 2)$ metres:

$$
u = 100\times\frac{0.5}{2} + 100 = 125, \qquad v = 100\times\frac{0.25}{2} + 100 = 112.5
$$

The same corner of the box that is twice as large and twice as far is at $(1, 0.5, 4)$. All ratios are the same, so it lands on the same pixel.

**One pixel is not a point. It is a whole ray of points,** and the photo does not say which one. If somebody tells us $Z$, the way back is easy:

$$
X = \frac{(u-c_x)\,Z}{f}, \qquad Y = \frac{(v-c_y)\,Z}{f}
$$

So 3D vision is mostly a search for $Z$, the **depth**. A real camera needs two more things: its place and direction (the **extrinsics**), and a correction for the lens, which bends straight lines.

## 2. Two photos: depth from a shift

Close one eye, then the other. A near finger jumps, the wall behind it hardly moves. Put a second camera beside the first, a distance $b$ to the right, looking the same way. This $b$ is the **baseline**. In the second camera the same point has $X - b$ in place of $X$. The shift between the two photos is

$$
d = f\,\frac{X}{Z} - f\,\frac{X-b}{Z} = \frac{f\,b}{Z} \qquad\Rightarrow\qquad Z = \frac{f\,b}{d}
$$

$d$ is called the **disparity**.

**By hand.** With $b = 0.1$ metres, the corner of the small box lands at $100\times0.4/2 + 100 = 120$ in the second photo. The shift is $125 - 120 = 5$ pixels, and $Z = 100\times0.1/5 = 2$ metres.

**Now make a mistake of one pixel.** We find 4 pixels in place of 5. Then $Z = 10/4 = 2.5$ metres, half a metre off. Next, look at a point 10 metres away. Its true shift is $10/10 = 1$ pixel. If we measure 0.5, we get 20 metres.

The slope of $Z = fb/d$ has the size $fb/d^2$. With $d = fb/Z$ that becomes

$$
\text{error in } Z \approx \frac{Z^2}{f\,b}\times\text{error in } d
$$

**The error grows with the square of the distance.** A wider baseline helps, but then it is harder to find the same point in both photos. That is the hard part anyway: on a white wall every patch looks alike, and in a mirror the matching patch belongs to something else.

**Many photos.** With a phone you do not know where the camera stood. **Structure from motion** matches points between many photos, then solves for all camera places and all points together. The free tool [COLMAP](https://colmap.github.io/tutorial.html) does this. It needs texture, much overlap, and real steps between photos: turning on the spot gives no baseline. Without one known length the result has no scale. A doll's house and a house give the same photos.

## 3. One photo: a trained guess

With one eye closed you can still judge depth. You know how large a car is, and that near things hide far things. A network can learn such clues.

[MiDaS](https://arxiv.org/abs/1907.01341) was trained on very different sources, 3D films among them, where the baseline is unknown. Such labels are only correct up to an unknown factor and shift. So before the loss is taken, prediction and label are moved onto a common scale and shift. The network predicts **inverse depth**, $1/Z$, up to these two numbers. [Depth Anything V2](https://arxiv.org/abs/2406.09414) does the same.

So **larger numbers are nearer**, they have no unit, and the scale can change from photo to photo. Two measured points are enough to get metres, but you must fit them to $1/Z$.

**By hand.** A model gives 8 for a chair and 3 for a cupboard. You measure 1 metre and 4 metres. Find $s$ and $t$ in $1/Z = s\,p + t$:

$$
s = \frac{1 - 0.25}{8 - 3} = 0.15, \qquad t = 1 - 0.15\times8 = -0.2
$$

A door has the value 2. So $1/Z = 0.3 - 0.2 = 0.1$, and the door is **10 metres** away.

Now the usual mistake: fit a straight line to $Z$ itself. From (8, 1) and (3, 4) you get $Z = 5.8 - 0.6\,p$, and the door is at 4.6 metres. The line fits both measured points perfectly and gives less than half of the right answer.

With two points the fit is always perfect, so it proves nothing. Measure five or more, spread over near and far, and keep some to test.

**Models that answer in metres** exist too. They learn the typical size of things, so the doll's house must fool them. Test them with a tape measure in the places where you will use them.

### How depth is scored

*By hand.* Two pixels are truly at 2 and 4 metres. The model says 2.2 and 3. The **absolute relative error** is the mean of $0.2/2 = 0.1$ and $1/4 = 0.25$, so 0.175.

For a relative model, scale and shift are first fitted *to the truth of each test photo*. That is fair between relative models, but it is not the error you will get at work.

> Run it yourself: `pip install transformers pillow`, then `python three_d_lab.py photo room.jpg --known 120,300=1.5 --known 400,200=4 --test 250,260=2.5` with your own photo, pixels and measured distances (straight ahead from the camera, not along the slant).

It uses the small Depth Anything V2 model, whose [model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) names the Apache 2.0 licence (checked 2026-12-23). The base and large sizes are non-commercial. If test points are poor far from your known points, measure more distances. A scale below zero means that a pixel or a distance is wrong.

## 4. How do you store a 3D thing?

A picture has one natural form, the grid. 3D has several.

**Voxels** are pixels with a third axis: a grid of small cubes, each full or empty. Convolution works as before. The cost does not. *By hand:* a cube of 2.56 metres with cells of 1 cm has $256^3 = 16{,}777{,}216$ cells. Cells of half a centimetre need 8 times as many. And most of them are wasted: the surface of a solid that fills the whole grid touches about $6\times256^2 = 393{,}216$ cells, or 2.3%.

**Point clouds** store only a list of points on surfaces. Laser scanners and depth cameras give you this form. Empty air costs nothing. But a list has an order, and the scene has none. [PointNet](https://arxiv.org/abs/1612.00593) solves this: the same small network for each point, then the maximum over all points.

*By hand.* Three points give the features (1, 0), (0, 2) and (2, 1). The maximum per column is (2, 2), in any order. A sum would not care about order either. But scan one corner a hundred times more densely, and the sum changes while the maximum hardly moves. The price: this network never compares neighbours.

**Meshes** store corners and the triangles between them. A box needs 8 corners and 12 triangles: $8\times3 + 12\times3 = 60$ numbers, exact at any zoom. Games and engineering tools use them. But they are hard for a network to output, because the number of corners and links changes.

**Fields** store no shape at all. They store a *function* that you can ask at any place. A **signed distance** field ([DeepSDF](https://arxiv.org/abs/1901.05103)) answers "how far is the nearest surface?", with a minus sign inside. For a ball of radius 1, the answer at $(2, 0, 0)$ is $2 - 1 = 1$, and at the centre it is $-1$. The surface is where the function is 0. A small network can hold it, and you choose the fineness when you ask. To get a mesh, ask on a grid and put triangles where the sign changes (**marching cubes**).

## 5. Learning a scene from photos

Walk around a shoe, take 40 photos, then look at it from *any* side. We have no 3D labels, only photos.

The idea: **if we can draw our 3D scene, and the drawing has gradients, then the photos are the labels.** Draw the scene from the camera of photo 7, compare, and let the training loop change the scene. The "weights" are the scene itself.

An ordinary renderer says "this pixel shows that triangle". Move the triangle a little and the pixel does not change, until it suddenly does. That gives no useful slope. We need something soft.

### Fog, by hand

So let the scene be coloured fog. At each place it has a colour and a **density** $\sigma$. This is **NeRF** ([Mildenhall and others, 2020](https://arxiv.org/abs/2003.08934)).

Send a ray from the camera and cut it into steps of length $\delta$. Which share of the light is stopped in one step? Cut the step into $n$ thin slices, each stopping $\sigma\delta/n$. The share that gets through is $(1 - \sigma\delta/n)^n$, which goes to $e^{-\sigma\delta}$. So the step stops

$$
\alpha = 1 - e^{-\sigma\delta}
$$

We see step $i$ only if the light passed all steps before it. So the weight of its colour is

$$
w_i = \alpha_i\,(1-\alpha_1)(1-\alpha_2)\cdots(1-\alpha_{i-1})
$$

and the pixel is the sum of $w_i$ times the colour of step $i$.

**By hand.** Three steps of length 0.5 with densities 0, 2 and 20, and grey values: anything, 0.2 and 0.9.

| Step | $\sigma\delta$ | stopped $\alpha$ | arrives here | weight | grey | part of the pixel |
|---|---|---|---|---|---|---|
| 1 | 0 | 0 | 1 | 0 | any | 0 |
| 2 | 1 | 0.632 | 1 | 0.632 | 0.2 | 0.126 |
| 3 | 10 | 1.000 | 0.368 | 0.368 | 0.9 | 0.331 |

The pixel is 0.458.

The weights also give a depth. If the steps have their middles at 1.25, 1.75 and 2.25 metres, the mean is $0.632\times1.75 + 0.368\times2.25 = 1.93$ metres. Careful: a mean between two surfaces can lie in the air between them.

```python
def composite(alpha, color):
    passed = torch.cumprod(1 - alpha, dim=-1)
    before = torch.cat([torch.ones_like(passed[..., :1]), passed[..., :-1]], dim=-1)
    weights = before * alpha
    return (weights[..., None] * color).sum(dim=-2), weights
```

Watch `before`: it is shifted by one. Without the shift, each step is dimmed by its own fog, and solid objects turn black.

### Where NeRF keeps the fog

In a network of a few linear layers. The input is a place and a viewing direction. The output is density and colour. The direction may change only the colour. A shiny spot can then move when you walk, but a wall cannot.

One catch: to such a network the inputs 0.50 and 0.51 are nearly the same number, so fine detail comes out blurred. The place is therefore first turned into waves of rising speed. *By hand:* $\sin(64\pi x)$ is 0 at $x = 0.50$ and $\sin(32.64\pi) = \sin(0.64\pi) = 0.905$ at 0.51. Now they are far apart.

The network is small, 5 MB in the paper. But drawing asks it 256 times per ray, mostly in empty air. One picture of 800 x 800 needs $640{,}000\times256 \approx 164$ million questions. The paper gives about 30 seconds per picture and one to two days of training per scene. A [grid of learned numbers with a tiny network](https://arxiv.org/abs/2201.05989) later cut the training to seconds or minutes. Our lab uses a grid too.

## 6. Splats: throw the scene at the picture

NeRF starts at the pixel and searches the scene. **3D Gaussian splatting** ([Kerbl and others, 2023](https://arxiv.org/abs/2308.04079)) turns this round: the scene is a long list of soft blobs, thrown onto the picture.

![A field walks along a ray and asks at many places. Splats start from blobs and project them onto the picture.](images/20d-two-ways-to-draw.svg)

The middle of a blob lands where section 1 says. Its size on the picture is about $f$ times its real size divided by $Z$, and its strength fades like a bell curve. Then sort by distance and blend, nearest first.

**By hand.** Three splats cover a pixel, from near to far. Their strengths here are 0.6, 0.5 and 0.8, their grey values 1, 0 and 0.5. The weights are $0.6$, then $0.4\times0.5 = 0.2$, then $0.4\times0.5\times0.8 = 0.16$. The pixel is $0.6 + 0 + 0.08 = 0.68$. The missing 0.04 goes to the background.

**This is the same sum as before.** Only the source of the $\alpha$ is new. So the same `composite` function draws both, and the same loss trains both. The gain: nobody asks about empty air.

**What a splat stores.** 3 numbers for its place, 3 for its sizes, 4 for its rotation, 1 for its opacity. The colour may change with the viewing direction: 16 fixed smooth patterns over all directions (**spherical harmonics**) with 3 colour values each, so 48 numbers. Together that is 59. At 4 bytes each, 3 million splats need $3{,}000{,}000\times236 = 708$ MB.

The paper's [table 1](https://arxiv.org/abs/2308.04079) shows the trade on one set of scenes. The best earlier field needed 48 hours of training and 8.6 MB, and drew 0.06 pictures per second. Splats needed about 42 minutes and 734 MB, and drew 134 per second. The picture scores were close.

**The number of blobs must change.** Training starts from the points that structure from motion found. A gradient can move and stretch blobs, but cannot create one. So from time to time, where gradients are large, small blobs are copied and large ones split. Nearly invisible ones are deleted.

**Splats are not a surface.** They are made to look right. For measuring or 3D printing you need a method that asks for thin, flat blobs, such as [2D Gaussian splatting](https://arxiv.org/abs/2403.17888), or a scan.

## 7. One pass, no training per scene

Fields and splats train again for each scene, and need the camera places first. Newer models learn the job from many scenes and do it in one pass.

[DUSt3R](https://arxiv.org/abs/2312.14132) (2023) takes two photos with unknown cameras. For each pixel it predicts the 3D point it shows, with the points of *both* photos in the axes of the first camera. Cameras, depth and matches follow from such a **point map**. [VGGT](https://arxiv.org/abs/2503.11651) (2025) takes from one to hundreds of photos and predicts cameras, depth and points together. [Depth Anything 3](https://arxiv.org/abs/2511.10647) (late 2025) does it with one plain transformer that predicts depth and a ray for each pixel.

The VGGT paper itself lists fisheye pictures, extreme rotations and strong movement as weak spots. Other models make a full object from **one** photo, such as [TRELLIS](https://arxiv.org/abs/2412.01506) or [SAM 3D](https://arxiv.org/abs/2511.16624). They are generators, like those of lesson [5.22](22-diffusion.md). **The back of the object is invented.** Fine for a game, not for a spare part.

## 8. Which one?

| You want | Start with | Why |
|---|---|---|
| Blur the background, say what is in front | one-photo relative depth | no metres needed |
| Metres, with an error you can state | two calibrated cameras, or a depth or laser sensor | a formula, not a habit |
| Recognise objects in laser data | point cloud, or coarse voxels | that is how the data arrives |
| Look at a captured place from any side | splats | fast drawing |
| Measure, simulate or print | mesh, or a signed distance | needs a true surface |
| A first 3D guess from a few photos | a one-pass model | no camera places needed |

**Tools.** For splats, [`gsplat`](https://github.com/nerfstudio-project/gsplat) is an open library under Apache 2.0. The [code of the original paper](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md) has a licence meant for research and evaluation. The 3D file format glTF now has a [ratified extension for splats](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md) (all checked 2026-12-23).

## 9. Lab: rebuild a flat world

True 3D needs a graphics card. So we go down one dimension. The scene is a sheet of paper with four coloured discs. A camera stands on the sheet, and its photo is a single *row* of 64 pixels. All ideas stay.

**What is compared.** A field on a grid of 64 x 64 (16,384 numbers) and 200 round splats (1,400 numbers). Each is trained on 3, 9 and 36 photos taken around the circle, for three random scenes.

**The score.** **PSNR** turns a mean squared error into decibels: $-10\log_{10}(\text{MSE})$, for pixels between 0 and 1. An error of 0.01 gives 20 dB, and 0.001 gives 30 dB. Higher is better.

**The baseline.** For a new angle, copy the nearest photo we have.

**Honesty.** The score that counts is on 24 camera angles that were never used in training. Compare them with the score on the photos it saw.

> Run it yourself: `python three_d_lab.py flat --quick` first, then `python three_d_lab.py flat`

| You see | It means |
|---|---|
| Seen photos good, new angles poor | the scene is wrong, but looks right from where it was trained |
| The gap closes with more photos | each new angle rules out wrong scenes. This is the baseline of section 2 again |
| Splats and field differ less than the scenes do | no winner. Then compare the numbers stored |
| Seen photos poor as well | not a problem of angles. Train longer, or give it more splats |

## 10. Where it breaks

**Test photos too close to training photos.** Take every eighth frame of a slow video for testing, and each has a near twin in training. The score is high, and one step to the side the scene may fall apart. Hold out a whole part of the path as well.

**Floaters.** Bits of colour hang in the air. They explain pixels in one or two photos, and no other photo objects. The cure is more photos from other sides, not longer training.

**The world moved.** A person walking, or automatic brightness that differs between photos, breaks the assumption of one fixed scene. The model explains the change with fog.

**Mirrors.** For the photos, a mirror looks like a window into a second room, so the model may build that room.

**Wrong camera numbers.** Resize a photo to half its size, and $f$, $c_x$ and $c_y$ halve too. Forget it and nothing fails, but the room has the wrong shape.

**A scan is personal.** It shows papers, faces, the layout of a home. Ask first.

## Exercises

**1. By hand.** A camera has $f = 500$ and its middle at (320, 240). A pixel at (420, 240) has depth 3 metres. Where is the point? (Answer: $X = 100\times3/500 = 0.6$, $Y = 0$, $Z = 3$.)

**2. By hand.** Two cameras have $f = 500$ and a baseline of 0.12 metres. The shift is 20 pixels. How far is the point, and how far off are you with an error of one pixel? (Answer: $60/20 = 3$ metres. The rule gives $9/60 = 0.15$ metres. Exactly: a shift of 19 gives 3.16 metres.)

**3. By hand.** A relative depth model gives 6 at 2 metres and 1 at 8 metres. How far is a point with the value 3? (Answer: $s = (0.5-0.125)/5 = 0.075$ and $t = 0.05$. Then $1/Z = 0.275$, so 3.64 metres.)

**4. Break it.** In `composite`, use `passed` in place of `before`. Which step of `hand` fails first, and what happens to a solid object? (Answer: the check "weights". With $\alpha = 1$ nothing passes, so a solid step gets the weight 0 and turns black.)

**5. Harder.** In `flat`, put all 9 training cameras on a quarter of the circle. First write down where on the circle the score should fall.

## Check yourself

<details>
<summary>A detector gives a perfect rectangle. Why can you not give the size of the object?</summary>

It fixes only size divided by distance. One number cannot give two.
</details>

<details>
<summary>A depth model gives 200 for one pixel and 100 for another. Is the first twice as far?</summary>

No. For models such as Depth Anything V2, larger is nearer. And because of the unknown shift, not even "twice as near" is safe.
</details>

## Summary

- A camera divides by distance. One pixel is a ray, so one photo has no scale.
- Two views give $Z = fb/d$, and the error grows with the square of the distance.
- One-photo models usually give $1/Z$ up to a scale and a shift. Fit measured points to $1/Z$, never to $Z$.
- Choose voxels, points, meshes, fields or splats by what you will do with the result.
- If a drawing has gradients, photos can train a scene. Fields and splats use the same sum.
- Judge a scene from places where no training camera stood. Many wrong scenes redraw their own photos perfectly.

**Next: [5.21 Project 2: a pet photo inspector](21-project-pet-inspector.md).** Back to flat pictures, with a tool that can say "not sure".

## Further reading

- Mildenhall and others, [*NeRF*](https://arxiv.org/abs/2003.08934) (2020). Section 4 has the blending sum of this lesson.
- Kerbl and others, [*3D Gaussian Splatting for Real-Time Radiance Field Rendering*](https://arxiv.org/abs/2308.04079) (2023). Read section 5 on how blobs are copied and split.
