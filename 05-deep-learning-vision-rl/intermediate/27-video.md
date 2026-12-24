# 5.27 Video: Pictures in Time

A camera watches the door of a cold store. You want an alarm when somebody opens it, and none when somebody closes it. You already have a good classifier for pictures. So you run it on every frame and average the scores.

It will never work. Play a clip of the opening door backwards and you see the door close. Both clips contain exactly the same frames. An average does not know their order.

By the end you will be able to:

- prove what frame averaging cannot see, and still use it as your first baseline
- detect motion with a 3D convolution and with optical flow, by hand
- calculate what attention over a clip costs, and how to cut it
- follow objects from frame to frame
- split video data without a leak

**You need:** convolutions ([5.8](../beginner/08-convolution.md)), IoU ([5.22](22-iou-nms-map.md)) and vision transformers ([5.26](26-vision-transformers.md)). Video as input for a language model is the subject of lesson [7.41](../../07-llm-applications/advanced/41-other-vlm-designs.md).

The code is in [`code/video_lab.py`](../code/video_lab.py).

> Run it yourself: `python code/video_lab.py --check` tests the hand sums and proofs of this lesson. It downloads nothing.

## 1. The baseline, and what it cannot see

**Frame averaging** needs no new model:

```python
b, c, t, h, w = clips.shape                             # t frames in each clip
frames = clips.transpose(1, 2).reshape(b * t, c, h, w)  # one large batch of pictures
scores = net(frames).reshape(b, t, -1).mean(dim=1)      # average over time
```

**The proof.** Let $f(x_t)$ be the scores of frame $t$. The clip gets $\frac{1}{T}\sum_t f(x_t)$. A sum does not depend on the order of its parts. So a clip and its reverse always get the same answer. If the test set holds each clip in both directions with opposite labels, the accuracy is exactly 50%, for any weights and any amount of training.

It is the "bag of patches" from lesson 5.26 again, now a bag of frames.

And yet you should always start here, because many tasks do not need order. A swimming pool gives away "swimming" in one frame. The [TimeSformer paper](https://arxiv.org/abs/2102.05095) (table 1) compared the same transformer with attention inside each frame only, and with attention over time as well:

| Data | Inside frames only | Also over time |
|---|---|---|
| Kinetics-400: what are the people doing? | 76.9% | 78.0% |
| [Something-Something](https://arxiv.org/abs/1706.04261): what happens to the object? | 36.6% | 59.5% |

On Kinetics, time adds about one point. In Something-Something the classes are sentences such as "putting something behind something", or only *pretending* to do it, and time adds 23 points.

**A test for your own task:** show a colleague the frames of 50 clips in random order and ask for the label. If they can answer, you may not need a video model. [Researchers used this method](https://arxiv.org/abs/1907.08340) to find the classes that really need time.

## 2. Which frames?

A clip is a tensor with one more axis. PyTorch's 3D layers want `(B, C, T, H, W)`. Many video readers return `(T, C, H, W)`, so a swap is often needed. If you forget it and the numbers happen to fit, time and colour are mixed without an error.

*By hand.* One picture of 224 x 224 in colour has $3 \times 224 \times 224 = 150{,}528$ numbers. Ten seconds at 30 frames per second have 300 frames, or about 45 million numbers. Neighbouring frames are nearly equal, so we take a few.

**Spread over the video.** Cut the video into $n$ equal parts and take one frame from each. This is the idea of [temporal segment networks](https://arxiv.org/abs/1608.00859). For 10 seconds and 4 frames, the middles of the parts are 1.25, 3.75, 6.25 and 8.75 seconds. It shows the whole story and misses fast movements.

**Close together.** Take 16 frames from one second. It shows the movement and misses the story. A long video then needs several clips.

How long an event must last to be caught is worked out in lesson 7.41. Two more traps:

- **Choose times, not frame numbers.** "Every 5th frame" is six frames per second in a 30 fps video and three in a 15 fps one. The same walk then looks twice as fast. Work in seconds.
- **Too few frames invent a motion.** A wheel turns once per second and you take one frame per second. It seems to stand still. At slightly more than one frame per second, it seems to turn slowly backwards.

## 3. Kernels that reach over time

A 2D kernel slides over height and width. A **3D kernel** also slides over time, so it can compare frames.

*By hand.* To see it on paper, take pictures that are one row of 4 pixels. A dot moves one step to the right in each of 3 frames:

| | place 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| frame 1 | 1 | 0 | 0 | 0 |
| frame 2 | 0 | 1 | 0 | 0 |
| frame 3 | 0 | 0 | 1 | 0 |

Our kernel covers 3 frames and 3 places, with ones on the falling diagonal and zeros elsewhere. Lay it on places 1 to 3: it meets the dot three times, and the answer is **3**. On places 2 to 4 it meets none: 0.

Now play the clip backwards. On places 1 to 3 only the middle cell meets the dot: **1**. On places 2 to 4: 0.

The largest answer is 3 for "right" and 1 for "left". One kernel, and the direction is visible.

![Motion is a slanted line in space and time](../images/space-time.svg)

**The price.** A 3 x 3 x 3 kernel has 27 weights where a 3 x 3 kernel has 9, and it is moved over all frames. One way to save is to split the job: first 1 x 3 x 3 over space, then 3 x 1 x 1 over time. That is $9 + 3 = 12$ weights for one channel, with a ReLU in between. This is the idea of [R(2+1)D](https://arxiv.org/abs/1711.11248).

**Starting from a picture model.** There are far more labelled pictures than labelled videos. [I3D](https://arxiv.org/abs/1705.07750) found a way to reuse picture weights. Copy each 2D kernel $T$ times along the time axis and divide by $T$:

```python
layer.weight.copy_(conv.weight[:, :, None].expand_as(layer.weight) / frames)
```

Why divide? Think of a video in which nothing moves. Each of the $T$ copies gives the same answer, and the sum would be $T$ times too large. After the division, the 3D layer says exactly what the 2D layer said about the picture. The authors call this the "boring video" rule.

Notice what this start is: all copies are equal, so at first the network averages frames inside its window. It knows objects from the first step. It still has to learn motion.

## 4. Optical flow: motion as a picture

The other way is to calculate the motion first and give it to the network. **Optical flow** is a map with two numbers for each pixel: how far its content moved to the right, and how far down.

*By hand.* A row of pixels gets brighter to the right by 4 per pixel. In the next frame, every pixel is darker by 8. If the content only moved and did not change its brightness, how far did it move?

A point now shows what was to its left before. Two pixels to the left it was $2 \times 4 = 8$ darker. So the content moved **2 pixels to the right**. As a formula, with the slope $I_x$ and the change over time $I_t$:

$$
I_x \, u + I_t = 0 \quad\Rightarrow\quad u = -\frac{I_t}{I_x} = -\frac{-8}{4} = 2
$$

The formula also shows where flow fails:

- **A flat wall.** The slope is 0, and 0 / 0 has no answer. Flow inside even areas is a guess from the surroundings.
- **A straight edge.** Slide a vertical edge up or down and nothing changes. You see only the motion across the edge. This is the **aperture problem**.
- **Light.** If a lamp is switched on, all pixels change and nothing has moved.

`window_flow` in the script solves the formula for a small window in two directions by least squares, and returns `None` for the first two cases. Real networks do much better. With [RAFT](https://arxiv.org/abs/2003.12039) from [`torchvision`](https://docs.pytorch.org/vision/stable/models/raft.html):

```python
# tried with random weights only
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

weights = Raft_Small_Weights.DEFAULT
model = raft_small(weights=weights).eval()
first, second = weights.transforms()(first, second)     # (B, 3, H, W), sides divisible by 8
with torch.no_grad():
    flow = model(first, second)[-1]                     # (B, 2, H, W): the last, best estimate
```

A **[two-stream network](https://arxiv.org/abs/1406.2199)** has one CNN for a normal frame and one for a stack of flow maps, and averages their scores. In the paper, on the action set UCF-101, the frame alone gave 73.0%, the flow alone 83.7%, and both together 86.9%. What is there and how it moves are different information.

The price is an extra calculation before the classifier starts. Flow is most useful where motion itself is the answer, such as stabilising a picture or measuring speed.

> **A trap with mirrored pictures.** Mirroring turns "moves left" into "moves right". Change the label too, or do not mirror. If you mirror flow maps, the sideways numbers must change their sign.

## 5. Two speeds: SlowFast

What a thing *is* changes slowly. A person stays a person for the whole clip. How it *moves* changes quickly. [SlowFast](https://arxiv.org/abs/1812.03982) builds two paths on this observation:

- the **slow** path sees few frames with many channels
- the **fast** path sees 8 times more frames with one eighth of the channels

*By hand.* The work of a convolution grows with frames times input channels times output channels. The fast path costs $8 \times \frac{1}{8} \times \frac{1}{8} = \frac{1}{8}$ of the slow one. So looking 8 times more often is cheap, if you look for little each time. Our sum ignores the links between the paths. The paper gives about 20% of the total for the fast path.

Keep the principle even if you never use the model: **fine in time and fine in detail need not happen in the same place.**

## 6. Transformers over space and time

Cut every frame into patches and let all of them look at each other. The problem is the count.

*By hand.* 8 frames of 224 x 224 with patches of 16 give $8 \times 196 = 1{,}568$ tokens and $1{,}568^2 = 2{,}458{,}624$ pairs in each block.

**Divided attention** does it in two steps. First each token looks at the same place in all frames: 8 tokens. Then it looks at all places in its own frame: 196 tokens. That is 204 instead of 1,568, or $1{,}568 \times 204 = 319{,}872$ pairs, about 7.7 times fewer.

![All-with-all attention covers every frame at once. Divided attention looks over time first, then over space](../images/divided-attention.svg)

Divided attention reaches the whole clip as well, but in two steps.

| Frames | All with all | Divided | Saved |
|---|---|---|---|
| 8 | 2,458,624 | 319,872 | 7.7 times |
| 32 | 39,337,984 | 1,430,016 | 27.5 times |

This is the design of TimeSformer. [ViViT](https://arxiv.org/abs/2103.15691) tested several such splits, and also tokens that cover a few frames at once, which makes fewer tokens from the start.

**Do not forget the time.** Attention is blind to order (5.26). Without a vector for "frame 1", "frame 2" and so on, a video transformer is as blind to direction as the average of section 1, only more expensive. The script checks it: with time positions a clip and its reverse get different scores, and without them the same.

### Pretraining without labels

Labels for video cost even more than for pictures. One way to learn without labels is to hide most patches of a picture and let the network fill them in (lesson [5.36](../advanced/36-learning-without-labels.md)). In a video the hidden content is often visible in the next frame. [VideoMAE](https://arxiv.org/abs/2203.12602) therefore hides the same places in *all* frames, and 90% to 95% of them.

The other line predicts features instead of pixels. [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) (March 2026) reports 77.7% on Something-Something v2, with a classifier trained on top of the frozen network. [An independent study](https://arxiv.org/abs/2605.15618) (May 2026) played videos backwards for four pretrained models. The V-JEPA models were the most likely to change "pushing" into "pulling", which is what a model that understands direction should do. Lesson [5.44](../advanced/44-world-models-and-robots.md) returns to them.

## 7. Following an object

So far a clip got one label. Often the question is about one thing in it: how long did *this* person wait? A detector (5.23) finds boxes in each frame, but does not know that box 3 now is box 1 from before. **Tracking** joins them.

The simple method joins the boxes with the largest IoU. *By hand:* a parcel is 40 pixels wide and moves 30 pixels sideways per frame. By the formula of lesson 5.22, two boxes of width $w$, shifted by $d$, have an IoU of $\frac{w-d}{w+d} = \frac{10}{70} = 0.14$. With a limit of 0.3 the parcel is lost and gets a new number in every frame.

Two repairs:

1. **More frames per second.** At twice the rate the shift is 15, and the IoU is $25/55 = 0.45$. For tracking, frames are worth more than large pictures.
2. **Guess first.** The parcel moved 30 pixels last time, so expect it 30 pixels further and compare with that guess. For steady motion the IoU is then 1. It helps from the third frame on, because the first two must be joined without a known speed. At 0.14 our parcel fails that first join, so here the guess helps only together with more frames.

[SORT](https://arxiv.org/abs/1602.00763) is this idea with a Kalman filter for the guess and an optimal matching. `track` in our script is a small version that always joins the best pair first. It has the two settings that matter in every tracker: the smallest IoU, and the **patience**, which is how many frames a lost object is remembered. Little patience splits one person into two. Much patience gives an old number to somebody new.

[ByteTrack](https://arxiv.org/abs/2110.06864) adds one clever step. A person half behind a pillar gets a low score from the detector, and most systems delete such boxes. ByteTrack first joins the strong boxes and then tries the weak ones on the tracks that are left. A weak box where a person was expected is probably that person. A weak box elsewhere is probably nothing.

If objects are hidden for long, position is not enough, and you compare looks with an embedding of each box. You can also use a model that does it all: [SAM 2](https://arxiv.org/abs/2408.00714) follows an object you clicked on, and [SAM 3](https://arxiv.org/abs/2511.16719) follows everything that fits a short phrase.

**Scoring.** A tracker can find every box and still mix up the people. [HOTA](https://arxiv.org/abs/2009.07736) therefore scores finding and joining separately and takes the geometric mean. With 0.81 for finding and 0.25 for joining it is $\sqrt{0.81 \times 0.25} = 0.45$. Always read both parts.

Following people is a serious step. Find out whether it is allowed where you are, and whether a count without identities would answer the question.

## 8. What it costs

One camera at 25 frames per second makes $25 \times 86{,}400 = 2{,}160{,}000$ frames per day. No large model should see them all. In order of effect:

1. **Look less often.** Does the question need 25 frames per second, or one?
2. **Cheap first.** Compare each frame with the one before. If nothing changed, stop. A small model checks the rest, and the video model sees only the clips that remain. Measure what the first step misses, because nothing later can bring it back.
3. **Measure the reading.** A compressed video stores most frames as changes to other frames. To get frame 500, the reader may have to start many frames earlier. Often the GPU waits for this (lesson [5.20](20-faster-training.md)).

`torchvision` now [sends you to TorchCodec](https://docs.pytorch.org/vision/stable/io.html) for video. (Checked 2026-12-23.) It can read by time, which fits section 2:

```python
# written from the TorchCodec documentation, not run
from torchcodec.decoders import VideoDecoder

video = VideoDecoder("door.mp4")                                 # frames come as (T, C, H, W)
times = sample_times(video.metadata.duration_seconds, 16)
frames = video.get_frames_played_at(times).data                  # uint8, 0 to 255
```

## 9. Split by video, or fool yourself

You have 40 videos and cut each into 10 clips. Then you shuffle the 400 clips and keep 100 for the test. Nearly every test clip now has sisters in the training set, with the same room, the same person and the same light. The model can recognise the *video* and repeat its label.

**Split first, then cut.** All clips of one video belong on one side. Often that is not enough: videos from one camera, person or day also belong together. UCF-101 was [built with this in mind](https://arxiv.org/abs/1212.0402): each class has 25 groups of 4 to 7 clips that share things such as the background, and a fair split keeps a group together.

> Run it yourself: `python code/video_lab.py --leak`. The script draws 40 "videos" with random backgrounds and flips a coin for each label. There is nothing to learn, so an honest test must give about 50%.

Look at both numbers. The split by video should lie near 50%. Whatever the split by clip shows above 50% is pure leak.

Two more rules:

- **Count videos, not clips.** 1,000 clips from 20 videos are closer to 20 independent examples than to 1,000. Draw whole videos in your bootstrap (lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).
- **Compare equal tests.** Papers often average the scores of many clips and crops for each video. SlowFast uses 30. If you score one clip, you cannot compare your number with theirs.

## 10. Lab: left or right?

The script draws clips of a dot that moves right, and adds each clip played backwards with the label "left". So the proof of section 1 holds exactly. Four models learn on the same clips with the same choice of learning rates: frame averaging, a small 3D CNN, divided attention, and divided attention without time positions.

> Run it yourself: `python code/video_lab.py --motion`

**How to read it**

- *Frame averaging away from 50%.* Impossible by the proof. Look for a bug.
- *3D CNN near 100%.* Two layers with kernels over time are enough for this motion.
- *Attention without time at 50%.* Also forced by a proof.
- *Attention with time at 50%.* It **can** solve the task, but training has not found the way. Give it more epochs or clips before you judge the design. Compare this with the 3D CNN: a kernel has "next frame" built in, and attention must learn it. It is the lesson of 5.26 again.

This is a toy with one dot. It shows what a design can see, not which one is best on real video.

## 11. Which one?

| Your question | Start with |
|---|---|
| What is in the clip? One frame would do | Frame averaging with a pretrained picture model |
| What happens? Order matters, few labelled clips | A pretrained video model, frozen, with a small classifier on top |
| The same on a small device | A small 3D CNN, tuned from Kinetics weights (`torchvision.models.video`) |
| How fast, in which direction? | Optical flow |
| Where does each object go, how many? | Detector and tracker |
| Free questions in words | A vision-language model (7.41) |

In every case, run frame averaging too. If the video model does not beat it, your task may not need motion, or your clips do not show it.

## Exercises

**1. By hand.** Use the kernel of section 3 on a dot that stands still at place 2 for all three frames. (Answer: on places 1 to 3 only the middle cell meets it: 1. On places 2 to 4 the first cell meets it: 1. So a still dot also gives at most 1.)

**2. By hand.** Brightness rises by 5 per pixel to the right, and every pixel gets *brighter* by 15. Which way did the content move? (Answer: $u = -15/5 = -3$, so 3 pixels to the left.)

**3. Cost.** 16 frames with 196 patches each. How many pairs with full and with divided attention? (Answer: 3,136 tokens. $3{,}136^2 = 9{,}834{,}496$, and $3{,}136 \times 212 = 664{,}832$, about 14.8 times fewer.)

**4. Tracking.** A car is 60 pixels wide and moves 40 pixels per frame. Is the IoU above 0.3 without a guess? At twice the frame rate? (Answer: $20/100 = 0.2$, no. With a shift of 20: $40/80 = 0.5$, yes.)

**5. Find the leak.** A team cuts one long recording into windows of 16 frames with a step of 8. They split the windows at random and report 98%. Name two leaks. (Answer: neighbouring windows share 8 frames, so the same frames are on both sides. And everything comes from one recording, so the test says nothing about another camera or day.)

## Check yourself

<details>
<summary>Why can frame averaging not tell opening from closing?</summary>

Both clips contain the same frames, and an average does not depend on their order. The scores are equal for any weights.
</details>

<details>
<summary>Why are inflated weights divided by the number of frames?</summary>

So that a video in which nothing moves gives the same answer as the single picture did in the 2D network.
</details>

<details>
<summary>Your tracker gives one person five numbers. What do you check?</summary>

The frame rate, whether it guesses the next position, the patience, and whether weak boxes are deleted when the person is half hidden.
</details>

## Summary

- Averaging frames is the baseline. It is blind to order, and for many tasks that does not matter. Find out for yours.
- A 3D kernel sees motion as a slanted line in space and time. Flow writes motion down as two numbers per pixel.
- Attention over all space and time is too expensive. Divide it, and give it the time.
- Tracking is detecting, guessing and joining. The frame rate often decides.
- Split by video before you cut clips, and count videos, not clips.

**Next: [5.28 A Vision Model in Use](28-vision-in-use.md).** So far our pictures came from a folder. Now they come from a camera, ten every second, and a model with a good test score is wrong all morning.

## Further reading

- Carreira and Zisserman, [*Quo Vadis, Action Recognition?*](https://arxiv.org/abs/1705.07750) (2017). Five designs side by side, and the inflation trick.
- Bertasius and others, [*Is Space-Time Attention All You Need for Video Understanding?*](https://arxiv.org/abs/2102.05095) (2021). TimeSformer. Table 1 is worth ten minutes.
- Zhang and others, [*ByteTrack*](https://arxiv.org/abs/2110.06864) (2021). Short, with clear pseudocode.
