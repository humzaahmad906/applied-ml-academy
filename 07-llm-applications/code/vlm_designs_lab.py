"""Other ways to build a vision model. Checked on toy input only: it has NOT BEEN RUN YET with a real model.

uv pip install torch
python code/vlm_designs_lab.py pool     # learned queries: shapes, and the fixed number of tokens
python code/vlm_designs_lab.py cross    # a gated cross-attention block, and the cost against tokens in the prompt
python code/vlm_designs_lab.py sigmoid  # the sigmoid loss against the softmax loss on the table of lesson 7.22
python code/vlm_designs_lab.py boxes    # a box through resizing and padding, and back
python code/vlm_designs_lab.py video    # frames, sizes and tokens for clips of several lengths

No model is downloaded. Everything works on random or tiny inputs.
"""
import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. A fixed number of tokens from learned queries ----------
class QueryPool(nn.Module):
    """(batch, any number of patches, d_vision) to (batch, n_queries, d_text)."""

    def __init__(self, n_queries=64, d_vision=768, d_text=576, heads=8, layers=2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_queries, d_vision) * 0.02)
        self.layers = nn.ModuleList(nn.ModuleDict({
            "norm_q": nn.LayerNorm(d_vision),
            "norm_x": nn.LayerNorm(d_vision),
            "attn": nn.MultiheadAttention(d_vision, heads, batch_first=True),
            "mlp": nn.Sequential(nn.LayerNorm(d_vision), nn.Linear(d_vision, 4 * d_vision),
                                 nn.GELU(), nn.Linear(4 * d_vision, d_vision)),
        }) for _ in range(layers))
        self.out = nn.Linear(d_vision, d_text)

    def forward(self, patches):
        q = self.queries.expand(len(patches), -1, -1)               # the same questions for every picture
        for layer in self.layers:
            x = layer["norm_x"](patches)
            q = q + layer["attn"](layer["norm_q"](q), x, x, need_weights=False)[0]
            q = q + layer["mlp"](q)
        return self.out(q)


# ---------- 2. Cross-attention inside the language model ----------
class GatedCrossAttention(nn.Module):
    """Text reads the picture. Text keeps its shape, and at the start of training nothing changes."""

    def __init__(self, d_text=576, d_image=768, heads=8):
        super().__init__()
        self.norm = nn.LayerNorm(d_text)
        self.attn = nn.MultiheadAttention(d_text, heads, kdim=d_image, vdim=d_image, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, text, image):
        found = self.attn(self.norm(text), image, image, need_weights=False)[0]
        return text + torch.tanh(self.gate) * found


def fusion_cost(image_tokens, text_tokens, layers=40, cross_layers=8):
    """Attention pairs for reading the prompt, places used in the row, and stored key-value entries."""
    def causal(n):
        return n * (n + 1) // 2                                     # each token looks at itself and all before it
    row = image_tokens + text_tokens
    return {
        "in the prompt": {"pairs": layers * causal(row), "row": row, "cache": layers * row},
        "cross-attention": {"pairs": layers * causal(text_tokens) + cross_layers * text_tokens * image_tokens,
                            "row": text_tokens,
                            "cache": layers * text_tokens + cross_layers * image_tokens},
    }


# ---------- 3. The sigmoid loss ----------
def sigmoid_loss(scores, scale, bias):
    """scores[i, j] is the cosine of image i and caption j. Right pairs are on the diagonal."""
    logits = scale * scores + bias
    sign = 2 * torch.eye(len(scores), device=scores.device) - 1     # +1 for a right pair, -1 for a wrong one
    return -F.logsigmoid(sign * logits).sum() / len(scores)


def softmax_loss(scores, scale):
    """The loss of lesson 7.22, from a table of cosines."""
    right = torch.arange(len(scores), device=scores.device)
    logits = scale * scores
    return (F.cross_entropy(logits, right) + F.cross_entropy(logits.T, right)) / 2


# ---------- 4. Boxes: (x1, y1, x2, y2), in pixels of the original picture unless a name says otherwise ----------
def letterbox(width, height, side):
    """Shrink to fit a square and centre it. Returns the scale and the padding on the left and at the top."""
    scale = min(side / width, side / height)
    return scale, (side - width * scale) / 2, (side - height * scale) / 2


def box_to_original(box, width, height, side=None, grid=1000, y_first=False):
    """From a model's box on a 0..grid scale to pixels of the original.

    side=None: the picture was only resized, so each axis scales by itself.
    side=640:  the picture was resized and padded to a square of 640, and the scale covers the padding too.
    y_first:   the model writes y1, x1, y2, x2.
    """
    if y_first:
        box = [box[1], box[0], box[3], box[2]]
    if side is None:
        out = [v / grid * full for v, full in zip(box, (width, height, width, height))]
    else:
        scale, left, top = letterbox(width, height, side)
        out = [(v / grid * side - pad) / scale for v, pad in zip(box, (left, top, left, top))]
    limits = (width, height, width, height)
    return [min(max(v, 0), full) for v, full in zip(out, limits)]


def box_to_model(box, width, height, side=None, grid=1000, y_first=False):
    """The way back: needed for training answers, and to test box_to_original."""
    if side is None:
        out = [v / full * grid for v, full in zip(box, (width, height, width, height))]
    else:
        scale, left, top = letterbox(width, height, side)
        out = [(v * scale + pad) / side * grid for v, pad in zip(box, (left, top, left, top))]
    return [out[1], out[0], out[3], out[2]] if y_first else out


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    both = w * h
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def rank_box_formats(answers, truths, sizes, side):
    """Mean IoU of the same answers under each reading. Use it on drawings whose boxes you know."""
    result = {}
    for name, pad in (("resized only", None), ("padded", side)):
        for order in ("x first", "y first"):
            scores = [iou(box_to_original(a, w, h, pad, y_first=order == "y first"), t)
                      for a, t, (w, h) in zip(answers, truths, sizes)]
            result[f"{name}, {order}"] = sum(scores) / len(scores)
    return sorted(result.items(), key=lambda kv: -kv[1])


# ---------- 5. Video ----------
def video_plan(seconds, width, height, fps=2, max_frames=768, cell=32, group=2, max_pixels=25_165_824):
    """Frames, frame size and tokens, after the sampling and resizing rules of Qwen3-VL.

    cell: pixels on each side of one token. group: frames that share one set of tokens.
    max_pixels: the budget for all frames together, from the 2B model's video_preprocessor_config.json.
    Leaves out the timestamp and marker tokens, and the rule for very small videos.
    """
    frames = min(max(int(seconds * fps), 4), max_frames)
    even = math.ceil(frames / group) * group
    w, h = round(width / cell) * cell, round(height / cell) * cell
    if even * w * h > max_pixels:
        shrink = math.sqrt(even * width * height / max_pixels)
        w = max(cell, math.floor(width / shrink / cell) * cell)
        h = max(cell, math.floor(height / shrink / cell) * cell)
    return {"frames": frames, "gap": seconds / (frames - 1), "width": w, "height": h,
            "tokens": even // group * (w // cell) * (h // cell)}


def chance_seen(event_seconds, gap, frames_needed=1):
    """Chance that an event at a random moment covers at least this many evenly spaced frames."""
    return min(1.0, max(0.0, event_seconds / gap - (frames_needed - 1)))


# ---------- The parts ----------
def part_pool():
    pool = QueryPool()
    for n in (196, 1024, 4096):
        out = pool(torch.randn(2, n, 768))
        assert out.shape == (2, 64, 576)
        print(f"{n:5} patches in, {out.shape[1]} tokens out, each of {out.shape[2]} numbers")
    print("learned numbers:", sum(p.numel() for p in pool.parameters()))


def part_cross():
    block, text, image = GatedCrossAttention(), torch.randn(2, 100, 576), torch.randn(2, 832, 768)
    out = block(text, image)
    assert out.shape == text.shape and torch.equal(out, text)       # gate 0: the language model is untouched
    print("text in and out:", tuple(text.shape), tuple(out.shape))
    for v, t in ((832, 100), (64, 100), (832, 2000)):
        print(f"{v} image tokens, {t} text tokens")
        for name, cost in fusion_cost(v, t).items():
            print(f"  {name:16}", cost)


def part_sigmoid():
    table = torch.tensor([[0.9, 0.7], [0.5, 0.6]])
    for shift in (0.0, -0.3):
        print(f"cosines moved by {shift}: softmax {softmax_loss(table + shift, 10):.3f}, "
              f"sigmoid {sigmoid_loss(table + shift, 10, -7):.3f}")


def part_boxes():
    width, height, side = 1600, 1200, 640
    for true in ([400, 280, 800, 680], [400, 40, 800, 140]):
        answer = box_to_model(true, width, height, side)
        back = box_to_original(answer, width, height, side)
        assert all(abs(a - b) < 1e-6 for a, b in zip(back, true))
        wrong = box_to_original(answer, width, height)
        print("model writes", answer, "| padding removed", back, "| padding forgotten", wrong,
              f"| IoU {iou(true, wrong):.2f}")


def part_video():
    for seconds in (10, 60, 600, 3600):
        plan = video_plan(seconds, 640, 480)
        print(f"{seconds:5} s", plan, f"| chance to see a 1 s event: {chance_seen(1, plan['gap']):.2f}")


PARTS = {"pool": part_pool, "cross": part_cross, "sigmoid": part_sigmoid, "boxes": part_boxes, "video": part_video}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=PARTS)
    torch.manual_seed(0)
    PARTS[parser.parse_args().part]()
