"""Lab for lesson 7.24 (speech). The toy parts were checked on the CPU. `real` has NOT BEEN RUN YET with a trained model or real speech.

uv pip install numpy torch            # `real` also needs: transformers
python code/speech_lab.py sound         # shifted tones, aliasing, a spectrum by hand
python code/speech_lab.py mel           # the mel scale, filters and the shape of a spectrogram
python code/speech_lab.py ctc           # all paths against the forward sum, and against PyTorch
python code/speech_lab.py wer           # word errors, pooled scores, words that matter
python code/speech_lab.py codec         # audio tokens from stacked codebooks
python code/speech_lab.py silence DIR   # writes test clips without any speech into DIR
python code/speech_lab.py real DIR      # scores a speech model on your clips, downloads the model

DIR for `real` holds pairs: 01.wav (16 kHz, one channel, 16 bit) and 01.txt with the true words.
An empty .txt means that nobody speaks. Nothing here opens a microphone or a loudspeaker.
"""
import argparse
import itertools
import math
import wave
from pathlib import Path

import numpy as np

RATE = 16_000


# ---------- 1. Sound as numbers ----------
def tone(freq, seconds, rate=RATE, delay=0.0):
    t = np.arange(round(seconds * rate)) / rate
    return np.sin(2 * np.pi * freq * (t - delay))


def spectrum(x):
    """Strength of every frequency: how well the piece matches a cosine and a sine of that frequency."""
    n = np.arange(len(x))
    out = []
    for k in range(len(x) // 2 + 1):
        c = np.sum(x * np.cos(2 * np.pi * k * n / len(x)))
        s = np.sum(x * np.sin(2 * np.pi * k * n / len(x)))
        out.append(math.hypot(c, s))
    return np.array(out)


# ---------- 2. The mel spectrogram ----------
def to_mel(hz):
    return 2595 * np.log10(1 + np.asarray(hz) / 700)


def to_hz(mel):
    return 700 * (10 ** (np.asarray(mel) / 2595) - 1)


def mel_filters(n_mels, n_fft, rate=RATE):
    """(n_mels, n_fft // 2 + 1). Each row is a triangle. The centres are evenly spaced in mels."""
    edges = to_hz(np.linspace(0, to_mel(rate / 2), n_mels + 2))
    freqs = np.arange(n_fft // 2 + 1) * rate / n_fft
    rows = []
    for left, centre, right in zip(edges, edges[1:], edges[2:]):
        up = (freqs - left) / (centre - left)
        down = (right - freqs) / (right - centre)
        rows.append(np.clip(np.minimum(up, down), 0, None))
    return np.array(rows)


def log_mel(x, rate=RATE, window=400, hop=160, n_mels=80):
    """(n_mels, frames). 400 samples are 25 ms and 160 samples are 10 ms at 16,000 samples per second."""
    shape = np.hanning(window)                                          # fade each piece in and out
    pieces = [x[i:i + window] * shape for i in range(0, len(x) - window + 1, hop)]
    power = np.abs(np.fft.rfft(pieces)) ** 2                            # fast version of spectrum(), squared
    return np.log10(np.maximum(power @ mel_filters(n_mels, window, rate).T, 1e-10)).T


# ---------- 3. CTC ----------
def collapse(path, blank=0):
    """Merge repeats, then drop blanks."""
    merged = [s for i, s in enumerate(path) if i == 0 or s != path[i - 1]]
    return [s for s in merged if s != blank]


def ctc_by_listing(probs, target):
    """Sum over every possible path. Only for tiny examples."""
    frames, symbols = probs.shape
    return sum(math.prod(probs[t, s] for t, s in enumerate(path))
               for path in itertools.product(range(symbols), repeat=frames) if collapse(path) == list(target))


def ctc_forward(probs, target, blank=0):
    """The same sum, frame by frame. row[j] = chance of standing at position j of  _ a _ b _"""
    states = [blank]
    for s in target:
        states += [s, blank]
    row = np.zeros(len(states))
    row[:2] = [probs[0, s] for s in states[:2]]
    for p in probs[1:]:
        new = np.zeros(len(states))
        for j, s in enumerate(states):
            come = row[j] + (row[j - 1] if j >= 1 else 0)
            if j >= 2 and s != blank and s != states[j - 2]:            # skip the blank between two letters
                come += row[j - 2]
            new[j] = come * p[s]
        row = new
    return row[-2:].sum()


# ---------- 4. Word error rate ----------
def words(text):
    return "".join(c if c.isalnum() or c in "' " else " " for c in text.lower()).split()


def errors(ref, hyp):
    """(substitutions, deletions, insertions) of one cheapest repair."""
    ref, hyp = words(ref), words(hyp)
    table = [[(j, 0, 0, j) for j in range(len(hyp) + 1)]]               # (total, S, D, I)
    for i, r in enumerate(ref, 1):
        row = [(i, 0, i, 0)]
        for j, h in enumerate(hyp, 1):
            t, s, d, n = table[-1][j - 1]
            change = (t, s, d, n) if r == h else (t + 1, s + 1, d, n)
            t, s, d, n = table[-1][j]
            drop = (t + 1, s, d + 1, n)
            t, s, d, n = row[-1]
            row.append(min(change, drop, (t + 1, s, d, n + 1), key=lambda cell: cell[0]))
        table.append(row)
    return table[-1][-1][1:]


def score(pairs):
    """All errors divided by all reference words. Clips without speech are counted apart."""
    spoken = [(r, h) for r, h in pairs if words(r)]
    silent = [h for r, h in pairs if not words(r)]
    total = sum(len(words(r)) for r, _ in spoken)
    return {"wer": sum(sum(errors(r, h)) for r, h in spoken) / total if total else None,
            "silent clips": len(silent), "silent clips with text": sum(bool(words(h)) for h in silent)}


# ---------- 5. Audio tokens ----------
def encode(value, books):
    """One index per codebook. Each book describes what the books before it left over."""
    codes, rest = [], value
    for book in books:
        i = int(np.argmin(np.abs(np.array(book) - rest)))
        codes.append(i)
        rest -= book[i]
    return codes


def decode(codes, books):
    return sum(book[i] for i, book in zip(codes, books))


# ---------- files ----------
def write_wav(path, x):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def read_wav(path):
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
            raise SystemExit(f"{path}: expected 16 kHz, one channel, 16 bit")
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768


# ---------- commands ----------
def run_sound():
    a, b = tone(500, 0.02), tone(500, 0.02, delay=0.001)
    print("similarity of a tone and the same tone 1 ms later:", round(float(a @ b / (a @ a)), 3))
    print("their strongest frequencies:", *(np.argmax(np.abs(np.fft.rfft(x))) * 50 for x in (a, b)), "Hz")
    x = np.array([0, 1, 0, -1, 0, 1, 0, -1])
    print("spectrum of the hand example:", spectrum(x).round(3))
    print("spectrum after a shift by one:", spectrum(np.roll(x, -1)).round(3))
    high, low = tone(5000, 0.01, rate=8000), tone(3000, 0.01, rate=8000)
    print("5000 Hz at 8000 samples per second equals minus 3000 Hz:", np.allclose(high, -low))


def run_mel():
    for hz in (0, 500, 1000, 4000, 7000, 8000):
        print(f"{hz:5} Hz = {float(to_mel(hz)):7.1f} mel")
    print("centres of 3 filters up to 4000 Hz:", to_hz(np.linspace(0, to_mel(4000), 5))[1:-1].round())
    m = log_mel(tone(1000, 1.0))
    print("one second:", RATE, "samples become a table of", m.shape, "(mel bands, frames)")
    print("strongest band for a 1000 Hz tone:", int(m.mean(axis=1).argmax()))


def run_ctc():
    probs = np.array([[.3, .6, .1], [.4, .3, .3], [.3, .1, .6]])        # columns: blank, h, i
    for path in itertools.product(range(3), repeat=3):
        if collapse(path) == [1, 2]:
            print("".join("_hi"[s] for s in path), round(math.prod(probs[t, s] for t, s in enumerate(path)), 3))
    print("listing:", round(ctc_by_listing(probs, [1, 2]), 6), " forward:", round(ctc_forward(probs, [1, 2]), 6))
    rng = np.random.default_rng(0)
    try:
        import torch
    except ImportError:
        raise SystemExit("uv pip install torch to compare with PyTorch")
    for target in ([1, 2], [1, 1], [2, 1, 1]):                          # with double letters
        p = rng.dirichlet(np.ones(3), size=7)
        loss = torch.nn.functional.ctc_loss(torch.tensor(p).log()[:, None], torch.tensor([target]),
                                            torch.tensor([7]), torch.tensor([len(target)]), reduction="sum")
        print(target, "same as listing:", math.isclose(ctc_by_listing(p, target), ctc_forward(p, target)),
              " same as PyTorch:", math.isclose(-math.log(ctc_forward(p, target)), loss.item(), rel_tol=1e-6))


def run_wer():
    ref = "Send fifteen boxes to dock four"
    for hyp in ("send fifty boxes to the dock four", "please send fifteen boxes to the dock four", "Send 15 boxes to dock 4"):
        s, d, i = errors(ref, hyp)
        print(f"{hyp!r}: S={s} D={d} I={i} WER={(s + d + i) / len(words(ref)):.3f}",
              " quantity right:", "fifteen" in words(hyp))
    print(score([("yes", "yeah"), ("one two three four five six seven eight nine", "one two three four five six seven eight nine"),
                 ("", "thank you")]))


def run_codec():
    books = [[-1, 0, 1], [-0.3, 0, 0.3], [-0.1, 0, 0.1]]
    codes = encode(0.83, books)
    print("0.83 becomes", codes, "and comes back as", round(decode(codes, books), 3))
    x = np.random.default_rng(0).uniform(-1, 1, 1000)
    for k in (1, 2, 3):
        print(k, "books, mean error:", round(float(np.mean([abs(v - decode(encode(v, books[:k]), books)) for v in x])), 4))


def run_silence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    clips = {"quiet": np.zeros(10 * RATE), "hiss": 0.01 * rng.normal(size=10 * RATE),
             "loud-hiss": 0.1 * rng.normal(size=10 * RATE), "hum": 0.1 * tone(100, 10)}
    for name, x in clips.items():
        write_wav(folder / f"no-speech-{name}.wav", x)
        (folder / f"no-speech-{name}.txt").write_text("")
    print("wrote", len(clips), "clips without speech to", folder)


def run_real(folder, model_name):
    try:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except ImportError:
        raise SystemExit("uv pip install torch transformers")
    files = sorted(Path(folder).glob("*.wav"))
    if not files:
        raise SystemExit(f"no .wav files in {folder}")
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name).eval()
    pairs = []
    for path in files:
        x = read_wav(path)
        if len(x) > 30 * RATE:
            raise SystemExit(f"{path}: cut it to 30 seconds or less")
        inputs = processor(x, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=200)
        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        pairs.append((path.with_suffix(".txt").read_text(), text))
        print(f"{path.name}\n  true: {pairs[-1][0].strip()!r}\n  read: {text!r}")
    print(score(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["sound", "mel", "ctc", "wer", "codec", "silence", "real"])
    parser.add_argument("folder", nargs="?")
    parser.add_argument("--model", default="openai/whisper-tiny.en")
    args = parser.parse_args()
    if args.part in ("silence", "real"):
        if not args.folder:
            parser.error(f"{args.part} needs a folder")
        run_silence(args.folder) if args.part == "silence" else run_real(args.folder, args.model)
    else:
        {"sound": run_sound, "mel": run_mel, "ctc": run_ctc, "wer": run_wer, "codec": run_codec}[args.part]()
