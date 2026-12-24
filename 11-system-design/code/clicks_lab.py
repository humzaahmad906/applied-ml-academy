"""Not run yet at its full size. What clicks say about quality when position decides who is seen.

uv pip install numpy
python code/clicks_lab.py

Tried only with a few topics and few page views to check that the code works.
No result from this file is quoted in the lesson. No GPU, no downloads.
"""
import numpy as np

TOPICS = 200                    # each topic has its own page
SLOTS = 10                      # articles on each page
VIEWS = (100, 500, 3000)        # page views per topic
SHARES = (0.01, 0.05, 0.20)     # share of page views in random order
SEEDS = range(20)


def looking(slots, steepness=1.0):
    """Chance that a reader looks at each place: 1 at the top, then 1/2, 1/3 ... if steepness is 1."""
    return 1 / np.arange(1, slots + 1) ** steepness


def make_topics(topics, slots, seed, guess=0.15):
    """True quality of each article, and the order in which the old ranker shows them."""
    rng = np.random.default_rng(seed)
    quality = rng.uniform(0.05, 0.6, size=(topics, slots))
    order = np.argsort(-(quality + rng.normal(0, guess, quality.shape)), axis=1)
    return quality, order


def make_log(quality, order, look, views, share, seed):
    """Simulates page views. A click needs two things: the reader looks, and the reader likes it.
    Returns (shown, clicked, shuffled): shown[t, v, k] is the article at place k in view v of
    topic t, and shuffled[t, v] says that this view used a random order."""
    rng = np.random.default_rng(seed)
    topics, slots = quality.shape
    shuffled = rng.random((topics, views)) < share
    shown = np.repeat(order[:, None, :], views, axis=1)
    if shuffled.any():
        shown[shuffled] = rng.permuted(shown[shuffled], axis=1)
    chance = np.take_along_axis(np.repeat(quality[:, None, :], views, axis=1), shown, axis=2)
    return shown, rng.random(shown.shape) < chance * look, shuffled


def click_rates(shown, clicked, look=None, floor=0.0, keep=None):
    """Clicks per view for each article of each topic. With `look`, every click counts as
    1 / (chance that its place is looked at). `floor` is the smallest chance we divide by.
    keep[t, v] selects page views. NaN if an article was never shown."""
    topics, views, slots = shown.shape
    weight = np.ones(slots) if look is None else 1 / np.maximum(look, floor)
    use = np.ones((topics, views), bool) if keep is None else keep
    cell = (np.arange(topics)[:, None, None] * slots + shown)[use].ravel()
    seen = np.bincount(cell, minlength=topics * slots)
    total = np.bincount(cell, weights=(clicked * weight)[use].ravel(), minlength=topics * slots)
    rate = np.divide(total, seen, out=np.full(len(seen), np.nan), where=seen > 0)
    return rate.reshape(topics, slots)


def estimate_look(clicked, shuffled):
    """Looking chances from the shuffled views only, with the top place set to 1.
    There every place gets a fair mix of articles, so only the place can explain the difference."""
    per_place = clicked[shuffled].mean(axis=0)
    if per_place[0] == 0:
        raise ValueError("no click at the top place: collect more shuffled views")
    return per_place / per_place[0]


def page_value(quality, order, look):
    """Expected clicks per page view. Uses the truth, so it exists only in a simulation."""
    return (np.take_along_axis(quality, order, axis=1) * look).sum(axis=1).mean()


def reorder(rate):
    """Best first. An article without an estimate goes to the end."""
    return np.argsort(-np.nan_to_num(rate, nan=-1.0), axis=1, kind="stable")


def one_run(views, share, seed, topics=TOPICS, slots=SLOTS):
    """Value of the page under each way of learning, as a share of the best possible page."""
    look = looking(slots)
    quality, order = make_topics(topics, slots, seed)
    shown, clicked, shuffled = make_log(quality, order, look, views, share, seed + 1000)
    rates = {
        "raw clicks": click_rates(shown, clicked),
        "corrected, true chances": click_rates(shown, clicked, look),
        "corrected, true, floor 0.2": click_rates(shown, clicked, look, floor=0.2),
        "corrected, too steep": click_rates(shown, clicked, looking(slots, 2.0)),
        "corrected, too flat": click_rates(shown, clicked, looking(slots, 0.5)),
    }
    if shuffled.any() and clicked[shuffled][:, 0].any():
        guess = np.maximum(estimate_look(clicked, shuffled), 0.01)
        rates["corrected, estimated chances"] = click_rates(shown, clicked, guess)
        rates["shuffled views only, raw"] = click_rates(shown, clicked, keep=shuffled)
    top = page_value(quality, np.argsort(-quality, axis=1), look)
    result = {"old order, nothing learned": page_value(quality, order, look) / top}
    result |= {name: page_value(quality, reorder(rate), look) / top for name, rate in rates.items()}
    mixed = quality.mean(axis=1, keepdims=True) * look
    result["price: a shuffled view is worth"] = mixed.sum(axis=1).mean() / top
    return result


def main(views=VIEWS, shares=SHARES, seeds=SEEDS, topics=TOPICS):
    middle = shares[len(shares) // 2]
    plans = [(v, middle) for v in views] + [(views[1], s) for s in shares if s != middle]
    for v, share in plans:
        runs = [one_run(v, share, s, topics) for s in seeds]
        print(f"\n{v} views per topic, {share:.0%} shuffled. Share of the best page: "
              "mean (lowest to highest seed)")
        for name in runs[0]:
            x = np.array([r[name] for r in runs if name in r])
            print(f"  {name:34}{x.mean():.3f}  ({x.min():.3f} to {x.max():.3f})")


if __name__ == "__main__":
    main()
