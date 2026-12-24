"""Lesson 6.30: a block allocator for the KV cache. The full random test has not been run yet.

python code/paging_lab.py           # the sums of the lesson, the small tests, then the long random test
python code/paging_lab.py --ops 500 # a shorter random test

No model runs here. Where a real server stores a key and a value, we store a fingerprint of the
whole text up to that token. Keys and values also depend on all the text before them, so a block
that is shared wrongly gives a wrong fingerprint, and the tests see it.
"""
import argparse
import hashlib
import logging
import random
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


class OutOfBlocks(Exception):
    """No block is free. A real server now pushes a request out (preemption)."""


def fingerprint(before, token):
    return hashlib.sha256(f"{before}|{token}".encode()).hexdigest()


@dataclass
class Sequence:
    table: list[int] = field(default_factory=list)    # block table: which block holds tokens 0..B-1, and so on
    length: int = 0
    mark: str = ""                                    # fingerprint of all tokens so far


class BlockPool:
    def __init__(self, n_blocks, size):
        self.size = size
        self.slots = [[] for _ in range(n_blocks)]
        self.refs = [0] * n_blocks                    # how many sequences use the block
        self.key = [None] * n_blocks                  # set when the block is full and can be found again
        self.cached = {}                              # key -> block
        self.free = OrderedDict.fromkeys(range(n_blocks))   # blocks with refs 0, next to be reused first

    # ---- single blocks

    def _take(self):
        if not self.free:
            raise OutOfBlocks
        block, _ = self.free.popitem(last=False)
        if self.key[block] is not None:               # forget what it held
            del self.cached[self.key[block]]
            self.key[block] = None
        self.slots[block], self.refs[block] = [], 1
        return block

    def _hold(self, block):
        self.free.pop(block, None)                    # it may be waiting there with refs 0
        self.refs[block] += 1

    def _release(self, block):
        self.refs[block] -= 1
        if self.refs[block] == 0:
            self.free[block] = None                   # to the back of the queue
            if self.key[block] is None:
                self.free.move_to_end(block, last=False)    # nobody can find it: reuse it first

    # ---- sequences

    def start(self, tokens):
        """Return (sequence, number of tokens found in the cache)."""
        marks, mark = [], ""
        for token in tokens:
            mark = fingerprint(mark, token)
            marks.append(mark)
        seq = Sequence()
        # the last token is never taken from the cache: we must run it to get the next-token scores
        for b in range((len(tokens) - 1) // self.size):
            block = self.cached.get(marks[(b + 1) * self.size - 1])
            if block is None:
                break
            self._hold(block)
            seq.table.append(block)
        found = len(seq.table) * self.size
        seq.length, seq.mark = found, marks[found - 1] if found else ""
        try:
            for mark in marks[found:]:
                self._write(seq, mark)
        except OutOfBlocks:
            self.finish(seq)
            raise
        return seq, found

    def append(self, seq, token):
        self._write(seq, fingerprint(seq.mark, token))

    def _write(self, seq, mark):
        at = seq.length % self.size
        if at == 0:
            seq.table.append(self._take())
        elif self.refs[seq.table[-1]] > 1:            # copy on write
            old, new = seq.table[-1], self._take()
            self.slots[new] = self.slots[old][:at]
            self._release(old)
            seq.table[-1] = new
        block = seq.table[-1]
        self.slots[block].append(mark)
        seq.length, seq.mark = seq.length + 1, mark
        if at == self.size - 1 and mark not in self.cached:
            self.cached[mark], self.key[block] = block, mark

    def fork(self, seq):
        """A second sequence with the same text. Copies the table, not the blocks."""
        for block in seq.table:
            self._hold(block)
        return Sequence(list(seq.table), seq.length, seq.mark)

    def finish(self, seq):
        for block in reversed(seq.table):             # the end of a text goes first, so it is evicted first
            self._release(block)
        seq.table, seq.length, seq.mark = [], 0, ""

    def used(self):
        return sum(r > 0 for r in self.refs)


# ---------------------------------------------------------------- sums on paper

def paged_slots(lengths, size):
    return sum(-(-n // size) * size for n in lengths)


def chunk_plan(prompt, writing, budget):
    """Prompt tokens read in each step, when `writing` requests each take one token of the budget."""
    if writing >= budget:
        raise ValueError("no room for the prompt")
    plan = []
    while prompt:
        plan.append(min(prompt, budget - writing))
        prompt -= plan[-1]
    return plan


# ---------------------------------------------------------------- tests

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")


def verify(pool, live):
    """`live` is a list of (sequence, its tokens). Check every rule the pool must keep."""
    for seq, tokens in live:
        stored = [m for block in seq.table for m in pool.slots[block]]
        mark, want = "", []
        for token in tokens:
            mark = fingerprint(mark, token)
            want.append(mark)
        require(stored[:seq.length] == want and seq.length == len(tokens), "a sequence reads back its own text")
    uses = Counter(block for seq, _ in live for block in seq.table)
    require(all(pool.refs[b] == uses[b] for b in range(len(pool.refs))), "counts match the tables")
    require(set(pool.free) == {b for b, r in enumerate(pool.refs) if r == 0}, "free means unused")
    require(all(pool.key[b] == k and pool.slots[b][-1] == k and len(pool.slots[b]) == pool.size
                for k, b in pool.cached.items()), "only full blocks can be found")


def small_tests():
    require(3 * 512 == 1536 and paged_slots([100, 37, 250], 16) == 416, "reserving against pages")

    pool, system = BlockPool(64, 16), list(range(40))
    live, found = [], []
    for user in range(3):
        tokens = system + [1000 + user] * 10
        seq, hit = pool.start(tokens)
        live.append((seq, tokens))
        found.append(hit)
    require(found == [0, 32, 32] and pool.used() == 8, "three requests share a system prompt")
    verify(pool, live)

    pool = BlockPool(64, 16)
    a, _ = pool.start(list(range(37)))
    b = pool.fork(a)
    require(pool.used() == 3, "a fork copies nothing")
    pool.append(a, 7)
    require(pool.used() == 4 and a.table[:2] == b.table[:2] and a.table[2] != b.table[2], "first write copies")
    last = b.table[2]
    pool.append(b, 8)
    require(pool.used() == 4 and b.table[2] == last, "second write does not")
    verify(pool, [(a, list(range(37)) + [7]), (b, list(range(37)) + [8])])

    pool = BlockPool(4, 4)
    seq, _ = pool.start(list(range(12)))
    pool.finish(seq)
    other, _ = pool.start([50] * 8)                   # needs two blocks: the empty one and one cached one
    pool.finish(other)
    again, hit = pool.start(list(range(8)) + [99])
    require(hit == 8, "the end of the old text was evicted, its beginning was kept")

    require(chunk_plan(1200, 3, 512) == [509, 509, 182], "chunks fill the budget")
    log.info("small tests passed")


def random_test(ops, seed):
    """Thousands of random actions on a pool that is too small, checked after each one."""
    rng = random.Random(seed)
    pool, live, reused, pushed_out = BlockPool(24, 4), [], 0, 0
    openings = [[rng.randrange(3) for _ in range(12)] for _ in range(3)]
    for _ in range(ops):
        action = rng.choice(["start", "append", "append", "append", "append", "fork", "finish"])
        try:
            if action == "start":
                tokens = rng.choice(openings) + [rng.randrange(3) for _ in range(rng.randrange(6))]
                seq, hit = pool.start(tokens)
                live.append((seq, tokens))
                reused += hit
            elif live and action == "append":
                seq, tokens = rng.choice(live)
                token = rng.randrange(3)
                pool.append(seq, token)
                tokens.append(token)
            elif live and action == "fork":
                seq, tokens = rng.choice(live)
                live.append((pool.fork(seq), list(tokens)))
            elif live:
                pool.finish(live.pop(rng.randrange(len(live)))[0])
        except OutOfBlocks:
            pool.finish(live.pop(rng.randrange(len(live)))[0])
            pushed_out += 1
        verify(pool, live)
    log.info("random test, seed %d: passed, %d tokens reused, %d requests pushed out", seed, reused, pushed_out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", type=int, default=20_000)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    small_tests()
    for s in range(args.seeds):
        random_test(args.ops, s)
