"""Lab for lesson 3.25: a B+ tree that counts the pages it visits. Run at full size on 23 December 2026; the lesson quotes no results."""
import random
import statistics
import time
from bisect import bisect_left, bisect_right, insort

from shop_data import load_sqlite, make_shop

ROWS_PER_PAGE = 50          # table rows on one page, as in the lesson


# ---------- 1. The tree ----------
class Page:
    def __init__(self, keys, values=None, children=None, next_leaf=None):
        self.keys = keys
        self.values = values            # leaf pages only
        self.children = children        # inner pages only
        self.next_leaf = next_leaf      # leaf pages only


class BPlusTree:
    """Unique keys in order. For repeated values, use (value, row id) as the key."""

    def __init__(self, capacity=100):
        if capacity < 3:
            raise ValueError("capacity must be at least 3")
        self.capacity = capacity
        self.root = Page([], values=[])
        self.height = 1
        self.visits = 0                 # pages looked at since the last reset

    def _leaf_for(self, key):
        """Walk from the root to the leaf where the key belongs."""
        page, path = self.root, []
        self.visits += 1
        while page.children is not None:
            slot = bisect_right(page.keys, key)
            path.append((page, slot))
            page = page.children[slot]
            self.visits += 1
        return page, path

    def lookup(self, key):
        leaf, _ = self._leaf_for(key)
        i = bisect_left(leaf.keys, key)
        if i < len(leaf.keys) and leaf.keys[i] == key:
            return leaf.values[i]
        return None

    def range(self, low, high):
        """Yield (key, value) for low <= key < high, in order."""
        leaf, _ = self._leaf_for(low)
        i = bisect_left(leaf.keys, low)
        while True:
            for key, value in zip(leaf.keys[i:], leaf.values[i:]):
                if key >= high:
                    return
                yield key, value
            if leaf.next_leaf is None:
                return
            leaf, i = leaf.next_leaf, 0
            self.visits += 1

    def insert(self, key, value):
        leaf, path = self._leaf_for(key)
        i = bisect_left(leaf.keys, key)
        if i < len(leaf.keys) and leaf.keys[i] == key:
            raise ValueError(f"key already present: {key!r}")
        leaf.keys.insert(i, key)
        leaf.values.insert(i, value)

        page = leaf
        while len(page.keys) > self.capacity:
            separator, right = self._split(page)
            if not path:                # the root itself was split
                self.root = Page([separator], children=[page, right])
                self.height += 1
                return
            page, slot = path.pop()
            page.keys.insert(slot, separator)
            page.children.insert(slot + 1, right)

    @staticmethod
    def _split(page):
        """Move the upper half to a new page. Return the separator and the new page."""
        mid = len(page.keys) // 2
        if page.children is None:       # leaf: the separator is copied up
            right = Page(page.keys[mid:], values=page.values[mid:], next_leaf=page.next_leaf)
            separator = right.keys[0]
            page.values = page.values[:mid]
            page.next_leaf = right
        else:                           # inner page: the separator moves up
            separator = page.keys[mid]
            right = Page(page.keys[mid + 1:], children=page.children[mid + 1:])
            page.children = page.children[:mid + 1]
        page.keys = page.keys[:mid]
        return separator, right

    def leaves(self):
        page = self.root
        while page.children is not None:
            page = page.children[0]
        while page is not None:
            yield page
            page = page.next_leaf


# ---------- 2. Is it correct? ----------
def check_against_sorted_list(n=2000, seed=7):
    """Tiny pages force many splits. A sorted list is slow, but easy to trust."""
    rng = random.Random(seed)
    for capacity in (3, 4, 5, 100):
        tree, truth = BPlusTree(capacity), []
        for key in rng.sample(range(10 * n), n):
            tree.insert(key, -key)
            insort(truth, key)
        assert [k for page in tree.leaves() for k in page.keys] == truth
        present = set(truth)
        for key in range(-1, 10 * n + 1):
            assert tree.lookup(key) == (-key if key in present else None)
        for _ in range(300):
            low, high = sorted(rng.choices(range(-5, 10 * n + 5), k=2))
            expected = truth[bisect_left(truth, low):bisect_left(truth, high)]
            assert [k for k, _ in tree.range(low, high)] == expected


# ---------- 3. Pages read as the table grows ----------
def growth(sizes=(1_000, 10_000, 100_000, 1_000_000), seed=7):
    for n in sizes:
        rng = random.Random(seed)
        keys = list(range(n))
        rng.shuffle(keys)
        tree = BPlusTree()
        for key in keys:
            tree.insert(key, key)
        tree.visits = 0
        for key in rng.sample(range(n), 100):
            assert tree.lookup(key) == key
        scan = -(-n // ROWS_PER_PAGE)
        print(f"rows {n:>9,}  height {tree.height}  index + row {tree.visits / 100 + 1:.1f}"
              f"  full scan {scan:,}")


def insert_order(n=100_000, seed=7):
    """How full are the leaves after sorted and after shuffled inserts?"""
    shuffled = list(range(n))
    random.Random(seed).shuffle(shuffled)
    for name, keys in [("sorted", range(n)), ("shuffled", shuffled)]:
        tree = BPlusTree()
        for key in keys:
            tree.insert(key, key)
        n_leaves = sum(1 for _ in tree.leaves())
        print(f"{name:<9} leaves {n_leaves:,}  filled {n / (n_leaves * tree.capacity):.0%}")


# ---------- 4. The same ideas in SQLite ----------
def show_plan(db, title, sql):
    print(f"\n{title}\n  {sql}")
    for row in db.execute("EXPLAIN QUERY PLAN " + sql):
        print("  ->", row[3])


def sqlite_plans(db):
    one = "SELECT * FROM orders WHERE customer_id = 7"
    before = sorted(db.execute(one), key=str)
    show_plan(db, "No index", one)

    db.execute("CREATE INDEX orders_customer ON orders(customer_id)")
    show_plan(db, "Index on customer_id", one)
    assert sorted(db.execute(one), key=str) == before     # faster, never different
    show_plan(db, "Arithmetic on the column", one.replace("customer_id =", "customer_id + 0 ="))

    db.execute("DROP INDEX orders_customer")
    db.execute("CREATE INDEX orders_customer_day ON orders(customer_id, ordered_on)")
    show_plan(db, "Composite, both columns",
              one + " AND ordered_on >= '2026-06-01'")
    show_plan(db, "Composite, second column only",
              "SELECT * FROM orders WHERE ordered_on = '2026-06-01'")
    show_plan(db, "Composite, already in order", one + " ORDER BY ordered_on")
    show_plan(db, "Covering",
              "SELECT customer_id, ordered_on FROM orders WHERE customer_id = 7")

    db.execute("CREATE INDEX orders_day ON orders(ordered_on)")
    show_plan(db, "Month by function",
              "SELECT * FROM orders WHERE substr(ordered_on, 1, 7) = '2026-06'")
    show_plan(db, "Month by range",
              "SELECT * FROM orders WHERE ordered_on >= '2026-06-01' AND ordered_on < '2026-07-01'")


# ---------- 5. What writes pay ----------
def write_cost(orders, repeats=5):
    """Median insert time and database size with 0, 1 and 4 extra indexes."""
    columns = ["customer_id", "ordered_on", "status", "updated_at"]
    for n_indexes in (0, 1, 4):
        times = []
        for _ in range(repeats):
            db = load_sqlite({"orders": orders[:1]})
            db.execute("DELETE FROM orders")
            for column in columns[:n_indexes]:
                db.execute(f"CREATE INDEX by_{column} ON orders({column})")
            db.commit()
            start = time.perf_counter()
            db.executemany("INSERT INTO orders VALUES (:order_id, :customer_id, :ordered_on,"
                           " :status, :ordered_at, :updated_at)", orders)
            db.commit()
            times.append(time.perf_counter() - start)
            pages = db.execute("PRAGMA page_count").fetchone()[0]
            db.close()
        print(f"indexes {n_indexes}  median {statistics.median(times) * 1000:.1f} ms  pages {pages}")


def main():
    check_against_sorted_list()
    print("The tree agrees with a sorted list.\n")
    growth()
    print()
    insert_order()
    shop = make_shop()
    sqlite_plans(load_sqlite(shop))
    print()
    write_cost(make_shop(n_orders=50_000)["orders"])


if __name__ == "__main__":
    main()
