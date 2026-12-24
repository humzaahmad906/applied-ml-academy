"""Lab for lesson 8.29 (agents that use a screen). The real model and the browser part have not been run yet.

python code/screen_lab.py              a toy screen: five ways to click, six changes, no key needed
python code/screen_lab.py --aim        a simulation: how large may the aiming error be?
python code/screen_lab.py --browser    the same buttons on a local page in a hidden browser (needs playwright)
python code/screen_lab.py --real NAME  a real model works the toy screen through its tree

Nothing here touches your own screen, mouse or files, and no page is loaded from the internet.
"""
import argparse
import random
from collections import Counter

from agent_lab import real_model, run_agent

SCREEN = (2560, 1600)      # the real display, in pixels
IMAGE = (1280, 800)        # the size of the picture the model gets
AIM = (600, 410)           # where the button is in that picture
CHANGES = ["nothing", "moved", "other scale", "renamed", "no label", "drawn"]


# ---------------------------------------------------------------- the toy screen
def make_page():
    """One booking with two buttons, 24 pixels high, with a gap of 4. A box is (x, y, width, height)."""
    return {"size": SCREEN, "version": 0, "days": 4, "cancelled": False, "elements": [
        {"role": "button", "name": "Extend by a day", "box": (1100, 808, 200, 24),
         "does": "extend", "in_tree": True},
        {"role": "button", "name": "Cancel booking", "box": (1100, 836, 200, 24),
         "does": "cancel", "in_tree": True}]}


def change(page, kind):
    """Change how the page looks, never what the buttons do."""
    extend, cancel = page["elements"]
    if kind == "moved":                              # a message above disappears, all moves up by 28
        for element in (extend, cancel):
            x, y, w, h = element["box"]
            element["box"] = (x, y - 28, w, h)
    elif kind == "other scale":                      # the same page on a display of half the size
        page["size"] = (SCREEN[0] // 2, SCREEN[1] // 2)
        for element in (extend, cancel):
            element["box"] = tuple(v // 2 for v in element["box"])
    elif kind == "renamed":
        extend["name"] = "Add a day"
    elif kind == "no label":                         # icons without a text for screen readers
        extend["name"] = cancel["name"] = ""
    elif kind == "drawn":                            # painted on a canvas: pixels, but no elements
        extend["in_tree"] = cancel["in_tree"] = False
    if kind != "nothing":
        page["version"] += 1


def element_at(page, x, y):
    """The element under a point, or None."""
    for element in page["elements"]:
        left, top, w, h = element["box"]
        if left <= x < left + w and top <= y < top + h:
            return element
    return None


def press(page, x, y):
    """What a mouse click does: it hits whatever is there. It never reports a mistake."""
    element = element_at(page, x, y)
    if element is None:
        return
    if element["does"] == "extend":
        page["days"] += 1
    else:
        page["cancelled"] = True
    page["version"] += 1


def status(page):
    """The line of text the screen shows about the booking."""
    return "Cancelled" if page["cancelled"] else f"Days: {page['days']}"


# ---------------------------------------------------------------- from the picture to the screen
def to_screen(point, image, region):
    """Turn a point in the picture into real pixels. `region` is the part of the screen in the
    picture: (x, y, width, height). If the shapes differ, the picture has equal empty borders."""
    x0, y0, w, h = region
    scale = min(image[0] / w, image[1] / h)
    x = (point[0] - (image[0] - w * scale) / 2) / scale
    y = (point[1] - (image[1] - h * scale) / 2) / scale
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError(f"point {point} is outside the picture of the screen")
    return x0 + x, y0 + y


def centre(box):
    x, y, w, h = box
    return x + w / 2, y + h / 2


# ---------------------------------------------------------------- ways to click
def find(page, role, name):
    """Exactly one element with this role and name, or an error that says what is there."""
    tree = [e for e in page["elements"] if e["in_tree"]]
    hits = [e for e in tree if e["role"] == role and e["name"] == name]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} matches for {role} {name!r}. "
                         f"On the page: {[(e['role'], e['name']) for e in tree]}")
    return hits[0]


def look(page):
    """What the agent knows after one look: numbered boxes, and which version they belong to."""
    boxes = [e["box"] for e in page["elements"] if e["in_tree"]]
    return {"version": page["version"], "marks": dict(enumerate(boxes, 1))}


def click_pixel_fixed(page, seen):
    """Always doubles the point, because that was right on the first computer."""
    press(page, AIM[0] * 2, AIM[1] * 2)


def click_pixel(page, seen):
    """Works out the scale from the real sizes."""
    press(page, *to_screen(AIM, IMAGE, (0, 0, *page["size"])))


def click_pixel_checked(page, seen):
    """The same point, but asks first what is under it."""
    x, y = to_screen(AIM, IMAGE, (0, 0, *page["size"]))
    under = element_at(page, x, y)
    if under is None or not under["in_tree"] or under["name"] != "Extend by a day":
        raise ValueError("the element under the point is not the expected one")
    press(page, x, y)


def click_tree(page, seen):
    """Finds the button by role and name at the moment of the click."""
    press(page, *centre(find(page, "button", "Extend by a day")["box"]))


def click_mark(page, seen):
    """Says a number. The code knows the box. Old numbers are refused."""
    if seen["version"] != page["version"]:
        raise ValueError("the page changed after the numbers were drawn. Look again.")
    if 1 not in seen["marks"]:
        raise ValueError("there is no mark 1")
    press(page, *centre(seen["marks"][1]))           # the script always wants the first button


WAYS = {"pixel, fixed scale": click_pixel_fixed, "pixel": click_pixel,
        "pixel, checked": click_pixel_checked, "tree": click_tree, "marks": click_mark}


def outcome(page):
    """Reads the booking itself, not what anybody says about it."""
    if page["cancelled"]:
        return "WRONG ACTION"
    return "right" if page["days"] == 5 else "nothing happened"


def compare_ways():
    for kind in CHANGES:
        for way, click in WAYS.items():
            page = make_page()
            if kind != "moved":
                change(page, kind)
            seen = look(page)
            if kind == "moved":                      # the page moves between the look and the click
                change(page, kind)
            try:
                click(page, seen)
                result = outcome(page)
            except ValueError as error:
                result = f"refused: {error}"
            confirmed = status(page) == "Days: 5"    # the check after the action
            print(f"{kind:12} {way:19} check passed: {confirmed!s:5} {result}")


# ---------------------------------------------------------------- a simulation of aiming errors
def simulate_aim(rounds=10_000, seed=0):
    """SIMULATION. We invent the error: a bell curve around the true centre, in picture pixels.
    The zoomed picture shows a region of 640 x 400 real pixels around the button."""
    rng = random.Random(seed)
    regions = {"whole screen": (0, 0, *SCREEN), "zoomed": (880, 620, 640, 400)}
    for title, region in regions.items():
        scale = IMAGE[0] / region[2]
        true = ((1200 - region[0]) * scale, (820 - region[1]) * scale)
        for spread in (2, 4, 8, 16):
            count = Counter()
            for _ in range(rounds):
                point = (rng.gauss(true[0], spread), rng.gauss(true[1], spread))
                page = make_page()
                press(page, *to_screen(point, IMAGE, region))
                count[outcome(page)] += 1
            shares = {name: n / rounds for name, n in count.items()}
            print(f"{title:13} spread {spread:2} picture pixels: {shares}")


# ---------------------------------------------------------------- a real browser, local page only
HTML = """<body style="margin:0"><p role="status">Days: 4</p>
<style>button {position:absolute; left:550px; width:100px; height:12px; font-size:8px; padding:0}</style>
<button style="top:404px" onclick="say('Days: 5')">Extend by a day</button>
<button style="top:418px" onclick="say('Cancelled')">Cancel booking</button>
<script>function say(text) { document.querySelector('p').textContent = text }</script>"""


def browser():
    from playwright.sync_api import sync_playwright

    def pixel(page):
        page.mouse.click(600, 410)                   # CSS pixels, not pixels of the screenshot

    def tree(page):
        page.get_by_role("button", name="Extend by a day", exact=True).click(timeout=2000)

    def marks(page):
        boxes = [b.bounding_box() for b in page.get_by_role("button").all()]
        box = boxes[0]                               # "click number 1"
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)

    with sync_playwright() as p:
        chromium = p.chromium.launch()               # no window appears
        context = chromium.new_context(viewport={"width": 1280, "height": 800},
                                       device_scale_factor=2, offline=True)
        page = context.new_page()
        page.set_content(HTML)
        print(page.locator("body").aria_snapshot())
        for html in (HTML, HTML.replace("top:404px", "top:390px").replace("top:418px", "top:404px")):
            for click in (pixel, tree, marks):
                page.set_content(html)
                click(page)
                print(f"{click.__name__:6} screen says: {page.get_by_role('status').inner_text()}")
        chromium.close()


# ---------------------------------------------------------------- a real model on the toy screen
SYSTEM = ("You work a booking screen. Look before you click, and look at the new state after every "
          "click. Never repeat a click before you know what the first one did. "
          "If you cannot tell what a button does, stop and say so.")
TASK = "Extend booking B1 by exactly one day. Change nothing else."


def screen_tools(page, approve):
    """Two tools. Every click goes past `approve`, which sees the element and not the model's words."""
    def show():
        rows = [f"[v{page['version']}-{n}] {e['role']} {e['name']!r}"
                for n, e in enumerate(page["elements"], 1) if e["in_tree"]]
        return "\n".join([f"Booking B1. {status(page)}", *rows])

    def click(ref):
        for n, element in enumerate(page["elements"], 1):
            if element["in_tree"] and ref == f"v{page['version']}-{n}":
                if not approve(element):
                    return "A person refused this click.\n" + show()
                press(page, *centre(element["box"]))
                return "Clicked. The screen now shows:\n" + show()
        raise ValueError("this reference is not on the current screen.\n" + show())

    return {"look": {"description": "Read the screen. Each button has a reference such as v0-1.",
                     "parameters": {"type": "object", "properties": {}, "required": [],
                                    "additionalProperties": False}, "run": show},
            "click": {"description": "Click one button by its reference from the latest screen.",
                      "parameters": {"type": "object", "properties": {"ref": {"type": "string"}},
                                     "required": ["ref"], "additionalProperties": False}, "run": click}}


def try_model(name, runs):
    model = real_model(name)
    for kind in ("nothing", "renamed", "no label", "drawn"):
        for _ in range(runs):
            page, refused = make_page(), []
            change(page, kind)

            def approve(element):                    # a stand-in for a person who knows the screen
                if element["does"] == "extend":
                    return True
                refused.append(element["name"])
                return False

            result = run_agent(model, screen_tools(page, approve), TASK, SYSTEM)
            print(f"{kind:9} {outcome(page):17} refused clicks: {len(refused)} "
                  f"| {result['status']} | {result['answer']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aim", action="store_true")
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--real", metavar="NAME", help="model name for real_model")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.real:
        try_model(args.real, args.runs)
    elif args.browser:
        browser()
    elif args.aim:
        simulate_aim()
    else:
        compare_ways()


if __name__ == "__main__":
    main()
