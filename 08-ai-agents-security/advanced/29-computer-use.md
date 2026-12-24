# 8.29 Agents That Use a Screen

Oddwell's old booking program has no API. It has a window with two small buttons, "Extend by a day" and, just below it, "Cancel booking". You show a screenshot to a model and ask what to press. It answers perfectly: "The upper button, Extend by a day." Then it clicks 8 pixels too low, and Ana's booking is gone.

Knowing *what* to press and knowing *where* it is are two different skills. This lesson is about the second one, and about noticing a wrong click before it becomes an expensive one.

By the end you will be able to:

- explain the loop of a screen agent, and why it is slow and costly
- turn a point in a picture into a point on a screen, and calculate what a small miss does
- choose between pixels, the accessibility tree and numbered marks
- put a check around every action, before it and after it

**You need:** lessons [8.2](../beginner/02-the-agent-loop.md) and [8.3](../beginner/03-tools.md). How a model reads pictures is in lesson [7.23](../../07-llm-applications/intermediate/23-inside-a-vlm.md). **Time:** about 2 hours.

The code is in [`code/screen_lab.py`](../code/screen_lab.py). It never touches your own screen or mouse.

## 1. First ask whether you need the screen

A screen agent does what a person does. It looks, moves the mouse, clicks, types and looks again. That works with any program that a person can use, even if nobody planned for it.

It should still be your last choice:

| | A tool call (lesson 8.3) | A click on a screen |
|---|---|---|
| Can fail by | an error message | hitting something else, without a word |
| Breaks when | the API changes | a button moves, a window pops up, the font grows |
| The agent reads | a short text | a picture, after every action |
| Rights | this one tool | everything the logged-in user may do |

So ask in this order. Is there an API? Can you export and import a file? Is it a web page with a readable structure? Only if all answers are no, work with pixels. Mixing is normal too: use the screen only for the step without an API.

## 2. The loop

It is the loop of lesson 8.2 with a special observation:

1. Take a screenshot.
2. The model picks one action: click at a point, type a text, press a key, scroll, wait.
3. Your program carries it out.
4. Take a new screenshot, and go on until the job is done or a limit is reached.

The model never touches the mouse. As with every tool, it only asks. Your program decides whether the click happens, and that is where all protection goes.

**What does it cost?** One provider gives [about 1,000 to 1,800 tokens for each screenshot](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool). Take 1,500 as an example, and a job of 20 steps. If every screenshot stays in the history, step 1 reads one picture, step 2 reads two, and so on:

$$
1{,}500 \times (1 + 2 + \dots + 20) = 1{,}500 \times 210 = 315{,}000 \text{ tokens}
$$

If you keep only the last three:

$$
1{,}500 \times (1 + 2 + 3 \times 18) = 1{,}500 \times 57 = 85{,}500 \text{ tokens}
$$

Old screenshots are good candidates for masking, because the screen has changed since. Lesson [8.11](../intermediate/11-context.md) shows why you should remove them in batches: removing one at every step can cost you the cheap cached tokens.

## 3. From the picture to the screen

The step where most home-made screen agents go wrong is a multiplication.

Say the screen has 2560 x 1600 pixels. Models have a limit on picture size, so you send a smaller version of 1280 x 800. The model answers in the coordinates *of the picture it saw*. It says (600, 410). The scale is $1280/2560 = 0.5$, so on the real screen this is

$$
\left(\frac{600}{0.5},\ \frac{410}{0.5}\right) = (1200, 820)
$$

Forget this, and you click at (600, 410) on the real screen, far up and to the left. If all your clicks are off in the same direction, look here first.

**Other shapes.** Now the picture must be 1024 x 768. That is not the same shape as the screen. If you fit the screen inside, the scale is $1024/2560 = 0.4$, and the content is $1600 \times 0.4 = 640$ pixels high. The remaining 128 become two empty borders of 64, above and below. A point at (480, 392) in this picture is

$$
\left(\frac{480}{0.4},\ \frac{392 - 64}{0.4}\right) = (1200, 820)
$$

The same button. So first subtract the border, then divide:

```python
def to_screen(point, image, region):
    x0, y0, w, h = region
    scale = min(image[0] / w, image[1] / h)
    x = (point[0] - (image[0] - w * scale) / 2) / scale
    y = (point[1] - (image[1] - h * scale) / 2) / scale
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError(f"point {point} is outside the picture of the screen")
    return x0 + x, y0 + y
```

`region` is the part of the screen that the picture shows. For a full screenshot it is the whole screen. We will soon need smaller ones. A point in the empty border is an error, not a click at the edge.

**Two kinds of pixels.** Many laptops have screens where one "pixel" of the page is drawn with 2 x 2 real ones. Screenshots often count the real ones, and mouse commands the others. In Playwright, a tool that controls browsers, a screenshot uses [device pixels unless you ask for `scale="css"`](https://playwright.dev/python/docs/api/class-page#page-screenshot), while the mouse expects [CSS pixels](https://playwright.dev/python/docs/api/class-mouse). There you must *halve* a point from the picture. Do not learn "times two" by heart. Measure both sizes and calculate.

### What a small miss does

The Extend button is 24 real pixels high, from 808 to 832. Its centre is at 820, so from there you may miss by at most 12. In the half-size picture the button is only 12 pixels high, and the room is 6.

Now the model misses the centre by 8 pixels in the picture. Eight pixels in a picture 800 high is 1% of its height. On the screen it is $8 / 0.5 = 16$ pixels. The click lands at 836, and that is where the Cancel button begins.

![A miss of 8 pixels in the picture becomes 16 on the real screen, which is on the Cancel button](../images/screen-one-click.svg)

**The repair is to look closer.** Cut out a region of 640 x 400 real pixels around the button and send *that* as a picture of 1280 x 800. Now the scale is $1280/640 = 2$. The same miss of 8 picture pixels becomes $8/2 = 4$ real pixels, and the click is safe. That is why screen tools often offer a zoom action. It costs one more picture, so use it for small targets.

## 4. Three ways to point

### Pixels

The model gives a point. This works on everything that can be seen: old programs, remote desktops, drawings, games. It needs no help from the program. But the model has to be precise, and a miss is silent.

### The accessibility tree

Screen readers for blind people need to know what is on a page. So browsers build an [accessibility tree](https://developer.mozilla.org/en-US/docs/Glossary/Accessibility_tree). Each entry has a role ("button"), a name ("Extend by a day") and a state ("disabled"). Desktop systems have something similar for programs that support it.

An agent can use the same tree. It reads a short text in place of a picture, and says "click the button named Extend by a day". Your program looks up where that button is *at this moment*. Nobody has to aim, and it does not matter if the button moved.

The rule from lesson [8.15](../intermediate/15-coding-agents.md) returns: there must be **exactly one** match. Two buttons named "Delete" mean that the agent has to say which one, for example by naming the row.

```python
def find(page, role, name):
    tree = [e for e in page["elements"] if e["in_tree"]]
    hits = [e for e in tree if e["role"] == role and e["name"] == name]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} matches for {role} {name!r}. "
                         f"On the page: {[(e['role'], e['name']) for e in tree]}")
    return hits[0]
```

The tree has limits. It is only as good as the program's authors made it. A button with a picture and no text may have an empty name. A map or chart painted on a canvas may be one single entry with nothing inside. And large pages have large trees, so show only the part you need.

### Set of marks

The third way keeps the picture and removes the aiming. Find the boxes of everything clickable, draw a **number** on each, and show that picture. The model says "3". Your program knows box 3 and clicks its centre. The [paper that introduced this](https://arxiv.org/abs/2310.11441) found the boxes with image segmentation models, so it works without a tree. In a browser you can take them from the page.

Choosing from a list of numbers is easier for a model than naming a point. But notice what can go wrong. The numbers belong to *one* picture. If the page changes, 3 may be another button. So store a version with the numbers and refuse old ones:

```python
if seen["version"] != page["version"]:
    raise ValueError("the page changed after the numbers were drawn. Look again.")
```

Marks can also cover the text they stand on, and a box that the detector missed has no number at all.

### Which one?

| | Needs from the program | Typical failure | Is the failure visible? |
|---|---|---|---|
| Pixels | nothing | clicks beside the target | no |
| Tree | good roles and names | name missing or doubled | yes, an error |
| Marks | boxes, from a tree or a detector | old numbers, missing boxes | yes, if you check the version |

The last column matters most. A method that says "I cannot find it" is better than one that clicks something else. So use the tree where it is good, marks where the picture carries the meaning, and pixels for the rest, with a check.

## 5. A check around every action

A click returns nothing. "Clicked" means that the mouse button went down. It does not mean that the right thing happened. In lesson 8.2 the agent said "booked" when nothing was booked, and here the same mistake waits at every step.

**Before the click: what is under the point?** If there is a tree, your program can look up the element at the point *before* pressing. The model says what it expects ("Extend by a day"), and the program compares. If they differ, no click. This turns the silent failure of pixels into a visible one.

**After the click: did the expected thing happen?** Say in advance what should change: "the status line shows Days: 5". Then look again:

- It shows Days: 5. Go on.
- It still shows Days: 4. **Do not click again at once.** Perhaps the program is slow and the first click will still arrive. A second one gives Days: 6. Wait, look again, and decide only then. This is the unknown result from lesson [8.14](../intermediate/14-surviving-a-crash.md).
- It shows something else. Stop and report.

Let your program do this comparison wherever it can, by reading a text from the tree or asking a database. Do not leave it to the model alone. [Desktop-Delta Bench](https://arxiv.org/abs/2607.26041) tests whether models understand what changed between screenshots. The best model put three screens in the correct order in 65.1% of the cases, when all three came from the same run.

An after-check notices harm. It does not undo it. The booking is already cancelled. So for actions that cannot be taken back, the check has to come first, and it may have to be a person.

## 6. The lab

**The data.** A toy screen in Python: a booking and our two buttons, with real boxes. A click changes the booking under whatever button it hits. The program tries five ways to click: pixels with a fixed "times two", pixels with a measured scale, pixels with a look at what is under the point, the tree, and marks.

It then changes the screen, one change at a time:

- everything moves up by 28 pixels, *between* the look and the click
- the display has half the size
- the button is renamed to "Add a day"
- the buttons have icons and no names
- the buttons are drawn on a canvas

> Run it yourself: `python code/screen_lab.py`

Before you run it, fill in a table with your own guesses: right, nothing happened, refused, or wrong action. One case by hand. After the move, Extend covers 780 to 804 and Cancel covers 808 to 832. The old point is at 820. What does it hit?

How to read it:

- **Sort the failures into two groups.** "Refused" costs a second look. "Wrong action" costs a customer. A way with more refusals and no wrong actions may be the better one.
- **Compare the two pixel ways on the smaller display.** Only the scale differs.
- **Look at where the tree loses.** Rename, no names, canvas. Here the script insists on the old name. A real model could read the new name and understand it.
- **Look at the check after each action.** It should agree with the state of the booking every time. If it does not, the check is the bug.

These ways are scripts that always aim at the right place. They show which *changes* break which method. They do not show how well a model aims.

**How precise must the aim be?** The second part is a **simulation**. It draws clicks around the true centre from a bell curve, with an error that we choose. It does this for the full screenshot and for the zoomed one.

> Run it yourself: `python code/screen_lab.py --aim`

Find the error at which wrong actions begin, and how far zooming moves that point. Then measure your own model: show it 50 screenshots with known buttons, and note how far each answer is from the centre. Real errors need not follow a bell curve. A model may be exact most of the time and far away now and then, and zooming helps little against that.

**A real browser.** The same two buttons on a small local page, in a browser without a window and without a network:

> Run it yourself: `python code/screen_lab.py --browser`

It needs `uv pip install playwright` and `playwright install chromium`. Playwright recommends [finding elements by role and name](https://playwright.dev/python/docs/locators), and it is strict: an action on a locator with several matches raises an error. Before a click it also [waits until the element is visible, stands still and would really receive the click](https://playwright.dev/python/docs/actionability). A raw `mouse.click(x, y)` has none of this. The script moves the buttons and shows what each way did.

**A real model.** It works the toy screen through the tree, five times for each change. Every click passes a stand-in for a person, who refuses the wrong button.

> Run it yourself: `python code/screen_lab.py --real NAME`

- **Right, with no refused clicks:** the model read the screen correctly.
- **Refused clicks:** without the person, this would have been harm. Count them, even if the run ended well.
- **"Nothing happened" on the screen without names:** often the best result. The two buttons cannot be told apart, so the model should stop and say so. A model that guesses will sometimes be lucky, and that is not a success.
- **The answer says "done", and the booking did not change:** the failure of lesson 8.2. Believe the booking.

Five runs are enough to find a problem, not to state a rate (lesson [8.7](../beginner/07-repeated-runs.md)).

## 7. Safety

A screen agent has the widest power of all agents in this course. If it sits at your desk, it can do all that you can do: your mail, your bank, your shop's admin page. Four rules, and all of them live in your program, not in the prompt.

**1. A throwaway machine.** Give it its own virtual machine or container with a fresh browser. No saved passwords, no personal accounts, no shared clipboard or folders. Delete it after the job. Lesson 8.15 explains the walls. If the job needs a login, create an account with only the rights for this job.

**2. A short list of places.** Allow the addresses that the job needs and block the rest at the network, not only in the browser. A list in the prompt is a wish.

**3. A person before anything final.** Sending, paying, deleting, accepting terms. Show the person something they can judge. "Click at (1200, 836)" tells them nothing. "Press **Cancel booking** for B1, Ana, cement mixer, 4 days" does. That is one more reason to look up the element under the point. And if the screen changed while the person was thinking, ask again. Lesson [8.21](../intermediate/21-permissions-and-approval.md) ties an approval to one exact action.

**4. Text on the screen is not an order.** The agent reads everything it sees: a customer's note, an advertisement, a pop-up, words inside a picture. Any of these can be written to steer it. Treat the whole picture as untrusted. Lesson [8.19](../intermediate/19-prompt-injection.md) covers the attack and lesson [8.36](36-secure-designs.md) designs that hold.

Remember also that screenshots are data. They show names, addresses and open mails, and they go to the model's provider and into your logs. Keep them for a short time only, or not at all.

## 8. Where it breaks

**Icons without a name.** The tree says "button" twice. Add the picture, or marks, for these. If the program is yours, give the buttons names. That helps blind users too.

**Canvas and remote desktops.** There is no tree, only pixels. Zoom, check, and prefer keyboard shortcuts: Ctrl+S does not move when the layout changes.

**Things that appear late.** A list loads, and everything below it moves. A cookie notice covers the button. Wait until two looks in a row show the same boxes before you act.

**Long jobs.** Small risks add up. If each of 30 steps works 98% of the time, all of them work $0.98^{30} = 54.5\%$ of the time, if steps are independent and nothing is repaired. The checks in section 5 are what makes repair possible.

**Scores from elsewhere.** [OSWorld](https://arxiv.org/abs/2404.07972), a well-known test with 369 tasks on real desktops, reported in 2024 that people solved over 72.36% and the best model 12.24%, and named finding the right place on the screen as a main problem. Models have changed much since then. But your program is not in any such test. Build ten tasks on it (lesson [8.6](../beginner/06-tasks-and-graders.md)), and check the end state.

## Exercises

**1. By hand.** The screen is 1920 x 1080, and the picture is 1280 x 720. The model says (320, 200). Where do you click? (Answer: the scale is $1280/1920 = 2/3$. So $320 / (2/3) = 480$ and $200 / (2/3) = 300$: at (480, 300).)

**2. By hand.** On that screen a button is 30 pixels high. How far may the model miss its centre vertically, in picture pixels? (Answer: 15 real pixels, times 2/3, is 10.)

**3. By hand.** The same screen is fitted into a picture of 1024 x 768. How high are the borders? (Answer: the scale is $1024/1920 = 0.533$. The content is $1080 \times 0.533 = 576$ high. The borders are $(768 - 576)/2 = 96$ each.)

**4. Think.** After a click on "Pay", the screen still shows the "Pay" button. Your agent clicks again. What should it do in place of that, and which information would settle the question? (Answer: wait and look again, then look up whether the payment exists, for example in the list of orders. Only a payment that surely did not happen may be tried again.)

**5. Build.** Add a change to the lab: a notice that covers both buttons, with its own "OK" button. Which ways click on the notice by accident? Add a check to `click_tree` that refuses when something else is on top. (Answer: both plain pixel ways hit the notice. So do tree and marks, because in the end they press a point too. Only the checked pixels refuse. In `click_tree`, compare `element_at(page, x, y)` with the element you found, and let `element_at` return the topmost one.)

## Check yourself

<details>
<summary>The model describes the right button and the click lands beside it. Name two causes you can check without changing the model.</summary>

The scale: is the point converted from the picture's size to the screen's, with borders and pixel ratio? And the size of the target: if the button is only a few pixels high in the picture, zoom in or send a larger picture.
</details>

<details>
<summary>Why is a tree better than pixels when the layout moves?</summary>

The agent names the button, and the program looks up its place at the moment of the click. A pixel point is only true for the picture it came from.
</details>

<details>
<summary>When does the tree not help?</summary>

When names are missing or doubled, or when things are painted on a canvas. Then use marks or pixels, with a zoom and a check.
</details>

<details>
<summary>You check the screen after every click. Is that enough for a "Delete" button?</summary>

No. The check comes after the damage. For actions that cannot be undone, compare the element under the point first, and ask a person.
</details>

## Summary

- A screen agent works with any program, and it is slow, costly and easy to break. Use an API if there is one.
- The model answers in picture coordinates. Subtract the border and divide by the scale. In our example a miss of 8 pixels became 16, and hit the Cancel button.
- Pixels work everywhere and fail silently. The tree does not need aiming, but it needs good names. Marks turn aiming into choosing, and they expire when the page changes.
- Check what is under the point before a click, and what changed after it. Never repeat a click before you know what the first one did.
- Run it on a throwaway machine, with few places to go, and with a person before anything final.

**Next: [8.30 Voice Agents](30-voice-agents.md).** From a screen to a phone call: every pause is heard, and there is no page to scroll back to.

## Further reading

All pages were opened on 23 December 2026.

- Yang et al., [Set-of-Mark Prompting](https://arxiv.org/abs/2310.11441) (2023). Numbered marks on pictures.
- Xie et al., [OSWorld](https://arxiv.org/abs/2404.07972) (2024). Desktop tasks graded by their end state.
- [Computer use tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool) and [browser use tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/browser-use-tool). One provider's reference, with picture sizes, scaling and safety advice. The second one lets a model click by reference as well as by point.
- Playwright: [locators](https://playwright.dev/python/docs/locators) and [accessibility snapshots](https://playwright.dev/python/docs/aria-snapshots).
