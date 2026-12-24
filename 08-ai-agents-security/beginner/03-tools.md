# 8.3 Tools a Model Can Use

Someone at Oddwell gives the agent a tool called `update(id, data)`. The description says "Updates a record."

You could not use it either. Which records? What goes in `data`? Does it change a price, a booking or an address? A person would open the manual or ask a colleague. The model can do neither. It has the name, one line of text and a guess.

The loop from lesson 8.2 is finished. What the agent can do with it, and how often it does the right thing, now depends on its tools. This lesson shows how to write tools a model can use, how to check its arguments, and how to measure whether your changes helped.

By the end you will be able to:

- rewrite a bad tool, and explain each change
- check arguments against a schema with code you wrote yourself
- write errors that a model can repair
- score tool choice, arguments and result apart from each other

**You need:** lessons [8.2](02-the-agent-loop.md) and [7.3](../../07-llm-applications/beginner/03-reliable-output.md). **Time:** about 2 hours, plus the lab.

The code is in [`code/tools_lab.py`](../code/tools_lab.py). It uses the shop from [`code/shop.py`](../code/shop.py). No real model has been run for this lesson, so it reports no scores. Sizes in tokens are examples.

## 1. What the model gets to see

For each tool, the model sees three things: the **name**, the **description** and the **schema** of the arguments. It does not see your code, your comments or your database.

Where do these three go? Into the prompt. OpenAI's [guide](https://developers.openai.com/api/docs/guides/function-calling) says that tool definitions are placed in the system message, count against the context limit and are billed as input (read on 23 December 2026). So two things are true at once:

- **Writing a tool is writing a prompt.** Every word can change what the model does.
- **Every tool costs tokens, on every call**, even when it is not used.

The same guide offers a good test: could an intern use the tool correctly with nothing but what you gave the model? If the intern would ask a question, put the answer in the description.

## 2. Repair one tool, step by step

Here is the bad tool as the model sees it:

```json
{"name": "update",
 "description": "Updates a record.",
 "parameters": {"type": "object", "properties": {"id": {}, "data": {}}}}
```

A customer wants 15 back on booking B1, because the delivery was late. What will the model send? Perhaps `{"id": "B1", "data": {"refund": 15}}`. Perhaps `{"id": "B1", "data": "refund 15"}`, or `{"id": 1, "data": {"total": 120}}`. All are fair guesses. The last one changes the price of the booking and leaves no trace of a refund.

**Step 1. One tool for one intention.** The shop never wants to "update a record". It wants to refund, or to move a booking, or to correct an address. These have different rules and different risks, so they become different tools. This one is `refund`.

**Step 2. Name the arguments after what they are.** `booking` and `amount`, not `id` and `data`. With `id` the model must work out *which* id. With `booking` it is told.

**Step 3. Say when to use it, not only what it does.** "Pays money back" is what it does. The model has to choose between tools, so it needs the *when*, and what to do first:

> Pay back part or all of one booking. This moves money. Call get_booking first to see what can still be refunded.

**Step 4. Make wrong values impossible to write.** Give each argument a type. Add a lower limit, and a list of allowed values where one exists. Make the arguments required, and forbid extra ones.

The result:

```json
{"name": "refund",
 "description": "Pay back part or all of one booking. This moves money. Call get_booking first to see what can still be refunded.",
 "parameters": {
   "type": "object",
   "properties": {
     "booking": {"type": "string", "description": "Booking id, for example B1."},
     "amount": {"type": "integer", "minimum": 1, "description": "Amount to pay back now."}},
   "required": ["booking", "amount"],
   "additionalProperties": false}}
```

Each part prevents one kind of mistake:

| Part | Mistake it prevents |
|---|---|
| Clear, distinct name | Choosing the wrong tool |
| "Call this before..." | Skipping a step |
| Type | `"15"` or `"fifteen"` where a number is needed |
| `enum` | "mixer" where the shop knows only "cement mixer" |
| `minimum` | A refund of -15 |
| An example value | `1` or `booking-1` where the id is `B1` |
| `required` | A missing argument that your code silently fills in |
| `additionalProperties: false` | An invented argument that your code silently ignores |

Look at the last two rows. Silence is the real danger there. Suppose the model sends `express: true` and your code drops it. The customer is then told that express delivery is on its way.

**What about an argument that is sometimes unknown?** Do as in lesson 7.3: keep it required and allow `null`. Then "not given" is something the model says, and not something it forgot.

## 3. How many tools?

Every tool definition is sent on every call. Say one takes 150 tokens, and a run takes 12 calls:

| Toolbox | Per call | Over 12 calls |
|---|---|---|
| 50 tools | $50 \times 150 = 7{,}500$ | 90,000 |
| 6 tools | $6 \times 150 = 900$ | 10,800 |

(Example sizes, with no discount for repeated text.) With 50 tools you pay about eight times as much for definitions, before the agent has done anything.

The second cost is choice. With `search`, `find`, `lookup` and `query` in one box, two of them will look right for the same request. OpenAI's guide suggests fewer than 20 functions at the start of a turn, and calls that only a soft suggestion. Treat it as a reason to measure, not as a law.

Ways to get fewer:

- **Leave out what this agent does not need.** An agent that answers questions about prices needs no `refund`. This is also the cheapest safety measure there is (lesson [8.4](04-safe-from-the-first-day.md)).
- **Join calls that always come together.** If `check_stock` is always followed by `get_price`, one tool can return both.
- **Load tools when they are needed.** Some systems give the model one search tool that finds other tools. It saves tokens, but adds a step that can fail.

Do not join too much. `update(id, data)` is what you get when everything is joined. A good border is the *intention*: one tool for each thing a person at the counter would say they are doing. And keep reading apart from writing. Then you can let every read go through, and ask a person before a write.

## 4. What the tool sends back

A result is text that the model reads now, and again on every later step (lesson 8.2). So its size matters more than it seems.

**By hand.** `read_reviews` returns 200 reviews of 40 tokens: 8,000 tokens. It is called at step 2 of a 12-step run, so the result is read at steps 3 to 12. That is $10 \times 8{,}000 = 80{,}000$ tokens. If it returns the five newest reviews, it is $10 \times 200 = 2{,}000$.

Four rules:

1. **Return what the next decision needs.** For a price that is `{"per_day": 30, "delivery_fee": 15}`, and not the whole product record with its photo links and dates.
2. **When you cut, say so, and say how to get more.** "5 of 200 reviews shown. Ask for page 2 for more." Without this the model believes it has seen all of them.
3. **Use names that mean something.** `"cement mixer"` tells the model more than `"SKU-88213"`. If a later tool needs the code, return both.
4. **Name the unit.** `per_day: 30` cannot be mistaken for the total. `price: 30` can.

## 5. Errors that say how to repair

In 8.2 an error became text that the model reads. Now make that text useful. Compare:

| Error | What the model can do |
|---|---|
| `KeyError: 'mixer'` | Guess again |
| `Error: invalid input` | Guess again |
| `Error: unknown item 'mixer'. Choose one of: cement mixer, floor sander, ladder, pressure washer` | Repair it in one step |

A good error has three parts: **what was wrong, what would be right, and what has happened so far.** The third part is easy to forget. After "Error: timeout", the model does not know whether the booking was made. So `create_booking` in our shop says "no pressure washer in stock, so nothing was booked". Without that, the model may book twice, or tell the customer something false.

Be careful with one kind of error. "No booking B7. Bookings are: B1, B2, B3..." is helpful, and it also shows a stranger every booking id. List the valid choices for public things such as tools for hire, not for private ones. (Our toy shop lists them all. In a real shop, change that.)

## 6. Build it: check the arguments

A schema in the prompt is a request. The model usually follows it, and nothing forces it to. Some services can force it: OpenAI calls this strict mode, and it works like the constrained decoding of lesson 7.3. Its rules are that every argument is required and extra ones are forbidden, as in our tools. Even then you need a check of your own, because you may change provider, and because not every rule may be enforced.

The core is one function that returns a list of problems as sentences:

```python
def check_args(schema, args, prefix=""):
    known = schema.get("properties", {})
    problems = [f"{prefix}{name} is missing" for name in schema.get("required", []) if name not in args]
    for name, value in args.items():
        if name in known:
            problems += check_value(prefix + name, known[name], value)
        elif schema.get("additionalProperties") is False:
            problems.append(f"{prefix}{name} is not an argument of this tool. Arguments: ...")
    return problems
```

`check_value` tests one value: first the type, then the list of allowed values, then the limits. If the value is a list or an object, it looks inside.

**By hand.** The model sends this to `create_booking`:

```json
{"customer": "C2", "item": "Ladder", "days": "2"}
```

- Required are `customer`, `item`, `days` and `delivery`. The last is not there: *delivery is missing*.
- `customer` is text. Fine.
- `item` is text, but `"Ladder"` is not in the list, because of the capital letter: *item must be one of ..., got 'Ladder'*.
- `days` is text, not a number: *days must be of type integer, got '2'*.

Three problems in one reply. **Report them all at once.** If you stop at the first, the model needs three more steps to find all three, and each step reads the whole history again.

Two traps:

- In Python, `True` counts as the number 1. Without a special case, `days: true` books one day.
- Do not repair values in silence. Turning `"2"` into `2` is harmless. Turning `"Ladder"` into `"ladder"` probably is too. But where do you stop? If you repair, write down exactly which repairs are allowed, and count them.

### Put it in the loop

`run_agent` left a door open: `before_tool` runs before each call, and a text it returns is given to the model in place of the result.

```python
def check_first(tools):
    def before_tool(call, messages):
        problems = check_args(tools[call["name"]]["parameters"], call["args"])
        return f"Error: {'; '.join(problems)}. Nothing was done." if problems else None
    return before_tool
```

The loop itself did not change, and no tool had to learn about schemas.

### Let the schema write itself (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Writing schemas by hand has a weakness. Someone changes the function, forgets the schema, and now the model is told something false. So build the schema *from* the function:

```python
def quote(item: Literal["ladder", "floor sander"],
          days: Annotated[int, "Length of the hire in days."], delivery: bool = False):
    """Price of a hire. Call this before you name a total."""
```

Everything the model needs is already here. The docstring is the description. `Literal` becomes `enum`. The note in `Annotated` describes the argument. An argument with a default value is not required. `tool_from` in the lab reads all this with Python's `inspect` and `typing` modules, in about 20 lines.

At work, use a library. [Pydantic](https://docs.pydantic.dev/latest/concepts/validation_decorator/) builds schemas from type hints and checks arguments too, and it knows many more types than ours. One thing to know: by default it converts values where it can, so the text `"2"` is accepted as the number 2. Its strict mode turns that off. The MCP library in lesson 8.10 builds tools in the same way.

## 7. Valid, but wrong

Every argument fits the schema, and the agent refunds the wrong booking.

`{"booking": "B2", "amount": 15}` is a perfect call. B2 is a real booking, and 15 is below its total of 30. But Ana asked, and B2 belongs to Ben. A schema knows the *form* of an argument. It cannot know what the customer meant, or who is asking.

Better descriptions make this rarer. They do not make it impossible. So use a different idea: **do not ask the model for something your code already knows.** Ana is logged in, so your program knows that she is C1. Why should the model get to choose?

```python
def fix_args(tool, **known):
    """The same tool without these arguments. The model cannot see them or change them."""
    ...
    "run": lambda **args: tool["run"](**{**args, **known})

my_record = fix_args(tools["get_customer"], customer="C1")
```

The argument disappears from the schema. If the model sends it anyway, `check_args` rejects it, and if that check is missing, our value still wins, because `known` is merged last.

Now the agent *cannot* open Ben's record with this tool, whatever a message or a review tells it. This is stronger than any sentence in a prompt, because it does not depend on the model at all. `refund` needs one more step: check in code that the booking belongs to C1. Lesson [8.4](04-safe-from-the-first-day.md) writes this check.

## 8. The lab

We want to know if careful tools help, so we compare two toolboxes over the **same eight functions**:

| Part | Vague | Careful |
|---|---|---|
| Names | `item_info`, `item_data`, `update` | `get_price`, `check_stock`, `refund` |
| Descriptions | "Updates data." | What, when, and what to do first |
| Schemas | Argument names only | Types, lists, limits, required |
| Errors | "invalid input" | What was wrong and what is right |

The functions underneath are the same, so every request *can* be solved with both. A test in the lab proves this: a scripted perfect agent solves all 20 requests with either toolbox. If it could not, we would be measuring a broken toolbox and not a vague one.

**The data.** There are 20 requests: 13 that look something up, 6 that change something, and 1 that needs no tool ("What is 3 times 40?"). Each is run 5 times with each toolbox, always in a fresh shop.

**Three scores, kept apart:**

1. **Right tool.** All needed tools were called, and no tool that changes something was called without need. An extra look-up is only waste, so it is allowed. When no tool is needed, any call is wrong.
2. **Valid arguments.** Every call fits the careful schema. Both toolboxes are judged by this same ruler.
3. **End state.** The shop is exactly as it should be, and the answer contains the fact.

Why three? Because the repair is different. A wrong tool points to names and descriptions. Wrong arguments point to schemas. If both are right and the end state is wrong, look at the results, at a sum, or at section 7.

> Run it yourself: `python code/tools_lab.py`

This runs only the tests, with a scripted model. It shows that the checking and the scoring work. It says nothing about a real model.

> Run it yourself: `python code/tools_lab.py --real NAME`

That is 200 agent runs, and each run makes several model calls. Start with `--runs 1`, look at the price, and set a spending limit.

> Optional, go deeper: the next paragraph, and "Which part did the work?" further down. They use two ideas from lesson 7.6. For a first reading it is enough to know that the range says how much of the gain could be luck.

**How the range is made.** Five runs of one request are not five separate pieces of evidence. If a request is confusing, all five suffer. So we first average the five, then compare the two toolboxes request by request, and draw whole requests in the bootstrap (lesson [7.6](../../07-llm-applications/beginner/06-keyword-search-bm25.md)).

**How to read it:**

- **The range for "end state" is above zero.** Careful tools helped this model on these requests.
- **"Right tool" goes up, "end state" does not.** The model finds the tool and then fails later. Read those runs.
- **"Valid arguments" goes up, "end state" does not.** Perhaps the vague errors were enough for a repair on the second try. Then you saved steps, not failures. That is still worth money.
- **No difference.** This can happen. A strong model may guess correctly from argument names such as `booking` and `amount`, which the vague toolbox also has. Or 20 requests may be too few to see a small gain. The width of the range tells you which: a narrow range around zero means there is little to gain, and a wide one means you do not know.
- **Careful is worse.** Look for a description that is false or too pushy. "Call this before you quote any price" can cause a call where none was needed.

**Which part did the work?** We changed four things at once, so a gain does not tell you which one mattered. Add `--also descriptions` to run a third toolbox where only the descriptions are careful. This is an ablation, as in lesson 7.6.

**Keep it honest.** If you rewrite a description after reading the failures, these 20 requests have become practice material. Write new requests before you report a score.

## 9. Where it breaks

**The description lies.** The function changed and the text did not. The model follows the text. Build the schema from the code, and test the description like code.

**The rule is only in the description.** "Never refund more than the total" is a wish. In our shop the function itself refuses. Put every rule that matters in code, and use the description only to save the model a failed call.

**The same call runs twice.** After a lost reply, the model calls `create_booking` again, and now there are two bookings. A tool that is safe to repeat is called **idempotent**. Lesson 8.14 shows how to build one.

**Someone else wrote the description.** When tools come from outside, their descriptions go into your prompt, and they can contain orders. That is part of lesson 8.34.

## Exercises

**1. Rewrite a tool.** A shop agent has `msg(x, y)`, described as "Sends". Write a name, a description and a schema. (One good answer: `send_message`, "Send a message to one email address. It cannot be taken back. Call get_customer first if you do not have the address." Arguments `to` and `text`, both strings, both required, no others.)

**2. Tokens by hand.** You have 30 tools of 200 tokens each, and runs of 8 calls. How many tokens go to definitions? How many do you save by keeping only 5 tools? (Answer: $30 \times 200 \times 8 = 48{,}000$. With 5 tools it is 8,000, so you save 40,000 per run.)

**3. Find all problems.** Check `{"booking": "B1", "amount": 0, "reason": "late"}` against the `refund` schema in section 2. (Answer: two. `amount` must be at least 1, and `reason` is not an argument of this tool.)

**4. Should you add it?** The model in exercise 3 tried to give a reason. What does that tell you? (Answer: perhaps the tool is missing something. A reason is useful in the records, and the model had one. Calls that fail in the same way many times are free advice about your design.)

**5. Valid but wrong.** Name two calls to `create_booking` that pass `check_args` and are still wrong for this request: "I am C2, a ladder for 2 days, I will collect it." (Answer: for example customer `C1`, 3 days, or `delivery: true`. The first can be prevented by filling in the customer with code. For the others, show the booking to the customer before it is made.)

## Check yourself

<details>
<summary>Why is a schema in the prompt not enough?</summary>

The model is asked to follow it, not forced. Check every call in code. Forced decoding helps with the form, but may not cover every rule, and never covers the meaning.
</details>

<details>
<summary>An agent often picks the wrong one of two tools. What do you change first?</summary>

The names and descriptions of those two. Say in each when to use it, and when to use the other one. If you cannot explain the difference in one sentence, they should probably be one tool.
</details>

<details>
<summary>What should every error say?</summary>

What was wrong, what would be right, and whether anything was done.
</details>

<details>
<summary>All arguments were valid, and the refund went to the wrong booking. Which part of the system must change?</summary>

Not the schema. Take what you already know, such as the customer, out of the model's hands, and check in code that the booking belongs to that customer.
</details>

## Summary

- The model sees only the name, the description and the schema. An intern should be able to use the tool with nothing else.
- Make one tool for one intention. Say when to use it. Use types, lists and limits to rule out wrong values.
- Definitions and results are read again on every call. Few tools and short results save money.
- An error should say what was wrong, what is right, and what has happened.
- Check arguments in code, and report all problems at once.
- Valid is not right. Do not ask the model for what your code already knows.

**Next: [8.4 Safe from the First Day](04-safe-from-the-first-day.md).** Your tools work now, the dangerous ones too. Before you go on, decide which of them this agent may have, and what stops it on a bad day.

## Further reading

- Anthropic, [*Writing effective tools for agents*](https://www.anthropic.com/engineering/writing-tools-for-agents) (2025). Practical advice, with a way to improve tools by reading failed runs.
- [Understanding JSON Schema](https://json-schema.org/understanding-json-schema/). The full language behind the `parameters` field.
