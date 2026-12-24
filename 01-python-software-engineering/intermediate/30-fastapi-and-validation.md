# 1.30 A Web API with FastAPI

Spendlog works on your own computer. Now a phone app wants to add a purchase, and a report wants the totals. Neither can call your Python functions. They can send HTTP requests, so we will put a small service in front of the file.

The hard part is not the web. It is that the input now comes from people and programs you do not control. This lesson is about building a service that says no at the right moment, with a clear reason.

By the end you will be able to:

- explain what happens between the bytes on the wire and your function
- write a router, and then use FastAPI's
- describe input and output with Pydantic models
- choose between 201, 404, 405 and 422
- test a whole service without opening a port

**You need:** lessons [1.10](../beginner/10-classes-and-types.md) (type hints), [1.19](../beginner/19-tests.md) (pytest) and [1.28](28-how-a-request-travels.md) (HTTP). **Time:** about 3 hours with the lab.

The code is [`code/service_lab.py`](../code/service_lab.py). It imports [`code/spendlog_core.py`](../code/spendlog_core.py), the shared Spendlog functions.

## 1. A service that believes everything

Here is the shortest service that stores a purchase:

```python
from fastapi import FastAPI

app = FastAPI()
stored = []

@app.post("/entries")
def add_entry(entry: dict) -> dict:
    stored.append(entry)
    return entry
```

The line that starts with `@` is a **decorator**: it hands the function below it to `app`, which writes down "for POST on `/entries`, call this". A function registered this way is a **route**.

Now someone sends `{"category": "food", "amount": "-500"}`. The service stores it and answers 200, which means success. Next month the food total is 500 too low. Nobody sees an error, because there was none.

It gets worse. All of these are stored too: an amount of `12.5` as a number, a day called `2026-02-30`, a field spelled `ammount`, and no amount at all. The failure shows up later, in another function, far from the person who made the mistake.

The rule for this lesson is: **check at the door**. Inside the door, the rest of the program may trust its values.

## 2. What sits between the wire and your function

In [lesson 1.28](28-how-a-request-travels.md) you wrote a server on a plain socket. It had to read bytes, split lines and find the body. Here that work is done by two programs with a clear border between them.

- **uvicorn** is the server. It holds the socket, reads the bytes and understands HTTP.
- **FastAPI** is the framework. It decides which function to call and checks the values.

The border is a standard called **ASGI**. It says that a Python web application is something the server can call with three things:

```python
async def app(scope, receive, send):
    ...
```

`scope` is a dict that describes the request: its method, path and headers. `receive` gives the body, piece by piece. `send` takes the answer. (`async` is the subject of [lesson 1.33](33-async-and-streaming.md). Here it only means that the server may pause this function while it waits.)

Because the border is a standard, you can change the server without changing your code. It also explains the test client in section 8: a test can call `app` with a hand-made `scope`, and no socket is needed.

![The layers a request passes and what each can refuse](../images/request-layers.svg)

Each layer turns its input into something more useful, or refuses it. The further down a bad request gets, the more of your own code has to deal with it.

## 3. Build a router

The router answers one question: which function belongs to this method and this path? A path such as `/entries/7` must fit a pattern such as `/entries/{id}`. We cut both at the slashes and compare piece by piece:

```python
def match(pattern, parts):
    if len(pattern) != len(parts):
        return None
    values = {}
    for expected, actual in zip(pattern, parts):
        if expected.startswith("{"):
            values[expected.strip("{}")] = actual
        elif expected != actual:
            return None
    return values
```

A piece in braces fits anything, and its text is kept. Any other piece must be equal. The router goes through its list of routes in order:

```python
def find(self, method, path):
    parts = path.strip("/").split("/")
    status = 404
    for route_method, pattern, handler in self.routes:
        values = match(pattern, parts)
        if values is None:
            continue
        if route_method == method:
            return 200, handler, values
        status = 405
    return status, None, {}
```

Follow `status`. It starts at 404, "no such path". If a pattern fits but the method does not, we now know that the path exists, so it becomes 405, "not with this method". That small difference saves a client a lot of guessing.

**The order matters.** Suppose the routes were added like this:

| Order | Method | Pattern |
|---|---|---|
| 1 | GET | `/entries/{id}` |
| 2 | GET | `/entries/latest` |

A request for `/entries/latest` has the pieces `entries` and `latest`. Pattern 1 fits, with `id` equal to `latest`. The router stops there, and route 2 can never be reached. FastAPI also [takes routes in the order you wrote them](https://fastapi.tiangolo.com/tutorial/path-params/), so put fixed paths above patterns.

## 4. Where FastAPI finds each argument

FastAPI reads your function's parameters and type hints when the program starts. From them it works out where each value comes from:

| Parameter | Comes from | Example |
|---|---|---|
| its name is in the path pattern | the path | `/totals/{category}` |
| a simple type, not in the path | the query string | `?category=food&limit=10` |
| a Pydantic model | the JSON body | `new: EntryIn` |

```python
@app.get("/entries")
def list_entries(
    category: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> list[EntryOut]:
```

In the query string everything is text, so `limit=10` arrives as two characters. The hint `int` makes FastAPI convert it. `Annotated[int, ...]` means "an `int`, plus extra information", and here the extra part says it must be from 1 to 100. Without an upper limit, one client could ask for the whole file in one answer.

A parameter with a default may be left out. One without a default is required.

## 5. Describe the input

**Pydantic** is a library that turns loose data into a checked object. It looks like a dataclass, but a dataclass does not check its hints, as you saw in [lesson 1.10](../beginner/10-classes-and-types.md). A Pydantic model does.

```python
class EntryIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    day: date
    category: str = Field(min_length=1, max_length=40, pattern=r"^[^\r\n]+$")
    amount: str = Field(max_length=12, examples=["12.50"])
    note: str = Field(default="", max_length=200, pattern=r"^[^\r\n]*$")

    @field_validator("amount")
    @classmethod
    def amount_is_money(cls, value: str) -> str:
        parse_amount(value)
        return value
```

Every rule is there for a reason:

- `extra="forbid"` refuses unknown fields. By default Pydantic ignores them, so `ammount` would vanish without a word.
- `str_strip_whitespace` removes spaces at both ends *before* the length check. A category of two spaces becomes empty and is refused.
- The two patterns refuse line breaks. Our file holds one entry per line, and a break would cut an entry in two.
- The maximum lengths stop one request from filling the disk.
- The validator reuses `parse_amount` from the core. A `ValueError` raised in a validator becomes a clear refusal. The rule about money still lives in one place.

### Why the amount is text

JSON has numbers, so `"amount": 12.5` looks more natural. But Python reads a JSON number with a point as a `float`, and most decimal amounts have no exact `float`, as [lesson 1.2](../beginner/02-names-and-objects.md) showed. Take 4.35. Its nearest `float` is a little too small, and `4.35 * 100` gives 434.99999999999994. Cut to an `int`, that is 434 cents. One cent is lost.

With text, the characters `4`, `.`, `3`, `5` arrive unchanged, and `parse_amount` makes 435 from them without any `float`.

The other honest choice is a whole number of cents, `"amount_cents": 435`. It is exact too, and easy to add up. Its danger is a client that sends 4 and means four units. We choose text because it is what the file and the reports already use. Whatever you choose, write the unit down.

Pydantic converts some types for you. The text `"2026-03-21"` becomes a `date`. But it does not turn the number 12.5 into text for a `str` field. That request is refused, which is what we want.

## 6. Describe the output

Why not send back the object we received? Because what you accept and what you promise are different things.

- A client may send the category as `Food` and the amount as `3`. The answer always says `food` and `3.00`. Accept some variety, but return one form.
- Later, the program may hold values that nobody outside should see, such as which key added an entry. Only the fields of the output model leave the building.

```python
class EntryOut(BaseModel):
    day: date
    category: str
    amount: str
    note: str
```

The return hint `-> EntryOut` is a **response model**. FastAPI checks your result against it and builds the JSON from it. If your function returns something that does not fit, the client gets a 500, because the mistake is yours and not theirs.

## 7. Follow one request by hand

A client sends `POST /entries` with this body of 71 characters, all plain ASCII, so 71 bytes:

```text
{"day": "2026-03-21", "category": "Food", "amount": "3", "note": "tea"}
```

| Step | Who | What exists afterwards |
|---|---|---|
| 1 | uvicorn | `scope` with method `POST`, path `/entries` and the headers |
| 2 | router | the function `add_entry`, no path values |
| 3 | JSON reader | a dict with four keys, every value a `str` |
| 4 | `EntryIn` | `day` is a `date`; `amount` is still `"3"`, but checked |
| 5 | `to_entry` | `Entry(date(2026, 3, 21), "food", 300, "tea")` |
| 6 | `append_entry` | 25 more bytes on disk: `2026-03-21,food,3.00,tea` and a line end |
| 7 | `EntryOut` | `amount` is `"3.00"` |
| 8 | FastAPI | `{"day":"2026-03-21","category":"food","amount":"3.00","note":"tea"}`, 67 bytes |
| 9 | uvicorn | status line `201 Created`, headers, those 67 bytes |

The food total was 45.00. After this request it is 48.00, and the total of everything is 133.00.

The function itself is short, because all the checking is behind it:

```python
@app.post("/entries", status_code=201)
def add_entry(new: EntryIn) -> EntryOut:
    entry = new.to_entry()
    with lock:
        append_entry(data_file, entry)
    return EntryOut.from_entry(entry)
```

201 means "created". It tells the client that something new exists, where 200 says only that all went well.

The `lock` lets one request at a time touch the file. FastAPI runs ordinary `def` functions in several threads, so two can be active together. Lesson 1.33 explains threads.

### Where do bad requests stop?

Cover the last two columns and place each request yourself.

| Request | Stops at | Status |
|---|---|---|
| `GET /entry` | router, no pattern fits | 404 |
| `PUT /entries` | router, the path fits and the method does not | 405 |
| `POST /entries` with the body `{"day": ` | JSON reader | 422 |
| `POST /entries` with `"amount": "-500"` | model, in our validator | 422 |
| `GET /totals/rent`, a category never used | your function | 404 |

Only the last one reaches your code. No model could refuse it: `rent` is good text, and only the file knows that it has never been used. The function says so itself:

```python
if category not in cents:
    raise HTTPException(status_code=404, detail=f"no entries for {category!r}")
```

`HTTPException` ends the function at once, like any exception. FastAPI turns it into an answer with that status and a small JSON body.

Some services answer 400 for a body that is not JSON. FastAPI's default is 422 for both the JSON reader and the model. Clients need to know that you are consistent more than they need one particular number.

A 422 body lists each problem with its place (`loc`), a message and the input it refused. That is helpful to a client. It also means that the input is repeated in the answer, so do not copy 422 bodies into logs if a field may hold something private.

## 8. The whole service, and its tests

All routes are made inside one function:

```python
def create_app(data_file: Path) -> FastAPI:
    data_file.touch(exist_ok=True)
    app = FastAPI(title="Spendlog")
    lock = threading.Lock()
    ...
    return app
```

Why not one global `app`? Because the file is then a parameter. A test can make a service around a temporary file, and two tests never share one. This is the same idea as passing a value to a function instead of reading a global.

FastAPI has a **test client**. It looks like an HTTP client, but it calls the application directly through ASGI. There is no port and no network, yet the router, the JSON reader and the models all take part.

```python
@pytest.fixture
def client(data_file):
    return TestClient(create_app(data_file))

def test_post_stores_one_clean_line(client, data_file):
    response = client.post("/entries", json=GOOD)
    assert response.status_code == 201
    assert data_file.read_text(encoding="utf-8") == EIGHT_LINES + "2026-03-21,food,3.00,tea\n"
```

The last line looks at the file and not only at the answer. A service could reply 201 and store nothing. For a refused request, test the opposite: the file must not have changed.

What the test client does not test: uvicorn, real connections, timeouts, or a server that will not start. Before a release, also send one request to a running server.

## 9. The lab

The lab compares the service of section 1 with ours. The data is the course's eight lines, and each test gets a fresh copy. The input is `BAD_BODIES`, seven bodies with one mistake each. The same seven go to both services.

> Run it yourself: `uv run --with "fastapi[standard]" --with pytest pytest -v code/service_lab.py`

With `-v`, pytest names every test. Read three groups:

- `test_naive_service_accepts_all_of_them`: a pass here means that the simple service took the bad body. It is a pass for the test and a failure for the design.
- `test_bad_body_is_refused_and_not_stored`: a pass means status 422 **and** an unchanged file. If one fails, its name says which rule is missing.
- `test_totals_match_the_hand_sum`: compares with totals worked out by hand: 45.00, 6.00, 64.00, 15.00 and 130.00.

The comparison is honest only in one direction. It shows that seven mistakes are caught. It does not show that there is no eighth. Exercise 3 has one.

Now start the real server:

> Run it yourself: `uv run --with "fastapi[standard]" --with pytest code/service_lab.py`, then open `http://127.0.0.1:8000/docs`

FastAPI wrote that page from your type hints. It can send requests, so try one good and one bad body and look at the status of each. The address `127.0.0.1` means that only your own computer can reach the service. Keep it so: nothing checks who is calling yet.

The same description is at `/openapi.json`, in a standard format named **OpenAPI**. Other tools can read it, for example to write a client. Because it comes from the code, it cannot fall behind the code. It knows shapes, though, not meaning. That the amount has no currency is something you must write yourself.

## 10. Where it breaks

**Absent is not the same as null.** PATCH changes part of a thing. Take an entry with the note `lunch`, and two bodies:

| Body | The client means |
|---|---|
| `{}` | leave the note alone |
| `{"note": null}` | remove the note |

With the model field `note: str | None = None`, both bodies give an object where `note` is `None`. If you copy that into the entry, the first client loses a note it never mentioned. Pydantic remembers which fields were really sent, and `exclude_unset=True` asks for only those:

```python
changes = patch.model_dump(exclude_unset=True)
```

For the first body `changes` is `{}`. For the second it is `{"note": None}`. Now the code can tell them apart. `apply_patch` in the lab does this, and `EntryPatch` refuses a null category, because an entry must have one.

**Turning every `ValueError` into a 422 or 400.** It is tempting to add one handler for all of them. But `int("x")` deep inside your own code also raises `ValueError`. The client would then be told that their correct request is wrong, and you would never see your bug. If the stored file has a broken line, `read_entries` raises `BadLine`, and a 500 is the right answer: the request was fine and the server is not.

**Checking shape and forgetting meaning.** A model can check that a day is a real day. It cannot know that you closed the books for March. Rules that need stored data belong in your function, and they often answer 409, "conflict with the present state".

**Reading the whole file for each request.** `GET /totals` reads every line every time. The work grows with the file. For a few thousand lines that is a fair price for having no second copy that could disagree. For more, you want a database: lesson [1.32](32-a-service-with-a-database.md).

**Why FastAPI and not another framework?** Flask and Django are also solid choices. Django brings a database layer, user accounts and admin pages, which is good for a full website. FastAPI fits here because checks, documentation and types come from the same hints. If your team already runs Django, that is a better reason than any feature list.

## Exercises

**1. Predict.** The routes are `GET /totals/{category}` and then `GET /totals/all`. What does `GET /totals/all` do? What does `POST /totals/food` answer? Decide first, then check with the `Router` class.

**2. Change.** Add a query parameter `since` to `GET /entries`, so that only entries on or after that day are returned.

**3. Fix.** Send `"day": 0` with a good category and amount. The service accepts it, because Pydantic also reads numbers as time since 1 January 1970, and stores the day 1970-01-01. The text `"0"` does the same. Accept only the form `2026-03-21`.

**4. Write.** Add `GET /entries/latest`, which returns the entry with the latest day. What should it answer when the file is empty?

**5. Explain.** A colleague removes `EntryOut` and returns the dict from the request "to save code". Name two things that can go wrong.

**6. Design.** A client sends the same good POST twice, because the first answer was lost. What does our service do? What would you need to prevent it?

<details>
<summary>Answers</summary>

**1.** `/totals/all` fits the first pattern, so it looks for a category named `all` and answers 404 if there is none. Swap the two routes. `POST /totals/food` answers 405, because the path fits but no route has that method.

**2.** Add the parameter `since: date | None = None`, and extend the condition in the generator with `and (since is None or e.day >= since)`. FastAPI turns the text into a `date` and refuses a bad one with 422. You write no parsing.

**3.** Check the raw value before Pydantic converts it:

```python
@field_validator("day", mode="before")
@classmethod
def day_has_one_form(cls, value: object) -> object:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)):
        raise ValueError("send the day as text, for example 2026-03-21")
    return value
```

The pattern is four digits, two and two, with hyphens. Import `re` at the top. The normal `date` check still runs afterwards and refuses 2026-02-30.

Add `("day as a number", GOOD | {"day": 0}, 422)` to `BAD_BODIES`. Run the test before the fix and see it fail, then after.

**4.** Read the entries inside the lock and use `max(entries, key=lambda e: e.day, default=None)`. If the result is `None`, raise `HTTPException(404, ...)`, because the thing asked for does not exist. If two entries share the latest day, `max` returns the first of them. If you want the last one added, say so and write it. If you also have `/entries/{id}`, place `latest` above it.

**5.** The client's form comes back (`Food`, `3`), so two clients see two forms of the same thing. And any field added later to the internal data goes out without anyone deciding that it should.

**6.** It stores two entries, and the total is too high. The two requests look the same as two real purchases of the same kind, so the service cannot guess. The client must send a key of its own with each purchase, and the service must remember the keys it has seen. That is an idempotency key, from lesson 1.29. Lesson 1.32 and Project 4 add it.
</details>

## Check yourself

<details>
<summary>What does uvicorn do that FastAPI does not?</summary>

It holds the socket, reads bytes and understands HTTP. It then calls the application through ASGI.
</details>

<details>
<summary>What is the difference between 404, 405 and 422 here?</summary>

404: no such path, or no such thing. 405: the path exists, but not with this method. 422: the path and method are right, but the values are not acceptable.
</details>

<details>
<summary>Why is a response that does not fit its model a 500?</summary>

The client did nothing wrong. The server broke its own promise.
</details>

<details>
<summary>Why does a refused POST need a check of the file as well as the status?</summary>

The status is only what the service says. The file shows what it did. Code that stores first and checks later gives the right status and the wrong file.
</details>

## Summary

- A request passes the server, the router, the JSON reader and the model before it reaches your function. Each layer refuses what it can.
- Routes are tried in order. Put fixed paths above patterns.
- An input model checks at the door. An output model decides what leaves.
- Money goes as text or as whole cents, never as a JSON number with a point.
- Absent and null are different. Use `exclude_unset`.
- The test client runs the whole application without a network.

**Next: [1.31 Protecting a Service](31-protecting-a-service.md).** Our service now refuses bad data, but it takes good data from anyone. We add keys, limits and errors that give nothing away.

## Further reading

- [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/). Clear and in small steps. The parts on request bodies and response models go deeper than we did.
- [ASGI introduction](https://asgi.readthedocs.io/en/latest/introduction.html). Two pages on the border between server and application.
- [RFC 9110, HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html). Section 15 defines each status code.
