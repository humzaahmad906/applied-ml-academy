# 1.26 Protecting a Service

The service from the last lesson refuses bad data. It still takes good data from anyone. On a public address, strangers will find it, and most of them are programs that try every address there is.

In this lesson we add the parts that every public service needs: keys, permissions, a rate limit, and errors that give nothing away. You will also learn what each part does **not** protect.

By the end you will be able to:

- tell 401 from 403, and use each correctly
- make, store and check keys safely
- write a rate limiter and work out what it allows
- share checks between routes with FastAPI's dependencies, and replace them in tests
- say what CORS and signed tokens do, and what they do not

**You need:** lessons [1.21](21-settings-secrets-logs.md) (settings and secrets) and [1.25](25-fastapi-and-validation.md) (our service). **Time:** about 3 hours with the lab.

The code is [`code/protected_service.py`](code/protected_service.py). It uses the models from `service_lab.py` and the core from `spendlog_core.py`.

## 1. A stranger fills the disk

Every request to `POST /entries` adds a line to the file. Our model limits the text fields, so the longest plain line is about 270 bytes. That sounds safe. Suppose a program sends 1,000 good requests a second:

- 270 bytes × 1,000 = 270,000 bytes a second
- 1,000,000,000 / 270,000 ≈ 3,700 seconds

That is about an hour for each gigabyte. Every request was valid, so no check from the last lesson stops it. When the disk is full, other programs on that machine fail too.

Three different questions were never asked:

1. **Who are you?** This is authentication.
2. **May you do this?** This is authorisation.
3. **How much may you do?** This is a limit.

We answer them in this order, because the second and third need the first.

## 2. 401 and 403

The names of these two status codes confuse everyone, so learn them by meaning. The standard is [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html), section 15.5.

| Code | Official name | Meaning | What the client should do |
|---|---|---|---|
| 401 | Unauthorized | I do not know who you are | send a valid key |
| 403 | Forbidden | I know you, and the answer is no | stop asking with this key |

A missing key and a wrong key both get 401, with the same text. If the texts differed, a stranger could learn which guesses were close. The standard also asks for a header `WWW-Authenticate` with a 401, to say what kind of proof is expected.

Sometimes 403 says too much. If `/reports/merger` answers 403 and `/reports/xyz` answers 404, a stranger now knows that a merger report exists. The standard allows 404 in such a case.

## 3. Keys

An **API key** is a long random text that a client sends with each request, here in a header named `X-API-Key`. Whoever has the text gets in, so it needs four decisions.

### Make it impossible to guess

```python
secrets.token_urlsafe(32)
```

This asks the operating system for 32 random bytes and writes them as 43 characters. Use `secrets`, never `random`. The `random` module is made for simulations, and its future values can be worked out from past ones.

How safe is 32 bytes? That is 256 bits, so there are $2^{256}$ keys, and a guesser needs half of them on average. Assume a billion guesses a second:

$$
\frac{2^{255}}{10^9 \times 3.156 \times 10^7} \approx 1.8 \times 10^{60} \text{ years}
$$

Now a password of 8 small letters: $26^8 = 208{,}827{,}064{,}576$ possibilities. At the same speed, all of them take 209 seconds. A key made by a person is not a key.

### Do not store it

If the server keeps the keys themselves, then one leaked backup gives away every client. So it keeps a **hash**, as git does with content in [lesson 1.14](14-what-a-commit-stores.md). SHA-256 turns any text into 64 hex digits. The same text always gives the same digits, and there is no practical way back.

```python
def hash_key(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()
```

A client sends the key, the server hashes it and compares the hashes. The key is shown once, when it is made. If a client loses it, you make a new one.

SHA-256 is fast, and that is acceptable **only because the key is random**. For passwords it would be a mistake. A thief with the hash of an 8-letter password would try all the possibilities, as in the sum above. Passwords need a function that is slow on purpose, such as Argon2id. The [OWASP password page](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html) lists current choices.

### Compare in constant time

`==` on two texts may stop at the first difference. A comparison that runs a little longer then says "the start was right". With many tries, a patient attacker could build the secret from left to right. `secrets.compare_digest` takes the same time wherever the difference is.

```python
def find_record(key, records):
    given = hash_key(key)
    found = None
    for record in records:
        if secrets.compare_digest(given, record.key_hash):
            found = record
    return found
```

We compare hashes, whose digits an attacker cannot steer, so this is a second lock on the same door. It costs one line.

### Send it in the right place

Never put a key in the address, as in `/totals?key=abc`. HTTPS hides the address on the wire, but both ends write it down: server logs, proxy logs, browser history. Headers are normally not logged. Without HTTPS, a header is no safer than an address: everyone on the path can read it. So a public service needs HTTPS, which usually ends at a server in front of yours. Lesson 9.6 (Running a model service) continues there.

Keys reach the server through an environment variable, as in lesson 1.21. In ours, each part is an owner, a right and a hash: `ana:write:<hash>`.

## 4. Dependencies: one check, many routes

We could call `find_record` at the start of every route. One day someone would forget it. FastAPI has a better way: a route can ask for something, and a function provides it. That function is a **dependency**.

```python
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def require_key(request: Request, key: Annotated[str | None, Security(key_header)]) -> KeyRecord:
    record = find_record(key, request.app.state.records) if key else None
    if record is None:
        raise HTTPException(
            status_code=401,
            detail="missing or unknown key",
            headers={"WWW-Authenticate": "APIKey"},
        )
    return record
```

`APIKeyHeader` reads the header, and also tells the `/docs` page that a key is needed. With `auto_error=False` it gives `None` when the header is missing, so that one place writes every 401. `app.state` is a plain place for things that belong to the application.

Ours form a chain, because a dependency may have its own:

```text
require_key  ->  within_limit  ->  require_writer  ->  the route
   401               429               403
```

```python
def require_writer(caller: Annotated[KeyRecord, Depends(within_limit)]) -> KeyRecord:
    if not caller.can_write:
        raise HTTPException(status_code=403, detail="this key may only read")
    return caller

Writer = Annotated[KeyRecord, Depends(require_writer)]

@app.post("/entries", status_code=201)
def add_entry(new: EntryIn, caller: Writer) -> EntryOut:
    ...
```

`Depends(f)` means "call `f` first and give me its result". FastAPI fills in the parameters of `f` in the same way as those of a route. If `f` raises, the route never runs. The type now tells the story: a function that takes a `Writer` cannot run without one.

One detail surprises people. FastAPI reads the body and parses the JSON **before** it runs these checks. A stranger without a key can therefore still make you read a body. Limit its size: recent versions have [`FastAPI(max_body_size=...)`](https://fastapi.tiangolo.com/advanced/request-body-limits/), and a server in front can do the same.

### Replace a check in a test

A test about storing entries should not need keys:

```python
app.dependency_overrides[within_limit] = lambda: KeyRecord("test", True, "")
```

This works because the route asks for the check and does not call it. Keep some tests with the real chain. If every test replaces the check, nothing tests the check.

## 5. A rate limit: the token bucket

A key can be stolen, and an honest client can have a loop that never ends. So each owner also gets a limit.

The obvious way is to count requests per minute and start again from zero each minute. With a limit of 60, a client can send 60 at 11:59:59 and 60 more at 12:00:00. That is 120 in about a second, and no rule was broken.

A **token bucket** has no such edge. The bucket has a number of places. Each request takes one token out. Tokens flow back at a steady speed, until the bucket is full. No token, no service.

### By hand

Take 5 places and 1 token per second. The bucket starts full.

| Time | Before | Requests | Result | After |
|---|---|---|---|---|
| 0 s | 5 | 5 | all pass | 0 |
| 2 s | 0 + 2 × 1 = 2 | 3 | 2 pass, 1 gets 429 | 0 |
| 60 s | 0 + 58, but at most 5 | | | 5 |

![Tokens in the bucket over time](images/token-bucket.svg)

The two numbers have separate jobs. The places allow a short burst, such as an app that opens and asks for five things. The speed sets the long-run rate. In $T$ seconds, at most $5 + T$ requests pass, so at most 65 in a minute.

Back to section 1: with one owner's key and one request a second, 270 bytes a second need about 43 days for a gigabyte, instead of an hour. That is time to notice.

### Build it

No timer is needed to add tokens. We store when we last looked, and work out the missing tokens at the next request:

```python
class TokenBucket:
    def __init__(self, places, per_second, clock):
        self.places, self.per_second, self.clock = places, per_second, clock
        self.tokens = float(places)
        self.last = clock()

    def take(self):
        now = self.clock()
        self.tokens = min(self.places, self.tokens + (now - self.last) * self.per_second)
        self.last = now
        if self.tokens >= 1:
            self.tokens -= 1
            return 0.0
        return (1 - self.tokens) / self.per_second
```

The result is the time to wait. In the table, the refused request finds 0 tokens, so it is $(1 - 0)/1 = 1$ second. We round up and send it in the header `Retry-After`, which the client from [lesson 1.24](24-calling-an-api.md) obeys.

**Why pass the clock in?** So that a test can move time forward without waiting. The test gives a `FakeClock`, sets `clock.now = 2.0` and checks the second row of the table at once. The real service passes `time.monotonic`, a clock that never goes back. The usual clock, `time.time`, can jump when the computer corrects its time.

In the service, a `threading.Lock` surrounds `take`. Without it, two threads could both see the last token and both take it.

### What this limit does not cover

- **Requests without a key.** They are refused with 401 before the bucket. Refusing them still costs work. Limit by network address in the server in front of yours. Many people can share one address, so make that limit generous.
- **More than one process.** Each process has its own memory, so its own buckets. With 4 processes, a client gets up to 4 × 5 = 20 at once and 4 a second. Several processes need one shared counter, for example in Redis.
- **A flood from many machines.** That must be stopped before it reaches you, by the network provider.

## 6. Starting and stopping

In the last lesson `create_app` touched the data file while it built the app. Building an object should not change the disk. A **lifespan** function is the right place for work that happens once, before the first request and after the last:

```python
@asynccontextmanager
async def lifespan(app):
    data_file.touch(exist_ok=True)
    count = sum(1 for _ in read_entries(data_file))
    logger.info("started with %d entries", count)
    yield
    logger.info("stopped")

app = FastAPI(lifespan=lifespan)
```

The part before `yield` runs at the start. The server takes no request until it is done. The part after `yield` runs at a normal stop.

Reading the whole file once has a purpose. If a line is broken, the service refuses to start, and you see it during the update. Otherwise the first user finds it.

FastAPI's newest versions also offer a [dependency that lives as long as the app](https://fastapi.tiangolo.com/advanced/lifespan/), and the documentation now prefers it. The form above works in old and new versions, and you will see it in most existing code.

**A trap in tests.** `TestClient(app)` alone does not run the lifespan. `with TestClient(app) as client:` does. If something that is made at the start is missing in a test, look for the forgotten `with`.

## 7. Errors that help you and not a stranger

There are two kinds of error, and they need opposite treatment.

**Expected errors** are part of the design. Our file has a maximum size. When it is reached, the function raises its own exception, `StoreFull`, and a handler turns it into an answer:

```python
@app.exception_handler(StoreFull)
def store_full(request, error):
    return JSONResponse(status_code=507, content={"detail": "the store is full"})
```

507 means "insufficient storage".

**Unexpected errors** are bugs or broken data. Do not write a handler that sends `str(error)`. Our own `BadLine` message has the file's full path in it, which tells a stranger about your machine. Left alone, FastAPI sends a plain 500 with the words "Internal Server Error", and the details go to your log. That is right. Never run a public service with `debug=True`, which sends the traceback to the client.

The request id from lesson 1.21 connects the two: send it in a header, and a user can tell you which line of the log to read.

## 8. CORS, and what it does not protect

Suppose a web page from `https://spend.example` calls your service at `https://api.example`. The browser gets the answer, but does not let the page read it, unless your service says that this origin is welcome. An **origin** is the scheme, host and port together. The system is called **CORS**, cross-origin resource sharing.

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://spend.example"],
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "Content-Type"],
)
```

Before a request with JSON or with an unusual header, the browser first asks with an `OPTIONS` request, called a **preflight**. If the answer does not allow it, the real request is not sent.

People call CORS a protection for the server. It is not:

- **Only browsers follow it.** `curl` and Python scripts ignore it completely.
- **Some requests are sent anyway.** A [simple request](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CORS), such as a GET without special headers, reaches your server. Only the reading of the answer is blocked.

CORS protects the *user of a browser* from other pages. Your service is protected by keys. And a key inside a web page is no secret, because every visitor can read the page's code. Web pages need a login instead.

## 9. Signed tokens

A key must be looked up. With many services, each needs the list. A **JWT** (JSON Web Token) carries its facts along: "this is ana, valid until 15:00". It has three parts, joined by points: a header, the claims, and a signature.

The first two are not encrypted. They are only written in base64url, an alphabet of 64 safe characters. Three bytes are 24 bits, and each character holds 6 bits, so three bytes become four characters. Take the first three bytes of a JSON text that starts with `{"a`:

| | | | | |
|---|---|---|---|---|
| Bytes | `{` 01111011 | `"` 00100010 | `a` 01100001 | |
| In groups of 6 | 011110 | 110010 | 001001 | 100001 |
| As numbers | 30 | 50 | 9 | 33 |
| Character | e | y | J | h |

That is why these tokens start with `eyJ`: it is only `{"` in another alphabet. Anyone who holds a token can read it, so never put a secret inside.

The third part is what makes it useful. The issuer computes a signature from the first two parts and a secret. If someone changes `reader` to `writer` in the claims, the signature no longer fits, and they cannot make a new one without the secret. **Signed means nobody can change it. It does not mean nobody can read it.**

The lab file has a small `sign_token` for learning. For real work use a maintained library such as [PyJWT](https://pyjwt.readthedocs.io/en/stable/usage.html):

```python
claims = jwt.decode(token, SECRET, algorithms=["HS256"], options={"require": ["exp"]})
```

Name the allowed algorithms yourself. Never take them from the token, because the attacker wrote the token. `exp` is the time when it ends, and requiring it avoids tokens that live for ever.

The price is that you cannot easily take a token back. The server looks nothing up, so a stolen token works until it ends. Make tokens short-lived.

**OAuth** is the system behind "log in with...". A separate login server checks the person and gives the app a token with limited rights and a limited life. Your service only checks the token. Do not write a login server yourself.

| You have | Use |
|---|---|
| A few programs that call your service | random keys |
| People who log in | an existing login service and its tokens |
| Several services that trust one issuer | signed tokens |

Spendlog has a few programs, so it uses keys.

## 10. The lab

The lab file holds the service and its tests. The tests use the eight lines, two keys made fresh for each run, and a clock that only moves when told.

> Run it yourself: from the `code/` folder, `uv run --with "fastapi[standard]" --with pytest pytest -v protected_service.py`

What to look at:

- `test_no_key_and_wrong_key_look_the_same`: both are 401 with equal bodies, and the file is unchanged.
- `test_limit_matches_the_hand_sum`: replays the table in section 5. If it fails, compare the first wrong status with the row.
- `test_unexpected_error_tells_nothing`: breaks the file while the service runs, and checks that the answer does not contain its name.

Now test the tests. Remove the `if not caller.can_write` lines from `require_writer` and run again. Exactly one test should fail. If none had failed, the 403 would have been a promise that nobody checks. Do the same with the `min(...)` in the bucket: no test notices. Exercise 4 closes that gap.

To try it with `curl`, first make a key:

> Run it yourself: `uv run --with "fastapi[standard]" --with pytest protected_service.py key ana write`

It shows the key once, and the text for `SPENDLOG_KEYS`. The start of the file shows how to start the server with it.

## Exercises

**1. Predict.** Which status does each request get, with a full bucket? (a) `GET /health` without a key. (b) `POST /entries` with the read key and an amount of `-5`. (c) `POST /entries` without a key and with the body `{"day": `.

**2. By hand.** A bucket has 10 places and gains 0.5 tokens a second. It is full. A client sends 3 requests every second, starting at time 0. When is the first one refused?

**3. Change.** Give each owner their own limit, for example 5 places for `ana` and 20 for `report`.

**4. Write.** Write a test that fails if `min(...)` is removed from `take`.

**5. Fix.** A colleague writes `if key == os.environ["KEY"]:` and starts the service without setting `KEY`. Then they "repair" the crash with `os.environ.get("KEY", "")`. What is now wrong?

**6. Design.** The key `ana` was posted in a public chat. List your steps, in order.

<details>
<summary>Answers</summary>

**1.** (a) 200. The route asks for no key. (b) 403. All dependencies run before the body is checked against the model. The read key passes `require_key` and the bucket, and `require_writer` refuses. (c) 422. The JSON is parsed before the dependencies run.

**2.** Before the requests at time $t$ (while the bucket is never full again) there are $10 - 2.5t$ tokens, because each second takes 3 and gives 0.5. At 0 s: 10, then 7. At 1 s: 7.5, then 4.5. At 2 s: 5, then 2. At 3 s: 2.5, so two pass, and the third request at **3 s** is refused.

**3.** Add `places: int = 5` to `KeyRecord`, read it as a fourth field in `parse_records`, and build each bucket with `TokenBucket(r.places, per_second, clock)`. The dependency does not change, because it already looks up the bucket by owner.

**4.**

```python
def test_bucket_never_holds_more_than_its_places():
    clock = FakeClock()
    bucket = TokenBucket(5, 1.0, clock)
    clock.now = 1000.0
    assert [bucket.take() for _ in range(6)] == [0.0] * 5 + [1.0]
```

Without `min`, the bucket would hold 1,005 tokens and the sixth request would pass.

**5.** The expected key is now the empty text. A client that sends an empty header may match it, so a missing setting has opened the service. Security settings must have no default. Stop at the start with a clear message. There is also `==` where `compare_digest` belongs, and the server holds the key itself instead of its hash.

**6.** First cancel the key: remove its hash from the settings and restart, because every minute counts. Then make a new key and send it to the owner by a private way. Then read the log for entries added by `ana` since the leak, and check them with the owner. Last, ask how it reached the chat, and change that. Deleting the chat message is fine, but it is not a repair: someone may have copied it.
</details>

## Check yourself

<details>
<summary>Why is a fast hash fine for a random key and wrong for a password?</summary>

A random key of 32 bytes cannot be guessed at any speed. A password can, so each guess must be made slow.
</details>

<details>
<summary>What do the two numbers of a token bucket control?</summary>

The places set the largest burst. The speed sets the long-run rate.
</details>

<details>
<summary>You set CORS to one origin. Can a script on another machine still call the service?</summary>

Yes. Only browsers follow CORS. The script is stopped by the key check.
</details>

<details>
<summary>Can a user read the claims in their JWT? Can they change them?</summary>

They can read them. If they change them, the signature no longer fits and the server refuses the token.
</details>

## Summary

- 401 means "who are you?", 403 means "I know you, and no".
- Keys are random, stored as hashes, compared in constant time and sent in a header.
- A dependency puts one check in front of many routes, and a test can replace it.
- A token bucket allows short bursts and a steady rate. Ours counts per owner and per process.
- Expected errors get their own exception and answer. Unexpected ones get a plain 500 and a full log.
- CORS protects browser users. A JWT is signed, not hidden.

**Next: [1.27 Async and streaming](27-async-and-streaming.md).** The service is now safe from strangers. It can still be stopped by one slow line of your own code.

## Further reading

- [FastAPI: Security](https://fastapi.tiangolo.com/tutorial/security/). Goes on to logins with tokens.
- [Python `secrets`](https://docs.python.org/3/library/secrets.html). Short, with a section on how many bytes to use.
- [OWASP REST Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/REST_Security_Cheat_Sheet.html). A good checklist before you publish a service.
