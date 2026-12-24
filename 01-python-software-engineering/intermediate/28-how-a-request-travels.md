# 1.28 How a Request Travels

"The site is down." That tells you almost nothing. A name may not be found, a certificate may be out of date, or the program may have crashed. Each fault has a different repair, and often a different person to call.

In this part, Spendlog becomes a service on a network. First we follow one request from start to finish.

By the end you will be able to:

- name the stages of a request, and say which one failed from what you see
- read and write an HTTP message by hand, down to the byte count
- choose a method and a status code, and say what each one promises
- work out why ten requests on one connection are faster than ten on ten connections
- build a tiny server

**You need:** bytes and UTF-8 from [1.3](../beginner/03-text.md), JSON from [1.8](../beginner/08-files-and-iterators.md), and the terminal from [1.13](../beginner/13-the-shell.md). **Time:** about 2.5 hours with the lab.

The server is in [`code/tiny_server.py`](../code/tiny_server.py). It uses only the standard library.

## 1. One complaint, five faults

Suppose Spendlog runs at `https://spendlog.example/totals`. A user says it does not work. Restarting the server and hoping helps with only some of the possible faults:

| Stage | What it does | What the user sees when it fails |
|---|---|---|
| DNS | turns the name into an address | "could not resolve host" |
| TCP | opens a connection to that address | "connection refused", or a long silence |
| TLS | checks who the server is, and encrypts | a certificate or handshake error |
| HTTP | carries the question and the answer | a status code such as 404 or 503 |
| Your program | works out the answer | 500, a wrong number, or silence |

Each stage needs the one before it. That gives us a useful rule: **an error from a later stage proves that the earlier stages worked.** If you received a 500, do not spend the afternoon on DNS.

The **client** is the program that asks. The **server** is the program that waits for questions and answers them.

## 2. DNS: from a name to an address

Machines on a network are found by an **IP address**, such as `192.0.2.10`. **DNS** (the domain name system) is the shared table that connects names to addresses.

Your program asks a **resolver**, usually run by your internet provider or your company. If the resolver does not know the answer, it works from the right end of the name. For `spendlog.example` it asks a root server who looks after `example`. That server says who looks after `spendlog.example`, and that one knows the address.

Every answer carries a lifetime in seconds, called the **TTL** (time to live). Until it runs out, the resolver may repeat the old answer without asking again. This explains a common puzzle: you move a service to a new address, and some users still reach the old one.

One machine can run many programs, so we also need a **port**, a number from 1 to 65535 that says which program we want. HTTPS uses 443 and HTTP uses 80 unless the URL says otherwise. The address `127.0.0.1` always means "this same computer".

## 3. TCP: a connection made of messages

A network carries small **packets**. They can be lost, arrive twice, or arrive in the wrong order. **TCP** is the set of rules that hides this. Each side numbers its bytes, and missing parts are sent again. Your program sees a clean stream, in order.

To start, the client sends a short message, the server answers, and the client confirms. The client may send its data right after that. So the wait is one **round trip**: the time for a message to go there and an answer to come back.

This can fail in two very different ways:

- **Refused.** The machine answered at once and said that no program is listening on that port. The program is not running, or it listens somewhere else.
- **Silence.** Nothing came back at all. The address may be wrong, the machine may be off, or a firewall may be throwing your packets away without a word. A client can wait here for a long time (lesson 1.29).

**TCP gives you a stream of bytes, not messages.** If the client sends 100 bytes in one go, the server may receive 60 and then 40. Something in the data itself must say where a message ends.

## 4. TLS: the right server, and nobody listening

Anyone on the way can read plain TCP. **TLS** turns `http` into `https`. It gives three things:

- **Privacy.** Others see that you talk to that address, but not what you say.
- **No silent changes.** If a byte is altered on the way, the receiver notices.
- **Identity.** The server shows a **certificate**, a signed statement that ties its name to a public key. It then proves that it holds the matching private key. Your computer keeps a list of the signers it accepts.

In TLS 1.3 this takes one round trip. The client sends its half of a key exchange. The server sends its own half, its certificate and the proof. Both now hold the same secret, and the client can send its request.

The usual failures are a certificate that has expired, one made for another name, or one signed by somebody your computer does not know. The tempting repair is to turn the check off, for example with `curl -k`. That leaves you with a private conversation with a stranger. And even a good certificate does not say that the server is honest, only that it owns the name.

## 5. What the journey costs

Distance costs time. We count with an example value of 50 ms for every round trip, and a server that needs no time to think.

![Four round trips: DNS, TCP, TLS and HTTP](../images/request-round-trips.svg)

That is $4 \times 50 = 200$ ms, and only the last 50 ms did what we wanted.

Now make ten requests, one after the other. If each one starts from nothing, the cost is $10 \times 200 = 2000$ ms. But HTTP/1.1 keeps a connection open unless one side asks to close it. If we reuse it, we pay for the preparation once:

$$
200 + 9 \times 50 = 650 \text{ ms}
$$

If only the address is remembered, and each request opens a new connection, the total is $50 + 10 \times 150 = 1550$ ms. So most of the saving comes from the connection, not from DNS. This is why HTTP libraries offer a client object that you keep.

Newer versions keep the meaning of the messages. HTTP/2 packs many requests into one connection at the same time. HTTP/3 replaces TCP with QUIC, which sets up the connection and the encryption together.

## 6. The message

In HTTP/1.1 the message is plain text, so you can write one by hand. This request sends one note:

```text
POST /measure HTTP/1.1
Host: 127.0.0.1:8023
Content-Type: application/json
Content-Length: 17

{"note": "café"}
```

It has four parts:

1. **The request line.** A method (what to do), a target (to what), and the version.
2. **Headers.** One `Name: value` on each line. Upper and lower case do not matter in the name. `Host` is needed because one address can serve many names. `Content-Type` says how to read the body.
3. **An empty line.** It marks the end of the headers.
4. **The body.** Any bytes at all, and often none.

Lines end with two invisible characters, `\r\n`. So the empty line shows up in the stream as `\r\n\r\n`.

A response has the same shape. Only the first line differs: version, status code and a short reason, such as `HTTP/1.1 200 OK`.

### Where does the body end?

The empty line ends the headers, but the body can contain anything, including empty lines. So the sender says how long it is. `Content-Length` counts **bytes, not characters**. Count our body:

| Piece | Characters | Bytes in UTF-8 |
|---|---|---|
| `{` | 1 | 1 |
| `"note"` | 6 | 6 |
| `:` and a space | 2 | 2 |
| `"café"` | 6 | 7 |
| `}` | 1 | 1 |
| Total | **16** | **17** |

The letter é takes two bytes. If a program writes `len(text)` into the header, it sends 16. The server then reads 16 bytes, and the last one, the closing brace, is left behind. Worse, on a connection that stays open, that lost `}` becomes the first byte of the next request. Every test with plain English text passes. The repair is one step: encode first, then count the bytes.

When the length is not known in advance, HTTP/1.1 can send the body in **chunks**, each with its own length. Lesson 1.33 uses this.

## 7. Methods are promises

The method says what you want. It also makes promises that every program on the way may rely on:

- **Safe:** the client is only reading. It does not ask for any change.
- **Idempotent:** sending the same request several times is meant to have the same effect on the server as sending it once.

| Method | Meaning | Safe | Idempotent |
|---|---|---|---|
| GET | read a thing | yes | yes |
| POST | create a thing, or start some work | no | no |
| PUT | store this as the full content at this address | no | yes |
| PATCH | change part of a thing | no | not promised |
| DELETE | remove a thing | no | yes |

"Same effect" is about the state of the server, not about the reply. Delete entry 7 twice: the first reply may be 200 and the second 404. In both cases entry 7 is gone, so DELETE is idempotent.

PATCH depends on what you send. "Set the note to lunch" can be repeated. "Add 100 cents" cannot: twice adds 200. So never assume that a PATCH may be repeated.

Why care? If the connection breaks before the reply, you cannot know whether the server did the work. With an idempotent method you simply send it again. With POST you might buy two cinema tickets. Lesson 1.29 solves that.

**The promises are made by you, not enforced by HTTP.** Suppose someone writes a route `GET /entries/7/delete`. A search engine follows every link it finds, and it may, because GET says "I am only reading". The entries disappear, and the author of the route is to blame.

## 8. Status codes are for programs

The first digit gives the family:

| Family | Meaning | Codes you will use |
|---|---|---|
| 2xx | it worked | 200 OK, 201 Created, 204 No Content |
| 3xx | look elsewhere, or use your copy | 301, 308 moved for good, 304 not changed |
| 4xx | the request is wrong; the same request will probably fail again | 400, 401, 403, 404, 405, 409, 422, 429 |
| 5xx | the server failed with a request that may be fine | 500, 502, 503, 504 |

Some of these are often mixed up:

- **401 and 403.** 401 means "I do not know who you are". 403 means "I understood, and the answer is no".
- **400 and 422.** 400 says the request itself cannot be read, for example broken JSON. 422 says it can be read but the content makes no sense, for example a purchase of -500.
- **500, 502, 503, 504.** 500 is a fault inside the program. 503 says "not now, I am overloaded or being repaired". 502 and 504 come from a machine in front: the program behind it gave a bad answer, or none in time.

**The common mistake is 200 with an error inside.** The server replies `200 OK` with the body `{"error": "file not found"}`. A person understands. But the client library sees success, a monitor counts a good request, and a cache may serve the error to others. Use the code for the outcome and the body for the details.

## 9. JSON on the wire

JSON is text with six kinds of value: object, array, string, number, `true` or `false`, and `null`. Between two programs, perhaps in different languages, a few points need care:

- **Encoding.** JSON exchanged between systems must be UTF-8. Python's `json.dumps` writes é as `\u00e9` unless you pass `ensure_ascii=False`. Both are valid. Our note then has 21 characters and 21 bytes instead of 16 and 17.
- **Numbers.** JSON does not say how precise a number must be. Many readers use the same 64-bit floats as Python's `float`, which hold every whole number only up to $2^{53}$. Send long ids as text. Spendlog sends amounts as text too, such as `"12.50"`, so that no reader turns money into a float by accident.
- **No dates and no `NaN`.** Send a date as text, such as `"2026-03-01"`. Python writes `NaN` for a missing float, which is not JSON. `json.dumps(data, allow_nan=False)` raises an error instead.
- **Absent and null.** `{}` and `{"note": null}` are different messages. Decide what each one means.

## 10. Naming things: REST in one page

**REST**, as the word is used at work, is a set of habits for HTTP APIs. The main one: **the URL names a thing, and the method says what to do with it.**

| Request | Meaning |
|---|---|
| `GET /entries` | list the entries |
| `GET /entries?category=food` | list some of them |
| `POST /entries` | add an entry; reply 201 and say where the new one lives |
| `DELETE /entries/7` | remove one |
| `GET /totals` | read the totals |

Use plural nouns. Put what identifies the thing in the path, and put choices about the list, such as filters, after the `?`. Never put a secret in a URL, because URLs end up in logs and browser history.

Nobody stores a "totals" thing; it is worked out each time. A resource is whatever is useful to name. The gain is that others can guess: a colleague who has seen `/entries` knows how to delete number 7 without asking.

## 11. Build a server on a plain socket

A **socket** is the operating system's handle for one end of a connection. You read and write bytes, much like a file. Here is the heart of the reader in `tiny_server.py`:

```python
def read_request(conn):
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            raise BadRequest("the connection closed before the blank line")
        data += chunk
        ...                                    # refuse a head that is too long
    head, body = data.split(b"\r\n\r\n", 1)
    method, target, headers = parse_head(head)
    ...                                        # check Content-Length first
    length = int(length_text)
    while len(body) < length:
        chunk = conn.recv(4096)
        if not chunk:
            raise BadRequest("the connection closed in the middle of the body")
        body += chunk
    return method, target, headers, body[:length]
```

`recv(4096)` means "give me what has arrived, at most 4096 bytes". So the first loop reads until the empty line has arrived, and the second until the body is complete. An empty result means that the other side closed the connection. Without that check the loop would never end.

Writing the answer is the same thing in reverse. `build_response` turns the payload into JSON, encodes it, counts the bytes, and only then writes the head:

```python
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Length": str(len(body)), ...}      # bytes, not characters
```

It adds `Connection: close`, because this server closes after every answer. Between reading and writing sits `route`, which looks at the method and the path and picks an answer. It knows `GET /totals`, and `POST /measure`, which counts the characters and bytes of the JSON you send.

**Never put this server on a network.** It serves one client at a time, so one slow client blocks everybody. It does not know chunked bodies or TLS.

> Run it yourself: `uv run tiny_server.py 5` in the `code` folder, and leave it running. It answers five requests and stops.

In a second terminal, ask for the totals:

```bash
curl -v http://127.0.0.1:8023/totals
```

`-v` makes curl show its work. Lines with `*` describe the connection, lines with `>` were sent, and lines with `<` were received. Find the request line, the empty line and the status line.

Now send the note:

```bash
curl -v http://127.0.0.1:8023/measure \
  -H "Content-Type: application/json" -d '{"note": "café"}'
```

`-d` adds a body and changes the method to POST. Compare the `Content-Length` that curl sent with the counts in the reply. If the byte count is not 17, your terminal is probably not using UTF-8.

## 12. Lab: break each stage on purpose

Produce each fault, and write down the message and the **exit code**. Show the exit code with `echo $?` right after the command.

| Break | Command | Exit code in curl's manual |
|---|---|---|
| The name | `curl -v https://spendlog.invalid/` | 6, could not resolve host |
| The connection | `curl -v http://127.0.0.1:8023/totals` with the server stopped | 7, failed to connect |
| TLS | `curl -v https://127.0.0.1:8023/totals` with the server running | 35, the handshake failed |
| The path | `curl -v http://127.0.0.1:8023/nothing` with the server running | 0, although the status is 404 |

Names ending in `.invalid` never exist. The third command speaks TLS to a server that expects plain text. Our server waits ten seconds for the end of a head that never comes, then gives up. That uses one of its five requests.

If the first gives something other than 6, something on your network answers for names that do not exist. If the second connects, an old server is still running. The last one surprises people: for curl, a 404 is a completed conversation, so the exit code is 0. In a script add `--fail`, which turns 400 and above into exit code 22. Otherwise `set -e` from lesson 1.13 will not stop on them.

Next, measure the stages against a real site:

```bash
curl -s -o /dev/null -w 'dns %{time_namelookup}\ntcp %{time_connect}\ntls %{time_appconnect}\nfirst byte %{time_starttransfer}\n' https://example.com/
```

Each number counts from the start, so subtract the one before to get the length of a stage. "First byte" minus "tls" contains one round trip **and** the server's own work. Run it five times. If the DNS part shrinks after the first run, an answer was remembered. If TCP is small but the first byte is late, the time goes into the server. If every stage is slow, suspect your connection.

## 13. Where this picture is too simple

- **There is usually something in between.** A proxy, a load balancer or a cache may answer instead of your program.
- **HTTP is stateless.** The server does not remember you. You send a token or cookie every time (lesson 1.31).
- **No reply is not proof of failure.** The work may be done and only the answer lost. That is the subject of the next lesson.

## Exercises

**1. Predict.** The server from section 11 gets `GET /measure`. Which status code does it send, and which extra header? Then try it with curl.

**2. Work out.** A round trip takes 80 ms and the server needs no time. The address is already remembered. How long do 20 requests take, one after the other, with a new TLS 1.3 connection each time? And on one connection?

**3. Repair.** Find two mistakes.

```python
def reply(conn, payload):
    text = json.dumps(payload, ensure_ascii=False)
    head = f"HTTP/1.1 200 OK\nContent-Length: {len(text)}\n\n"
    conn.sendall((head + text).encode("utf-8"))
```

**4. Change and design.** Add `GET /totals/food` and the other categories to `route`. An unknown category must give 404. Then choose method and path for setting the monthly limit for food, where repeating must be harmless.

**5. Diagnose.** Name the stage, and what you check first. (a) "Connection refused" straight away. (b) Certificate error, since this morning, for everybody. (c) 502 for one route only. (d) After yesterday's move, a colleague still reaches the old version.

<details>
<summary>Answers</summary>

**1.** 405, with `Allow: POST`. The path exists, but not with this method.

**2.** New connections: TCP, TLS and the request make 3 round trips, so $20 \times 3 \times 80 = 4800$ ms. One connection: $3 \times 80 + 19 \times 80 = 240 + 1520 = 1760$ ms.

**3.** It counts characters, not bytes, so any letter such as é cuts the body short. And it ends lines with `\n` where HTTP says `\r\n`. Encode the body first, take `len` of the bytes, and join the head with `\r\n`.

**4.** Put this before the final `return`:

```python
    if path.startswith("/totals/"):
        if method != "GET":
            return 405, {"error": "use GET"}, {"Allow": "GET"}
        category = path.removeprefix("/totals/")
        if category not in TOTALS:
            return 404, {"error": "no such category"}, {}
        return 200, {category: TOTALS[category]}, {}
```

For the limit: `PUT /limits/food` with the full value. PUT says "make it this", so a repeat changes nothing.

**5.** (a) TCP. Is the program running, and on which port? (b) TLS. Look at the end date of the certificate. (c) The program. The stages before it are shared by all routes, so they work. Read the program's log for that route. (d) DNS. Your colleague's resolver still remembers the old address. Compare the addresses you both get.
</details>

## Check yourself

<details>
<summary>Why does the server need two loops to read one request?</summary>

TCP delivers a stream in pieces of any size. One loop reads until the empty line ends the headers. The other reads until the body has as many bytes as `Content-Length` says.
</details>

<details>
<summary>DELETE gives 200 and then 404. Is it still idempotent?</summary>

Yes. After both calls the thing is gone. The reply does not matter.
</details>

## Summary

- A request goes through DNS, TCP, TLS, HTTP and your program, in that order. An error from a later stage clears the earlier ones.
- An HTTP message is a first line, headers, an empty line and a body. `Content-Length` counts bytes.
- Setting up a connection costs round trips. Reuse it.
- Safe and idempotent are promises about methods. Keep them.
- The status code is for programs. The body explains.

**Next: [1.29 Calling an API that Fails](29-calling-an-api.md).** We write a client that keeps working when these stages fail, without making things worse.

## Further reading

- [RFC 9110, HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html). Read sections 9 (methods) and 15 (status codes). PATCH is in [RFC 5789](https://www.rfc-editor.org/rfc/rfc5789.html).
- Ilya Grigorik, [*High Performance Browser Networking*](https://hpbn.co/). Free online.
- [The curl manual](https://curl.se/docs/manpage.html), with all exit codes and variables for `-w`.
- [Python's socket HOWTO](https://docs.python.org/3/howto/sockets.html). More on why one `recv` is not one message.
