"""Call a chat model: messages, a history that you keep, the bill, and calls that fail.

What was tried: `check` below, against the toy server in this file, on a CPU. What was not tried: `talk --url`
with a real model. It is written from the documentation of `transformers serve`, read on 24 December 2026.

python code/chat_call_lab.py check             # the hand sums and the toy server, nothing to install
python code/chat_call_lab.py talk              # type questions, see the tokens of each call
python code/chat_call_lab.py talk --forget     # the same, but the history is not sent
python code/chat_call_lab.py talk --url http://localhost:8000/v1 --model Qwen/Qwen2.5-1.5B-Instruct

If a server wants a key, put it in the environment variable MODEL_API_KEY.
"""
import argparse
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DAY_PRICES = {"cement mixer": 31, "floor sander": 66, "tile cutter": 65,
              "water pump": 17, "generator": 45, "carpet cleaner": 63}
RULES = ("You answer customers of Oddwell Tool Hire. Use only this price list, in pounds for one day. "
         + " ".join(f"{tool}: {price}." for tool, price in DAY_PRICES.items()))
READ_PRICE, WRITE_PRICE = 2, 10                       # dollars per million tokens, one model of lesson 7.18
NUMBERS = {w: n for n, w in enumerate("one two three four five six seven eight nine ten".split(), 1)}


# ---------- 1. The bill of a long talk ----------
def reads(turns, fixed=800, question=20, answer=40):
    """Tokens read in a whole talk. Call t reads the fixed part, t questions and t - 1 old answers."""
    return sum(fixed + question * t + answer * (t - 1) for t in range(1, turns + 1))


def cost(read, written, read_price=READ_PRICE, write_price=WRITE_PRICE):
    """Dollars, with prices per million tokens."""
    return (read * read_price + written * write_price) / 1_000_000


# ---------- 2. The history ----------
def words(messages):
    return sum(len(m["content"].split()) for m in messages)


def shorten(messages, most_words):
    """Drops the oldest question together with its answer until the rest fits. Keeps the system message."""
    system = [m for m in messages[:1] if m["role"] == "system"]
    rest = messages[len(system):]
    while words(system + rest) > most_words and len(rest) > 2:
        rest = rest[2:]
    return system + rest


# ---------- 3. The call ----------
def ask(base_url, messages, model="toy", max_tokens=200, key=None, timeout=60, tries=3):
    """One call to a chat model. Tries again only after 429, 5xx or a timeout."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers)
    for attempt in range(tries):
        wait = random.uniform(0, min(8, 0.5 * 2 ** attempt))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.load(response)
            choice = data["choices"][0]
            return {"text": choice["message"]["content"], "stopped": choice["finish_reason"],
                    "read": data["usage"]["prompt_tokens"], "written": data["usage"]["completion_tokens"]}
        except urllib.error.HTTPError as error:       # the server answered, with a bad status
            problem = f"status {error.code}: {error.read().decode(errors='replace')[:300]}"
            again = error.code == 429 or error.code >= 500
            asked = error.headers.get("Retry-After", "")
            if asked.isdigit():
                wait += int(asked)
        except (urllib.error.URLError, TimeoutError) as error:
            reason = getattr(error, "reason", error)
            problem, again = f"no answer: {reason}", isinstance(reason, TimeoutError)
        if not again or attempt == tries - 1:
            raise RuntimeError(f"gave up after {attempt + 1} of {tries} tries, {problem}")
        time.sleep(wait)


# ---------- 4. A toy server that speaks the common format ----------
def toy_reply(messages, max_tokens):
    """Not a language model: a few rules about day prices. Returns (text, reason why it stopped).

    It knows only what is in `messages`, like a real model. It counts words as tokens. Real tokens are pieces
    of words, so real counts are higher.
    """
    everything = " ".join(m["content"] for m in messages).lower()
    prices = {tool: int(p) for tool, p in re.findall(rf"({'|'.join(DAY_PRICES)}): (\d+)", everything)}
    talk = " ".join(m["content"] for m in messages if m["role"] != "system").lower()
    named = re.findall("|".join(DAY_PRICES), talk)    # the last one named is the one we talk about
    last = messages[-1]["content"].lower()
    days = re.search(rf"\b(\d+|{'|'.join(NUMBERS)}) days?\b", last)
    if not days and not re.search("|".join(DAY_PRICES), last):
        text = "I only know prices for a number of days."
    elif not named:
        text = "Which tool do you mean?"
    elif named[-1] not in prices:
        text = "I have no price for that tool."
    else:
        n = 1 if not days else NUMBERS.get(days[1]) or int(days[1])
        text = f"{n * prices[named[-1]]} pounds"
    pieces = text.split()
    return " ".join(pieces[:max_tokens]), "length" if len(pieces) > max_tokens else "stop"


SENT = []                                             # every status that the toy server has sent


@contextmanager
def serve_toy():
    """Runs the toy on a free port of this computer and gives its address."""
    was_busy = set()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            messages = body.get("messages")
            if self.path != "/v1/chat/completions":
                return self.send(404, {"error": "unknown address"})
            if not messages:
                return self.send(400, {"error": "messages must not be empty"})
            last = messages[-1]["content"]
            if "busy" in last.lower() and last not in was_busy:
                was_busy.add(last)
                return self.send(429, {"error": "too many requests"})
            text, stopped = toy_reply(messages, body.get("max_tokens", 200))
            self.send(200, {
                "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": stopped}],
                "usage": {"prompt_tokens": words(messages), "completion_tokens": len(text.split())}})

        def send(self, status, data):
            SENT.append(status)
            payload = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):                 # keep the terminal quiet
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()


# ---------- 5. Commands ----------
def talk(url, model, forget, most_words):
    history = [{"role": "system", "content": RULES}]
    read = written = 0
    print("Ask about a tool and a number of days. An empty line ends the talk.")
    while True:
        try:
            question = input("you: ").strip()
        except EOFError:
            break
        if not question:
            break
        history.append({"role": "user", "content": question})
        view = [history[0], history[-1]] if forget else shorten(history, most_words)
        try:
            reply = ask(url, view, model=model, key=os.environ.get("MODEL_API_KEY"))
        except RuntimeError as error:
            history.pop()                             # a question without an answer does not stay
            print(f"     [{error}]")
            continue
        history.append({"role": "assistant", "content": reply["text"]})
        read, written = read + reply["read"], written + reply["written"]
        print(f"it:  {reply['text']}")
        print(f"     [{len(view)} messages sent, {reply['read']} tokens read, {reply['written']} written, "
              f"stopped: {reply['stopped']}; so far {cost(read, written):.6f} dollars]")


def check():
    # section 4 and exercises 1 and 2, by hand
    assert reads(10) == 10 * 800 + 20 * 55 + 40 * 45 == 10_900
    assert reads(40) == 40 * 800 + 20 * 820 + 40 * 780 == 79_600
    assert math.isclose(cost(10_900, 400), 0.0258) and math.isclose(cost(79_600, 1_600), 0.1752)
    assert round(0.1752 / 0.0258, 1) == 6.8
    assert reads(5) == 4_700 and math.isclose(cost(4_700, 200), 0.0114)
    own = [20 * t + 40 * (t - 1) for t in range(1, 21)]
    assert own[13] == 800 and next(t for t, x in enumerate(own, 1) if x > 800) == 15

    system = {"role": "system", "content": RULES}
    first = [{"role": "user", "content": "How much is the cement mixer for one day?"},
             {"role": "assistant", "content": "31 pounds"}]
    second = {"role": "user", "content": "And for three days?"}

    # section 5: a question leaves together with its answer, the system message stays
    full = [system, *first, second]
    assert shorten(full, 1000) == full and shorten(full, words(full) - 1) == [system, second]
    assert shorten([*first, second], 5) == [second]

    with serve_toy() as url:
        # sections 2 and 3: the same question, with and without the history
        assert ask(url, [system, first[0]])["text"] == "31 pounds"
        reply = ask(url, full)
        assert (reply["text"], reply["stopped"]) == ("93 pounds", "stop")
        assert (reply["read"], reply["written"]) == (words(full), 2)
        assert ask(url, [system, second])["text"] == "Which tool do you mean?"
        cut = ask(url, full, max_tokens=1)
        assert (cut["text"], cut["stopped"]) == ("93", "length")

        # section 6: busy is tried again, our own mistake is not
        SENT.clear()
        assert ask(url, [system, {"role": "user", "content": "Busy? The generator for 2 days"}])["text"] == "90 pounds"
        assert SENT == [429, 200]
        SENT.clear()
        try:
            ask(url, [])
        except RuntimeError as error:
            assert "status 400" in str(error)
        else:
            raise AssertionError("an empty list must fail")
        assert SENT == [400]
    print("All sums and all toy calls are as the lesson says.")


def main():
    parser = argparse.ArgumentParser(description="Call a chat model and keep the talk going.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    t = commands.add_parser("talk")
    t.add_argument("--url", help="address of a server, up to and including /v1 (default: the toy)")
    t.add_argument("--model", default="toy")
    t.add_argument("--forget", action="store_true", help="send no history")
    t.add_argument("--most", type=int, default=2000, help="most words to send; the oldest pairs go first")
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.url:
        talk(args.url, args.model, args.forget, args.most)
    else:
        with serve_toy() as url:
            talk(url, args.model, args.forget, args.most)


if __name__ == "__main__":
    main()
