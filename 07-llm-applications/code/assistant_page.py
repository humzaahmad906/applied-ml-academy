"""A page for a document assistant: streaming, sources, thumbs, a login and a spending limit.

What was tried: `check` below, with the toy assistant, on a CPU, through FastAPI's test client, and the page's
own JavaScript for reading a stream. What was not tried: ModelAssistant (it downloads a model), and the
Streamlit and Gradio pages (written from their documentation of 23 December 2026).

python code/assistant_page.py check                              # hand sums and the web service, no model
python code/assistant_page.py invite ana                         # one password for one person, and its hash
ASSISTANT_USERS=ana:<hash> python code/assistant_page.py serve   # then open http://127.0.0.1:8000
streamlit run code/assistant_page.py -- streamlit                # needs: uv pip install streamlit
python code/assistant_page.py gradio                             # needs: uv pip install gradio

Add `model` at the end of a serve, streamlit or gradio line to use Qwen2.5-0.5B-Instruct and not the toy.
"""
import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from answers_lab import REFUSAL, STOP, build_prompt, check_citations
from bm25_lab import BM25, tokenize

DATABASE = Path(__file__).resolve().parent / "runs" / "assistant_page.db"
PAGES = {
    "returns.md": "Items can be returned within 30 days of delivery. The buyer pays for the return parcel.",
    "delivery.md": "Standard delivery takes 3 to 5 working days. Express delivery takes 1 working day. "
                   "Express delivery costs 9 dollars.",
    "warranty.md": "Power tools have a warranty of 2 years. The warranty does not cover batteries.",
}
# Dollars per million tokens equals millionths of a dollar per token, so the sums below stay whole numbers.
READ_PRICE, WRITE_PRICE = 2, 10                       # the example prices from lesson 7.18
MAX_READ, MAX_WRITTEN = 1500, 300                     # tokens, for one question
MAX_QUESTION = 500                                    # characters
KEEP_DAYS = 30                                        # the page promises this to its readers
DAY_LIMIT, USER_LIMIT = 5_000_000, 240_000            # millionths of a dollar: $5 for all, $0.24 for one person


def price(read, written):
    """Cost of one answer in millionths of a dollar."""
    return math.ceil(read * READ_PRICE + written * WRITE_PRICE)


# ---------- 1. The assistant: one generator, and it knows nothing about pages ----------
class ToyAssistant:
    """Searches three help pages and copies the best sentence. No model, so you can test the page for free."""
    def __init__(self, pages=PAGES, pause=0.0):
        self.names, self.texts, self.pause = list(pages), list(pages.values()), pause
        self.bm25 = BM25(dict(enumerate(self.texts)))

    def search(self, question, keep=2):
        words = " ".join(w for w in tokenize(question) if w not in STOP)
        return [i for i, _ in self.bm25.search(words, keep)]

    def write(self, question, passages):
        """Yields the answer in small pieces. Only called when there is at least one passage."""
        words = set(tokenize(question)) - STOP
        best = max(re.split(r"(?<=\.)\s+", passages[0]), key=lambda s: len(words & set(tokenize(s))))
        for word in f"{best.rstrip('.')} [1].".split(" "):
            time.sleep(self.pause)
            yield word + " "

    def count(self, text):
        return len(text.split())

    def prompt_size(self, question, passages):
        return self.count(build_prompt(question, passages))

    def answer(self, question):
        """Yields ("sources", list), then ("text", piece) many times, then ("end", dict)."""
        found = self.search(question)
        while found and self.prompt_size(question, [self.texts[i] for i in found]) > MAX_READ:
            found.pop()                               # keeps the promise that the spending limit is built on
        passages = [self.texts[i] for i in found]
        yield "sources", [{"n": n, "name": self.names[i], "text": self.texts[i]} for n, i in enumerate(found, 1)]
        pieces = []
        for piece in self.write(question, passages) if passages else [REFUSAL]:
            pieces.append(piece)
            yield "text", piece
        text = "".join(pieces).strip()
        check = check_citations(text, passages)
        yield "end", {"answer": text, "ok": check["ok"], "refused": check["refused"],
                      "problems": sorted({s["problem"] for s in check["sentences"] if s["problem"]}),
                      "read": self.prompt_size(question, passages), "written": self.count(text)}


class ModelAssistant(ToyAssistant):
    """The same search, with a real model that writes token by token."""
    def __init__(self, pages=PAGES):
        super().__init__(pages)
        from answers_lab import Reader
        self.reader = Reader()
        self.one_at_a_time = threading.Lock()

    def count(self, text):
        return len(self.reader.tok.encode(text))

    def prompt(self, question, passages):
        return self.reader.tok.apply_chat_template([{"role": "user", "content": build_prompt(question, passages)}],
                                                   tokenize=False, add_generation_prompt=True)

    def prompt_size(self, question, passages):
        return self.count(self.prompt(question, passages))      # with the system text and markers of the template

    def write(self, question, passages):
        from transformers import TextIteratorStreamer
        tok, model = self.reader.tok, self.reader.model
        inputs = tok(self.prompt(question, passages), return_tensors="pt").to(self.reader.device)
        with self.one_at_a_time:
            pieces = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=120)
            settings = dict(**inputs, streamer=pieces, max_new_tokens=MAX_WRITTEN, do_sample=False,
                            temperature=None, top_p=None, top_k=None)
            worker = threading.Thread(target=model.generate, kwargs=settings, daemon=True)
            worker.start()
            yield from pieces
            worker.join()


# ---------- 2. The store: spending, log and thumbs in one SQLite file ----------
class LimitReached(Exception):
    pass


class Store:
    def __init__(self, path=DATABASE, day_limit=DAY_LIMIT, user_limit=USER_LIMIT, today=None):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()                  # one connection, many threads
        self.day_limit, self.user_limit = day_limit, user_limit
        self.today = today or (lambda: datetime.now(timezone.utc).date().isoformat())
        with self.lock, self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS answers (id TEXT PRIMARY KEY, day TEXT, person TEXT, "
                            "question TEXT, cost INTEGER, record TEXT, thumb INTEGER, reason TEXT)")

    def reserve(self, person, question):
        """Books the highest possible cost before any work starts. Returns the id of the answer."""
        most, day, key = price(MAX_READ, MAX_WRITTEN), self.today(), secrets.token_hex(8)
        oldest = (date.fromisoformat(day) - timedelta(days=KEEP_DAYS)).isoformat()
        with self.lock, self.db:
            self.db.execute("DELETE FROM answers WHERE day < ?", (oldest,))
            total, own = self.db.execute(
                "SELECT COALESCE(SUM(cost), 0), COALESCE(SUM(CASE WHEN person = ? THEN cost END), 0) "
                "FROM answers WHERE day = ?", (person, day)).fetchone()
            if own + most > self.user_limit:
                raise LimitReached("You have used your questions for today.")
            if total + most > self.day_limit:
                raise LimitReached("The demo has used its budget for today.")
            self.db.execute("INSERT INTO answers (id, day, person, question, cost) VALUES (?, ?, ?, ?, ?)",
                            (key, day, person, question, most))
        return key

    def settle(self, key, cost, record):
        """Replaces the booked cost with the real one, and keeps the record."""
        with self.lock, self.db:
            self.db.execute("UPDATE answers SET cost = ?, record = ? WHERE id = ?", (cost, json.dumps(record), key))

    def rate(self, key, person, thumb, reason=""):
        """One vote for each answer, and only from the person who got it. A second vote replaces the first."""
        with self.lock, self.db:
            done = self.db.execute("UPDATE answers SET thumb = ?, reason = ? WHERE id = ? AND person = ?",
                                   (int(thumb), reason, key, person))
            return done.rowcount == 1

    def spent(self):
        with self.lock:
            return self.db.execute("SELECT COALESCE(SUM(cost), 0) FROM answers WHERE day = ?",
                                   (self.today(),)).fetchone()[0]


def run(store, assistant, key, question):
    """Passes the assistant's events on, and writes the log at the end. All three pages use this."""
    start, first, sources = time.monotonic(), None, []
    for kind, value in assistant.answer(question):
        if kind == "sources":
            sources = [s["name"] for s in value]
        elif kind == "text" and first is None:
            first = time.monotonic() - start
        elif kind == "end":
            store.settle(key, price(value["read"], value["written"]),
                         {**value, "sources": sources, "assistant": type(assistant).__name__,
                          "first_text": first, "seconds": time.monotonic() - start})
            value = {**value, "id": key}
        yield kind, value
    # If the assistant fails or the reader leaves halfway, settle never runs and the highest cost stays booked.


# ---------- 3. What a thumb can tell ----------
def unhappy_range(answers, up, down):
    """Lowest and highest share of bad answers that fits the votes, whatever the silent readers thought."""
    return down / answers, (answers - up) / answers


# ---------- 4. A toy of the Streamlit idea: the whole script runs again after every click ----------
def count_loads(clicks, cached):
    """How many times is the model loaded when a page is opened and then clicked?"""
    kept, loads = {}, 0

    def script():
        nonlocal loads
        if not (cached and "model" in kept):
            loads += 1
            kept["model"] = "loaded"
    for _ in range(1 + clicks):                       # once when the page opens, once for each click
        script()
    return loads


# ---------- 5. Page one: your own, with FastAPI ----------
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Help assistant</title>
<meta name="viewport" content="width=device-width">
<style>body{font:16px sans-serif;max-width:42rem;margin:2rem auto;padding:0 1rem}#answer{min-height:3rem;white-space:pre-wrap}
.warn{color:#9a3b00}details{margin:.5rem 0}</style>
<h1>Help assistant</h1><p>A test version. It can be wrong, so check the sources. Your questions are stored for 30 days.</p>
<form id="form"><label for="q">Your question</label><br><input id="q" maxlength="500" size="50" required>
<button id="send">Ask</button></form>
<p id="answer" aria-live="polite"></p><p id="note" class="warn"></p><div id="sources"></div>
<p id="vote" hidden>Was this right? <button data-v="1">Yes</button> <button data-v="0">No</button></p>
<script>
function readEvents(buffer) {                 // returns [finished events, the unfinished rest]
  const blocks = buffer.split("\\n\\n"), rest = blocks.pop(), events = [];
  for (const block of blocks) {
    const event = {};
    for (const line of block.split("\\n")) {
      if (line.startsWith("event: ")) event.kind = line.slice(7);
      if (line.startsWith("data: ")) event.value = JSON.parse(line.slice(6));
    }
    if (event.kind) events.push(event);       // skips the comments that keep the line open
  }
  return [events, rest];
}
/* page */
const get = id => document.getElementById(id);
let current = null;
function show({kind, value}) {
  if (kind === "sources") for (const s of value) {
    const box = document.createElement("details"), head = document.createElement("summary"), body = document.createElement("p");
    head.textContent = `[${s.n}] ${s.name}`; body.textContent = s.text;
    box.append(head, body); get("sources").append(box);
  }
  if (kind === "text") get("answer").textContent += value;
  if (kind === "end") {
    current = value.id; get("vote").hidden = false;
    if (!value.ok) get("note").textContent = "The sources do not clearly support this answer: " + value.problems.join(", ");
  }
}
get("form").addEventListener("submit", async e => {
  e.preventDefault();
  get("send").disabled = true; get("vote").hidden = true; current = null;
  get("answer").textContent = get("note").textContent = ""; get("sources").replaceChildren();
  try {
    const reply = await fetch("ask", {method: "POST", headers: {"Content-Type": "application/json"},
                                       body: JSON.stringify({question: get("q").value})});
    if (!reply.ok) {
      const problem = (await reply.json()).detail;
      throw new Error(typeof problem === "string" ? problem : "The question was not accepted.");
    }
    const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "", events;
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      [events, buffer] = readEvents(buffer + value);
      events.forEach(show);
    }
    if (current === null) throw new Error("The answer stopped before its end.");
  } catch (problem) { get("note").textContent = problem.message; }
  get("send").disabled = false;
});
get("vote").addEventListener("click", async e => {
  if (!e.target.dataset.v) return;
  const reply = await fetch("rate", {method: "POST", headers: {"Content-Type": "application/json"},
                         body: JSON.stringify({id: current, good: e.target.dataset.v === "1"})});
  get("note").textContent = reply.ok ? "Thank you." : "Your vote was not saved.";
});
</script></html>"""


def read_users(text):
    """"ana:<hash>,ben:<hash>" -> {"ana": hash, "ben": hash}"""
    return dict(pair.strip().split(":", 1) for pair in text.split(",") if pair.strip())


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()  # safe only because invite() makes the password


def create_app(store, assistant, users):
    from collections.abc import Iterable
    from typing import Annotated

    from fastapi import Depends, FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from fastapi.security import HTTPBasic, HTTPBasicCredentials
    from fastapi.sse import EventSourceResponse, ServerSentEvent
    from pydantic import BaseModel, Field

    if not users:
        raise SystemExit("no users: set ASSISTANT_USERS, see `python code/assistant_page.py invite NAME`")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    class Question(BaseModel):
        question: str = Field(min_length=1, max_length=MAX_QUESTION)

    class Vote(BaseModel):
        id: str = Field(max_length=32)
        good: bool
        reason: str = Field(default="", max_length=500)

    def person(login: Annotated[HTTPBasicCredentials, Depends(HTTPBasic())]) -> str:
        known = users.get(login.username, "")
        if not secrets.compare_digest(known.encode(), hash_password(login.password).encode()):
            raise HTTPException(401, "wrong name or password", {"WWW-Authenticate": "Basic"})
        return login.username

    def ticket(body: Question, who: Annotated[str, Depends(person)]) -> str:
        """Runs before the stream starts, while a status of 429 is still possible."""
        try:
            return store.reserve(who, body.question)
        except LimitReached as problem:
            raise HTTPException(429, str(problem)) from None

    @app.get("/", response_class=HTMLResponse)
    def page(who: Annotated[str, Depends(person)]) -> str:
        return PAGE

    @app.post("/ask", response_class=EventSourceResponse)
    def ask(body: Question, key: Annotated[str, Depends(ticket)]) -> Iterable[ServerSentEvent]:
        for kind, value in run(store, assistant, key, body.question):
            yield ServerSentEvent(event=kind, data=value)

    @app.post("/rate")
    def rate(vote: Vote, who: Annotated[str, Depends(person)]) -> dict[str, bool]:
        if not store.rate(vote.id, who, vote.good, vote.reason):
            raise HTTPException(404, "no such answer")
        return {"saved": True}

    return app


# ---------- 6. Page two: Streamlit. The file runs from top to bottom after every click ----------
def streamlit_page(make_assistant):
    import streamlit as st

    @st.cache_resource                                # once for all people and all reruns
    def shared():
        return Store(), make_assistant()

    def save_vote(key):                               # a callback runs before the script runs again
        if st.session_state[key] is not None:
            store.rate(key, "streamlit", st.session_state[key])

    store, assistant = shared()
    st.title("Help assistant")
    history = st.session_state.setdefault("history", [])   # one list for each browser tab

    def show_end(turn):
        for s in turn["sources"]:
            with st.expander(f"[{s['n']}] {s['name']}"):
                st.text(s["text"])
        if not turn["ok"]:
            st.warning("The sources do not clearly support this answer.")
        st.feedback("thumbs", key=turn["id"], on_change=save_vote, args=(turn["id"],))

    for turn in history:                              # draw the old turns again, without the model
        st.chat_message("user").text(turn["question"])
        with st.chat_message("assistant"):
            st.text(turn["answer"])
            show_end(turn)

    if question := st.chat_input("Your question", max_chars=MAX_QUESTION):    # filled only in the run after "send"
        try:
            key = store.reserve("streamlit", question)     # with st.login, use the person's id here
        except LimitReached as problem:
            st.error(str(problem))
            return
        st.chat_message("user").text(question)
        turn = {"question": question}
        with st.chat_message("assistant"):
            box, text = st.empty(), ""
            for kind, value in run(store, assistant, key, question):
                if kind == "sources":
                    turn["sources"] = value
                elif kind == "text":
                    text += value
                    box.text(text)                     # st.write_stream would format it as Markdown
                else:
                    turn.update(value)
            history.append(turn)
            show_end(turn)


# ---------- 7. Page three: Gradio. One function runs for each event ----------
def gradio_page(make_assistant):
    import gradio as gr

    store, assistant = Store(), make_assistant()      # runs once, when the program starts

    def reply(message, history, request: gr.Request):
        try:
            key = store.reserve(request.username, message[:MAX_QUESTION])
        except LimitReached as problem:
            yield str(problem)
            return
        text, sources = "", []
        for kind, value in run(store, assistant, key, message[:MAX_QUESTION]):
            if kind == "sources":
                sources = value
            elif kind == "text":
                text += value
                yield text                            # the whole text so far, not only the new piece
            else:
                note = "" if value["ok"] else "\n\nThe sources do not clearly support this answer."
                yield text + note + "".join(f"\n\n[{s['n']}] {s['name']}: {s['text']}" for s in sources)

    login = os.environ.get("ASSISTANT_GRADIO_LOGIN", "")   # "name:password"
    if ":" not in login:
        raise SystemExit("set ASSISTANT_GRADIO_LOGIN=name:password first")
    plain = gr.Chatbot(render_markdown=False)              # show the answer as text, not as formatted Markdown
    page = gr.ChatInterface(reply, chatbot=plain, title="Help assistant", flagging_mode="manual")
    page.launch(auth=tuple(login.split(":", 1)))


# ---------- 8. The checks ----------
def check():
    from fastapi.testclient import TestClient

    assert price(1500, 300) == 6000 and DAY_LIMIT // 6000 == 833 and USER_LIMIT // 6000 == 40
    assert unhappy_range(200, up=18, down=12) == (0.06, 0.91)
    assert count_loads(5, cached=False) == 6 and count_loads(5, cached=True) == 1

    store, day = Store(":memory:", day_limit=13_000, user_limit=12_000, today=lambda: day[0]), ["2026-12-23"]
    users = {"ana": hash_password("a"), "ben": hash_password("b")}
    client, ana, ben = TestClient(create_app(store, ToyAssistant(), users)), ("ana", "a"), ("ben", "b")

    def ask(question, login):
        return client.post("/ask", json={"question": question}, auth=login)

    for path, body in (("/ask", {"question": "hi"}), ("/rate", {"id": "x", "good": True})):
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, json=body, auth=("ana", "wrong")).status_code == 401
    assert client.get("/", auth=("eve", "")).status_code == 401
    assert store.spent() == 0                          # a stranger costs nothing
    assert ask("x" * 501, ana).status_code == 422
    # a form on another website can send plain text with the browser's saved login, but not JSON
    assert client.post("/ask", content='{"question": "hi"}', headers={"Content-Type": "text/plain"},
                       auth=ana).status_code == 422
    assert store.spent() == 0

    first = ask("How long is the warranty on power tools?", ana)
    kinds = re.findall(r"^event: (\w+)$", first.text, re.M)
    end = json.loads(re.findall(r"^data: (.*)$", first.text, re.M)[-1])
    assert kinds[0] == "sources" and kinds[-1] == "end" and set(kinds[1:-1]) == {"text"}
    assert end["ok"] and "2 years" in end["answer"]
    assert store.spent() == price(end["read"], end["written"])                     # settled

    vote = {"id": end["id"], "good": False}
    assert client.post("/rate", json=vote, auth=ben).status_code == 404            # not Ben's answer
    assert client.post("/rate", json=vote, auth=ana).status_code == 200

    # the second question of a talk has nothing to search for
    assert json.loads(re.findall(r"^data: (.*)$", ask("And how much is it?", ben).text, re.M)[-1])["refused"]

    day[0] = "2026-12-24"                              # a new day: 13,000 for all, 12,000 for one person
    store.reserve("ana", "never finished")
    store.reserve("ana", "never finished")
    assert ask("warranty?", ana).status_code == 429    # her own limit
    assert ask("warranty?", ben).status_code == 429    # 12,000 booked, so 6,000 more is too much for all
    day[0] = "2027-02-01"
    store.reserve("ana", "clears what is older than 30 days")
    assert store.db.execute("SELECT COUNT(*) FROM answers").fetchone()[0] == 1
    assert "innerHTML" not in PAGE
    print("all checks passed")


def main():
    words = sys.argv[1:]
    make = ModelAssistant if words[1:] == ["model"] else lambda: ToyAssistant(pause=0.1)
    if words == ["check"]:
        check()
    elif len(words) == 2 and words[0] == "invite":
        password = secrets.token_urlsafe(16)
        print(f"password, give it to {words[1]} once: {password}\nASSISTANT_USERS={words[1]}:{hash_password(password)}")
    elif words[:1] == ["serve"]:
        import uvicorn
        uvicorn.run(create_app(Store(), make(), read_users(os.environ.get("ASSISTANT_USERS", ""))))
    elif words[:1] == ["streamlit"]:
        streamlit_page(make)
    elif words[:1] == ["gradio"]:
        gradio_page(make)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
