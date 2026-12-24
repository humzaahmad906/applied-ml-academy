# 8.10 MCP: One Plug for Many Tools

Oddwell has five programs that use a language model: the counter agent, a phone app, a chat window for staff, a report writer and a coding assistant. There are eight services behind them: stock, bookings, delivery, payments, email, the calendar, the handbook and the accounts.

Each program should reach each service. If every pair gets its own adapter, somebody writes $5 \times 8 = 40$ adapters. Each one has its own way to list tools, send arguments and report errors.

If all of them speak one common language, each program learns it once and each service learns it once. That is $5 + 8 = 13$ pieces.

The common language is the **Model Context Protocol**, MCP. In this lesson you read its messages by hand, build a small server and client from nothing, and connect them to the agent loop of lesson 8.2 without changing the loop.

By the end you will be able to:

- say what a host, a client and a server are, and which one the model talks to
- read an MCP exchange as raw JSON and find the fault in it
- build a working server and client with the standard library
- say what MCP does *not* solve

**You need:** lessons [8.2](../beginner/02-the-agent-loop.md) and [8.3](../beginner/03-tools.md). **Time:** about 2 hours.

Do you start the course here? The shop, its eight tools and six words that we use without explaining them are on [the page of this level](README.md#the-shop).

The code is in [`code/mcp_lab.py`](../code/mcp_lab.py). It has not been run against a real model or against the official library yet. The lesson follows [version 2026-07-28 of the specification](https://modelcontextprotocol.io/specification/2026-07-28). All pages of the specification and the library were read on 23 December 2026.

## 1. When is a protocol worth it?

With $M$ programs and $N$ services, private adapters cost $M \times N$ pieces and a protocol costs $M + N$. Try small numbers before you decide:

| Programs | Services | Private adapters | With a protocol |
|---|---|---|---|
| 1 | 8 | 8 | 9 |
| 2 | 2 | 4 | 4 |
| 5 | 8 | 40 | 13 |

With one program, the protocol saves nothing. If your tools are Python functions in the same program as your agent, call them directly, as we did in 8.2. MCP earns its place when **several programs** use the same tools, when **another team** owns the tools, or when you want to use servers that other people have already written.

## 2. Host, client, server

![The host holds the agent loop and one client for each server. One server is local, the other is remote](../images/host-client-server.svg)

- The **host** is the program the user works with. It holds the agent loop and calls the model.
- A **client** is a part of the host. It speaks MCP to exactly one server. Three servers means three clients.
- A **server** offers things to clients. It may be a small process on the same machine or a service on the internet.

**The model never talks to a server.** The chain is the one from lesson 8.2: the model writes a request, the loop reads it, and the loop runs a function. The only news is what happens inside that function. It now sends a message to another process.

A server can offer three kinds of things. They differ in *who decides to use them*:

| Kind | Who decides | Example at the shop |
|---|---|---|
| **Tool** | The model | `get_price` |
| **Resource** | The program | The safety sheet of the floor sander, loaded into the prompt |
| **Prompt** | The user | A ready-made request such as "write a late-return letter", picked from a menu |

Tools are used the most, and the rest of this lesson is about them. But ask the question in the middle column before you make something a tool. If the safety sheet must *always* be in the prompt when somebody hires a sander, do not hope that the model asks for it. Make it a resource, and let the program load it.

## 3. Read the messages by hand

MCP messages use **JSON-RPC**, a simple standard for asking another program to do something. A request has four fields:

| Field | Meaning |
|---|---|
| `jsonrpc` | Always `"2.0"` |
| `id` | A number or text that you choose. The reply carries the same one |
| `method` | What you want |
| `params` | The details |

A reply has the same `id`, and either a `result` or an `error`.

### Every request stands alone

The current specification is **stateless**. A server may not rely on anything from an earlier message. So each request says for itself which version it speaks and what the client can do. This sits in a field called `_meta`:

```json
"_meta": {
  "io.modelcontextprotocol/protocolVersion": "2026-07-28",
  "io.modelcontextprotocol/clientCapabilities": {},
  "io.modelcontextprotocol/clientInfo": {"name": "agent-lab", "version": "1.0.0"}
}
```

The first two are required. A server must reject a request without them. The third is recommended. An empty `clientCapabilities` means "I offer nothing special".

Why repeat this in every message? Because then any copy of the server can answer any request. A server can restart, or run as ten copies behind one address, and nothing is lost.

(Older versions, up to 2025-11-25, began with a handshake named `initialize`, and the server remembered the client. You will still meet such servers, and many guides that describe them.)

### Discovery

The client may first ask a server what it is:

```json
{"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": {...}}}
```

The reply names the versions the server speaks and what it offers:

```json
{"jsonrpc": "2.0", "id": 1, "result": {
  "resultType": "complete",
  "supportedVersions": ["2026-07-28"],
  "capabilities": {"tools": {}},
  "instructions": "Prices, stock and reviews of Oddwell Tool Hire. Read only.",
  "ttlMs": 3600000, "cacheScope": "public"}}
```

- `resultType` is in every result. `complete` means finished. The other value, `input_required`, means that the server needs more from the user before it can go on.
- `capabilities` has `tools` and nothing else, so do not ask this server for resources.
- `ttlMs` says how long the client may keep this answer: 3,600,000 milliseconds, one hour. `public` means that the answer is the same for everyone, so shared caches may keep it too.

### List the tools

The method is `tools/list`. The reply holds the tools in the form you know from lesson 8.3:

```json
{"jsonrpc": "2.0", "id": 2, "result": {
  "resultType": "complete",
  "tools": [{
    "name": "check_stock",
    "description": "How many of one item are free to hire now. Call this before you promise or book an item.",
    "inputSchema": {"type": "object",
                    "properties": {"item": {"type": "string", "enum": ["cement mixer", "floor sander", "ladder", "pressure washer"]}},
                    "required": ["item"], "additionalProperties": false}}],
  "ttlMs": 300000, "cacheScope": "public"}}
```

Name, description, schema: the same three things as before. Only one name differs. We call the schema `parameters`, and MCP calls it `inputSchema`. A long list may come in pages. Then the reply also has `nextCursor`, and you ask again with that value until it is gone.

This is the step that a private adapter does not have. Our program did not know the shop's tools when it was written. It asks when it starts.

### Call a tool

```json
{"jsonrpc": "2.0", "id": 3, "method": "tools/call",
 "params": {"name": "get_price", "arguments": {"item": "cement mixer"}, "_meta": {...}}}
```

```json
{"jsonrpc": "2.0", "id": 3, "result": {
  "resultType": "complete",
  "content": [{"type": "text", "text": "{\"per_day\": 30, \"delivery_fee\": 15}"}],
  "isError": false}}
```

`content` is a list, because a tool may return several parts, for example a text and a picture. Look at `text`: it is JSON *inside* a JSON string, which is why the quotes have backslashes. A server may also send the same data as real JSON in `structuredContent`, for programs that want to use it directly.

### Two kinds of failure

This is the part people mix up most. Ask for the price of a "mixer", and the reply is a **result**:

```json
{"jsonrpc": "2.0", "id": 4, "result": {
  "resultType": "complete",
  "content": [{"type": "text", "text": "item must be one of ['cement mixer', ...], got 'mixer'"}],
  "isError": true}}
```

Ask for a tool that does not exist, and it is an **error**:

```json
{"jsonrpc": "2.0", "id": 5, "error": {"code": -32602, "message": "Unknown tool: open_till"}}
```

The difference is who can repair it. The first is a mistake in the arguments. The model made it, and the model can correct it, so the text must reach the model. The second is a fault in the conversation between two programs, and is for the developer. If a server reports a wrong item name as a protocol error, some hosts will not show it to the model, and the repair from lesson 8.2 never happens.

## 4. How the messages travel

The specification defines two roads. The messages are the same on both.

**Standard input and output**, called stdio, is for a server on the same machine. The client starts the server as a child process. It writes one message per line to the server's input and reads one per line from its output. No network and no port are needed. This leads to a famous bug: **a stray `print` in the server breaks everything**, because that line lands between the messages. Write logs to standard error.

**Streamable HTTP** is for a remote server. Each request is one HTTP POST to one address. The version, the method and the tool's name are repeated in HTTP headers, so that machines in between can route a request without opening it. Now you have the usual duties of a web service: who is calling, what they may do, limits and encryption. Lesson 1.30 (A web API with FastAPI) covers these in general, and MCP adds [rules for signing in](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization).

### Who is calling? Login with OAuth

Put `get_booking` behind an address on the internet, and the first question is whose bookings the caller may see. Say Ana uses an assistant made by another company, and it should look up her booking at Oddwell.

The simple way is to give the assistant her password. Now it can do everything Ana can do, for ever, and she can stop it only by changing the password everywhere.

**OAuth** replaces the password with a **token**: a text that stands for *Ana allows this program to read her bookings, at this shop, for one hour*. Lesson [1.31](../../01-python-software-engineering/intermediate/31-protecting-a-service.md) named the idea. MCP uses it like this:

1. The client calls the server without a token. The server answers with HTTP status 401 and the address of a small file. That file names the login server that Oddwell trusts.
2. The client opens Ana's browser at that login server. She logs in *there* and reads what the program asks for, for example `bookings:read`. The assistant never sees her password.
3. The login server sends the browser back with a short code, and the client exchanges the code for the token. The client also proves that it is the program that started the login, so a stolen code is useless to others. This proof is called **PKCE**.
4. From now on, every request carries the token in the header `Authorization: Bearer ...`.

![The assistant is sent to the login server, Ana logs in there with her browser, and the assistant receives a token for one hour. It never sees the password](../images/mcp-login.svg)

The password travels on one arrow only, and that arrow does not touch the assistant.

A library checks the signature of the token. After that, four questions are left for your server:

```python
def caller(claims, now, needed):
    if claims["iss"] != LOGIN_SERVER or claims["aud"] != MY_ADDRESS or claims["exp"] <= now:
        raise PermissionError("401: log in again")
    if needed not in claims["scope"].split():
        raise PermissionError(f"403: this needs the right {needed}")
    return claims["sub"]                                   # the customer, for example C1
```

Did *our* login server issue it (`iss`)? Was it made for *us* (`aud`, the audience)? Is it still valid (`exp`)? Does it cover this action (`scope`)? The function returns the customer id, which the model cannot influence. Lesson [8.21](21-permissions-and-approval.md) builds its tools on exactly such an id. (Here `aud` is one text. Real tokens may hold a list.)

People often skip the second question. Suppose Ana's token for a weather service also worked at Oddwell. Then the weather service could read her bookings. So the [specification](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) says that a server must accept only tokens issued for itself, and must not pass them on. If our server calls a payment service, it needs a separate token for that.

Ask for few rights at first. When Ana later wants a refund, the server answers 403 and names the missing right, and she is asked again. And remember what a token does not do: a fooled agent holds a *valid* one. OAuth says who is asking. It does not say whether the request is wise.

A local stdio server does not use this login. It takes its keys from the environment.

Start with stdio. Move to HTTP when the server must live somewhere else, or serve many users.

## 5. Build the server

The whole protocol fits in one function: a message goes in, and a reply comes out.

```python
def handle(message, tools):
    ...                                                    # check the form, the id and _meta
    if method == "server/discover":
        return result(supportedVersions=[VERSION], capabilities={"tools": {}}, ...)
    if method == "tools/list":
        return result(tools=[{"name": n, "description": t["description"], "inputSchema": t["parameters"]}
                             for n, t in tools.items()], ttlMs=300_000, cacheScope="public")
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments", {})
        if name not in tools:
            return error(request_id, -32602, f"Unknown tool: {name}")
        text, failed = call_tool(tools[name], args)
        return result(content=[{"type": "text", "text": text}], isError=failed)
    return error(request_id, -32601, f"Method not found: {method}")
```

It takes any toolbox from lesson 8.2. Because it is stateless, you can test it with plain function calls and no process at all, and the lab does so.

The road is a loop over lines:

```python
def serve(tools):
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            reply = handle(json.loads(line), tools)
        except json.JSONDecodeError:
            reply = error(None, -32700, "Parse error")
        if reply is not None:
            print(json.dumps(reply), flush=True)
```

`flush=True` matters. Without it Python may keep the reply in a buffer, and both sides wait for each other for ever.

**Choose what to publish.** The shop has eight tools. We publish three: `get_price`, `check_stock` and `read_reviews`. They show nothing private and change nothing. Anyone who can start this server can call everything on it, so begin with a short list and add to it with a reason.

## 6. Build the client

The client starts the server, sends a request and reads lines until it sees its own `id`. The interesting part is the last step, where MCP tools become an ordinary toolbox:

```python
def remote(client, name):
    def run(**args):
        result = client.request("tools/call", name=name, arguments=args)
        text = "\n".join(part["text"] for part in result["content"] if part["type"] == "text")
        if result.get("isError"):
            raise RuntimeError(text)
        return text
    return run
```

Every tool gets a `run` function that sends a message. If the tool failed, we raise, and `run_agent` turns that into a text beginning with "Error: ", as always. So this works with no change to the loop:

```python
with Client([sys.executable, "code/mcp_lab.py", "--serve"]) as client:
    result = run_agent(model, mcp_toolbox(client), "What does a cement mixer cost?")
```

One detail protects you. A child process normally receives all your environment variables, and your API key is one of them. Our client passes on only a few harmless ones. The official library does the same. If a server needs a key of its own, give it that one and no other.

### The same server with the official library

For real work use the [Python SDK](https://py.sdk.modelcontextprotocol.io/). It handles both roads, all message types, older versions, timeouts and sign-in. A tool is a function with type hints, as in lesson 8.3:

```python
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("oddwell-shop")

@mcp.tool()
def check_stock(item: str) -> int:
    """How many of one item are free to hire now. Call this before you promise an item."""
    try:
        return tools["check_stock"]["run"](item=item)
    except ValueError as err:
        raise ToolError(str(err)) from err

mcp.run()
```

Two traps, both from its documentation:

- **The class has a new name.** In version 2, `FastMCP` became [`MCPServer`](https://py.sdk.modelcontextprotocol.io/migration/). Most older guides begin with `from mcp.server.fastmcp import FastMCP`, and that line now fails.
- **Only `ToolError` reaches the model.** With any other exception, the model learns that the call failed, but [not why](https://py.sdk.modelcontextprotocol.io/servers/handling-errors/). Your careful error text would be lost. So turn the errors that a model can repair into `ToolError`.

## 7. The lab

> Run it yourself: `python code/mcp_lab.py --trace`

This needs no key and no packages. It starts our server as a second process, and a scripted agent uses it through the unchanged loop. `--trace` shows every raw message. The script checks three things:

1. **The server follows the rules.** Requests without `_meta`, with an unknown version, an unknown method or an unpublished tool each get the right error code.
2. **The model sees the same thing.** Names, descriptions and schemas that arrive through MCP are compared with those of the direct toolbox. They must be equal.
3. **The agent gets the same price** on both roads.

The second check answers a question that often starts long debates: *does MCP make an agent better at using tools?* If the text in front of the model is identical, there is nothing for the model to notice. MCP changes who can offer tools, not how well they are written. If your agent gets worse after a move to MCP, compare the two lists of descriptions first.

**Now be the client yourself.** Send one line to the server by hand:

> Run it yourself: `echo '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' | python code/mcp_lab.py --serve`

You will get an error and not a list. Read the message, add what is missing, and try again. Then call `check_stock` for a ladder.

**Then try the official library** as the server, with our small client: `python code/mcp_lab.py --sdk --trace` (after `uv pip install "mcp>=2,<3"`). Compare its replies with ours. One difference is documented: for an unknown tool, the library's client sees a [result with the error flag](https://py.sdk.modelcontextprotocol.io/client/), not a protocol error. If the client fails, the trace shows the last message, and section 8 tells you how to read it. The model would see different schemas here, because we wrote only `item: str` in that version. How would you bring back the list of allowed names? (Lesson 8.3 has the answer: `Literal`.)

For servers that you did not write, the [MCP Inspector](https://modelcontextprotocol.io/docs/tools/inspector) shows tools and messages in a browser.

## 8. Find the fault from the raw messages

| What you see | What it means | Look here |
|---|---|---|
| Nothing at all | The reply is stuck, or the server waits for more | `flush`, the line break at the end, a crash in standard error |
| A line that is not JSON | Something else was printed | A `print` in the server, or in a library it uses |
| `-32700` | The line could not be read as JSON | Quotes, or a line break inside a message |
| `-32601` | Unknown method | A spelling mistake, or an older server that does not know `server/discover` |
| `-32602` | Wrong parameters | `_meta` is missing, or the tool does not exist |
| `-32022` | Version not supported | The `supported` list inside the error |
| `isError: true` | The tool ran into a problem | The text. Is it good enough for a repair? |

Work in this order: did a reply come, does its `id` match, is it a `result` or an `error`, and only then, is the content right?

## 9. Where it breaks

**Six servers fill the context.** You connect six servers with 20 tools each, at 150 tokens per tool (example sizes). That is $6 \times 20 \times 150 = 18{,}000$ tokens in *every* model call, and 216,000 over a run of 12 calls, before anybody asks anything. Connecting is so easy that nobody counts. Choose the tools you need by name, as `mcp_toolbox(client, only={"get_price"})` does.

**Two tools have the same name.** Two servers both offer `search`. In a dictionary the second quietly replaces the first. Add a prefix for each server. `mcp_toolbox(client, prefix="shop_")` shows how.

**The server has its own world.** Our server makes its own shop when it starts. A booking made by a direct tool in your program is not visible to it. In real life both must use one database. And since no request may rely on an earlier one, anything that lasts needs an id, such as `B3`, that the model passes along.

**A lost reply.** A server stops in the middle of a call. For a price you simply ask again. For a refund you cannot know whether the money has moved. MCP does not solve this. Lesson 8.14 does.

**Trust.** A server's descriptions go straight into your prompt, and a local server is a program running on your machine with your rights. Its name and version are its own claim, and nobody has checked them. A tool may also change after you approved it. Lesson 8.34 shows how to pin and check what you connect to.

To sum up: MCP gives you *connection*. It does not give you good descriptions, a short toolbox, permission, safety or repeatable actions. Those remain your work.

## Exercises

**1. Count the pieces.** You have 3 programs and 4 services. How many private adapters are there, and how many pieces with a protocol? What about 1 program and 4 services? (Answer: 12 against 7. For one program 4 against 5, so the protocol does not pay for itself by count alone.)

**2. Which kind of failure?** For each case, choose a result with `isError: true` or a protocol error: (a) the item is out of stock, (b) the method is `tools/cal`, (c) `days` is `"two"`, (d) the tool `refnd` does not exist. (Answer: a and c are results, because the model can react to them. b is error `-32601` and d is error `-32602`.)

**3. Find the fault.** A server prints "Loading prices..." when it starts, and the client stops with a JSON error on its first request. Why, and what is the repair? (Answer: the text went to standard output, which belongs to the protocol. The client reads it as a message. Write it to standard error, for example with `logging`.)

**4. Add a tool.** Publish `get_booking`. What must you think about first? (Answer: a booking is private. The server does not know who is asking, so any client could read any booking. Take the customer from a checked sign-in, not from an argument the model writes. That is the idea of `fix_args` in lesson 8.3.)

**5. Tokens by hand.** Four servers offer 15 tools each at 200 tokens. A run has 10 calls. What do the definitions cost, and what do you save by keeping 5 tools? (Answer: $4 \times 15 \times 200 \times 10 = 120{,}000$. Five tools cost $5 \times 200 \times 10 = 10{,}000$, so you save 110,000 tokens per run.)

## Check yourself

<details>
<summary>Does the model speak MCP?</summary>

No. The model writes an ordinary tool request. The host's client turns it into an MCP message and sends it to the server.
</details>

<details>
<summary>Why does every request repeat the version and the capabilities?</summary>

Because a server may not rely on earlier messages. Any copy of the server can then answer any request, and a restart loses no agreement.
</details>

<details>
<summary>Your tools are Python functions in the same program as your only agent. Do you need MCP?</summary>

No. Call them directly. MCP pays when several programs share the tools, or when somebody else owns them.
</details>

## Summary

- MCP turns $M \times N$ private adapters into $M + N$ pieces. With one program it saves nothing.
- The host holds the loop, one client speaks to one server, and the model talks to neither.
- Each request is complete in itself. `server/discover`, `tools/list` and `tools/call` are enough to use tools.
- Mistakes the model can repair are results with `isError`. Faults between programs are errors with a code.
- A tool from MCP looks to the model exactly like a local tool, so good descriptions still matter.
- A remote server learns who is calling from a token that was issued for that server, never from the model.
- Connection is all you get. Permission, trust, short lists and safe repeats are your work.

**Next: [8.11 What the Model Sees](11-context.md).** Tool lists, results and history all share one window. The next lesson decides what stays in it.

## Further reading

- [MCP specification, 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28). Read the pages "Overview", "stdio" and "Tools" beside your trace.
- [What changed in this version](https://modelcontextprotocol.io/specification/2026-07-28/changelog). Useful when an older guide does not match.
