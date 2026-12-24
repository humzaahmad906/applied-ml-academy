"""A small MCP server and client for lesson 8.10, over standard input and output.

The scripted checks were tried once with our own server. The official SDK server and real models have not been run yet.

python code/mcp_lab.py                     # tests: our client starts our server; no key, no packages
python code/mcp_lab.py --trace             # the same, and every raw message is shown
python code/mcp_lab.py --serve             # be the server: type or pipe one JSON message per line
python code/mcp_lab.py --sdk --trace       # our client against a server made with the official SDK: uv pip install "mcp>=2,<3"
python code/mcp_lab.py --real NAME         # one question to a real model that uses the tools through MCP: costs money

This is a teaching subset of specification 2026-07-28: server/discover, tools/list and tools/call.
It has no timeouts, notifications, resources, prompts or HTTP. Use the SDK for real work.
"""
import argparse
import json
import logging
import os
import subprocess
import sys

from agent_lab import ScriptedModel, call, real_model, run_agent, say
from shop import make_shop, shop_tools
from tools_lab import check_args

VERSION = "2026-07-28"
META = "io.modelcontextprotocol/"
PUBLIC = ["get_price", "check_stock", "read_reviews"]      # no private data, and nothing that changes the shop


# ---------- 1. The server ----------
def error(request_id, code, message, data=None):
    body = {"code": code, "message": message}
    if data is not None:
        body["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": body}


def handle(message, tools):
    """One message in, one reply out. It depends on nothing that came before. None means: send no reply."""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        return error(None, -32600, "Invalid request")
    if "id" not in message:                                # a notification never gets a reply
        return None
    request_id, method, params = message["id"], message["method"], message.get("params", {})
    meta = params.get("_meta", {}) if isinstance(params, dict) else {}
    for field in ("protocolVersion", "clientCapabilities"):
        if META + field not in meta:
            return error(request_id, -32602, f"Invalid params: _meta must contain {META + field}")
    if meta[META + "protocolVersion"] != VERSION:
        return error(request_id, -32022, "Unsupported protocol version",
                     {"supported": [VERSION], "requested": meta[META + "protocolVersion"]})

    def result(**fields):
        return {"jsonrpc": "2.0", "id": request_id,
                "result": {"resultType": "complete", **fields,
                           "_meta": {META + "serverInfo": {"name": "oddwell-shop", "version": "1.0.0"}}}}

    if method == "server/discover":
        return result(supportedVersions=[VERSION], capabilities={"tools": {}}, ttlMs=3_600_000, cacheScope="public",
                      instructions="Prices, stock and reviews of Oddwell Tool Hire. Read only.")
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


def call_tool(tool, args):
    """Text for the model, and whether the call failed. The model can repair these errors, so it must see them."""
    problems = check_args(tool["parameters"], args)
    if problems:
        return "; ".join(problems), True
    try:
        value = tool["run"](**args)
    except Exception as err:                               # the tool's own message is for the model
        return str(err), True
    return value if isinstance(value, str) else json.dumps(value), False


def serve(tools):
    """One JSON message per line. Standard output belongs to the protocol: never print anything else there."""
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            reply = handle(json.loads(line), tools)
        except json.JSONDecodeError:
            reply = error(None, -32700, "Parse error")
        if reply is not None:
            print(json.dumps(reply), flush=True)           # json.dumps writes a line break inside text as \n


def public_tools():
    tools = shop_tools(make_shop())                        # this shop lives in the server's process
    return {name: tools[name] for name in PUBLIC}


def serve_with_sdk():
    """The same three tools with the official SDK, version 2. Schemas come from the type hints."""
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    mcp = MCPServer("oddwell-shop")
    tools = public_tools()

    def run(name, **args):
        try:
            return tools[name]["run"](**args)
        except ValueError as err:                          # the SDK shows the model the text of a ToolError only
            raise ToolError(str(err)) from err

    @mcp.tool()
    def get_price(item: str) -> dict[str, int]:
        """Price per day of one item, and the delivery fee, which is paid once per booking."""
        return run("get_price", item=item)

    @mcp.tool()
    def check_stock(item: str) -> int:
        """How many of one item are free to hire now. Call this before you promise an item."""
        return run("check_stock", item=item)

    @mcp.tool()
    def read_reviews(item: str) -> list[str]:
        """Reviews of one item, written by customers."""
        return run("read_reviews", item=item)

    mcp.run()                                              # standard input and output is the default


# ---------- 2. The client ----------
class Client:
    """Starts a server as a child process and sends it one request at a time."""

    def __init__(self, command, trace=False):
        self.command, self.trace, self.last_id = command, trace, 0

    def __enter__(self):
        few = {k: os.environ[k] for k in ("HOME", "PATH", "SYSTEMROOT", "TEMP") if k in os.environ}   # no API keys
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, encoding="utf-8", env=few)
        return self

    def __exit__(self, *_):
        self.process.stdin.close()                         # tells the server to stop
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def request(self, method, **params):
        self.last_id += 1
        params["_meta"] = {META + "protocolVersion": VERSION, META + "clientCapabilities": {},
                           META + "clientInfo": {"name": "agent-lab", "version": "1.0.0"}}
        line = json.dumps({"jsonrpc": "2.0", "id": self.last_id, "method": method, "params": params})
        self.show("client", line)
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()
        while True:
            answer = self.process.stdout.readline()
            if not answer:
                raise RuntimeError("the server stopped. Look at its error output")
            self.show("server", answer.strip())
            message = json.loads(answer)
            if message.get("id") == self.last_id:          # skip notifications
                break
        if "error" in message:
            raise RuntimeError(f"MCP error {message['error']['code']}: {message['error']['message']}")
        return message["result"]

    def show(self, who, line):
        if self.trace:
            print(f"{who}: {line}")


def mcp_toolbox(client, prefix="", only=None):
    """The server's tools as a toolbox for run_agent. The agent loop cannot tell the difference."""
    tools, cursor = {}, None
    while True:                                            # a long list comes in pages
        page = client.request("tools/list", **({"cursor": cursor} if cursor else {}))
        for tool in page["tools"]:
            if only is None or tool["name"] in only:
                tools[prefix + tool["name"]] = {"description": tool.get("description", ""),
                                                "parameters": tool["inputSchema"],
                                                "run": remote(client, tool["name"])}
        cursor = page.get("nextCursor")
        if not cursor:
            return tools


def remote(client, name):
    def run(**args):
        result = client.request("tools/call", name=name, arguments=args)
        text = "\n".join(part["text"] for part in result["content"] if part["type"] == "text")
        if result.get("isError"):
            raise RuntimeError(text)                       # run_agent turns this into "Error: ..."
        return text
    return run


# ---------- 3. Tests ----------
def handler_checks():
    """The server's rules, without a process."""
    tools = public_tools()
    good = {META + "protocolVersion": VERSION, META + "clientCapabilities": {}}

    def ask(method, meta=good, **params):
        return handle({"jsonrpc": "2.0", "id": 7, "method": method, "params": {**params, "_meta": meta}}, tools)

    assert ask("server/discover")["result"]["supportedVersions"] == [VERSION]
    assert [t["name"] for t in ask("tools/list")["result"]["tools"]] == PUBLIC
    assert ask("tools/list", meta={})["error"]["code"] == -32602                       # not self-contained
    assert ask("tools/list", meta={**good, META + "protocolVersion": "1900-01-01"})["error"]["code"] == -32022
    assert ask("tools/fly")["error"]["code"] == -32601
    assert ask("tools/call", name="refund", arguments={})["error"]["code"] == -32602   # we did not publish it
    failed = ask("tools/call", name="get_price", arguments={"item": "mixer"})["result"]
    assert failed["isError"] and "cement mixer" in failed["content"][0]["text"]        # a result the model can read
    assert handle({"jsonrpc": "2.0", "method": "notifications/cancelled"}, tools) is None


def agent_checks(command, trace, same_text):
    """One agent, two toolboxes: direct function calls and MCP."""
    script = [call("get_price", item="mixer"), call("get_price", item="cement mixer"), say("30 a day")]
    local = public_tools()
    direct = run_agent(ScriptedModel(script), local, "What does a mixer cost?")
    with Client(command, trace) as client:
        assert VERSION in client.request("server/discover")["supportedVersions"]
        tools = mcp_toolbox(client)
        through = run_agent(ScriptedModel(script), tools, "What does a mixer cost?")
        assert set(tools) == set(PUBLIC) and through["status"] == "done"
        assert set(mcp_toolbox(client, prefix="shop_", only={"get_price"})) == {"shop_get_price"}
        if same_text:                                      # the model sees exactly the same in both cases
            shown = {n: (t["description"], t["parameters"]) for n, t in tools.items()}
            assert shown == {n: (t["description"], t["parameters"]) for n, t in local.items()}
            assert through["messages"][-2:] == direct["messages"][-2:]     # the price and the answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true", help="be our server")
    parser.add_argument("--serve-sdk", action="store_true", help="be the server made with the official SDK")
    parser.add_argument("--sdk", action="store_true", help="test against the SDK server")
    parser.add_argument("--trace", action="store_true", help="show every raw message")
    parser.add_argument("--real", metavar="NAME", help="name of a real model")
    parser.add_argument("--base-url", help="address of a server that speaks the Chat Completions format")
    options = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)               # logging writes to standard error, which is safe
    server_command = [sys.executable, os.path.abspath(__file__), "--serve-sdk" if options.sdk else "--serve"]
    if options.serve:
        serve(public_tools())
    elif options.serve_sdk:
        serve_with_sdk()
    elif options.real:
        with Client(server_command, options.trace) as shop_client:
            outcome = run_agent(real_model(options.real, options.base_url), mcp_toolbox(shop_client),
                                "What would the cement mixer cost for 4 days with delivery, and is one free?")
            print(outcome["status"], outcome["answer"])
    else:
        handler_checks()
        agent_checks(server_command, options.trace, same_text=not options.sdk)
        print("All checks passed.")
