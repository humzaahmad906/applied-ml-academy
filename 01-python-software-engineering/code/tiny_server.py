"""One-request HTTP server on a plain socket (lesson 1.28). This script has not been run yet.

For learning only. It answers one connection at a time, on your own machine, and then stops.

    uv run code/tiny_server.py        # answer one request, then stop
    uv run code/tiny_server.py 5      # answer five requests, one after the other
"""

import json
import socket
import sys

HOST, PORT = "127.0.0.1", 8023
MAX_HEAD = 16_384      # bytes we accept before the blank line
MAX_BODY = 65_536      # bytes we accept after it
REASONS = {200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed"}
TOTALS = {"food": "45.00", "transport": "6.00", "home": "64.00", "fun": "15.00"}


class BadRequest(Exception):
    """The bytes we received are not a request we can read."""


def parse_head(head: bytes) -> tuple[str, str, dict[str, str]]:
    """Turn the bytes before the blank line into method, target and headers."""
    try:
        first, *rest = head.decode("ascii").split("\r\n")
    except UnicodeDecodeError as error:
        raise BadRequest("the head must be plain ASCII") from error
    parts = first.split(" ")
    if len(parts) != 3 or not parts[2].startswith("HTTP/1."):
        raise BadRequest("the first line must be: METHOD target HTTP/1.1")
    headers = {}
    for line in rest:
        name, colon, value = line.partition(":")
        if not colon:
            raise BadRequest("a header line has no colon")
        headers[name.lower()] = value.strip()
    return parts[0], parts[1], headers


def read_request(conn: socket.socket) -> tuple[str, str, dict[str, str], bytes]:
    """Read one whole request. One recv is not one message, so we loop."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            raise BadRequest("the connection closed before the blank line")
        data += chunk
        if len(data) > MAX_HEAD + MAX_BODY:
            raise BadRequest("the head is too long")
    head, body = data.split(b"\r\n\r\n", 1)
    if len(head) > MAX_HEAD:
        raise BadRequest("the head is too long")
    method, target, headers = parse_head(head)

    length_text = headers.get("content-length", "0")
    if not length_text.isdigit() or int(length_text) > MAX_BODY:
        raise BadRequest("Content-Length is missing its number, or is too large")
    length = int(length_text)
    while len(body) < length:
        chunk = conn.recv(4096)
        if not chunk:
            raise BadRequest("the connection closed in the middle of the body")
        body += chunk
    return method, target, headers, body[:length]


def route(method: str, target: str, body: bytes) -> tuple[int, dict, dict[str, str]]:
    """Choose the answer: status code, JSON payload, extra headers."""
    path = target.partition("?")[0]
    if path == "/totals":
        if method != "GET":
            return 405, {"error": "use GET"}, {"Allow": "GET"}
        return 200, TOTALS, {}
    if path == "/measure":
        if method != "POST":
            return 405, {"error": "use POST"}, {"Allow": "POST"}
        try:
            text = body.decode("utf-8")
            json.loads(text)
        except ValueError:      # bad UTF-8 and bad JSON are both ValueErrors
            return 400, {"error": "the body is not JSON in UTF-8"}, {}
        return 200, {"characters": len(text), "bytes": len(body)}, {}
    return 404, {"error": "nothing here"}, {}


def build_response(status: int, payload: dict, extra: dict[str, str] | None = None) -> bytes:
    """Lay out a response: status line, headers, blank line, body."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),       # bytes, not characters
        "Connection": "close",
        **(extra or {}),
    }
    lines = [f"HTTP/1.1 {status} {REASONS[status]}"]
    lines += [f"{name}: {value}" for name, value in headers.items()]
    return "\r\n".join(lines).encode("ascii") + b"\r\n\r\n" + body


def answer(conn: socket.socket) -> None:
    """Read one request from an open connection and write one response."""
    conn.settimeout(10)
    try:
        method, target, headers, body = read_request(conn)
    except BadRequest as error:
        conn.sendall(build_response(400, {"error": str(error)}))
        return
    except TimeoutError:
        print("the client connected but went quiet")
        return
    print(method, target, headers, body)
    conn.sendall(build_response(*route(method, target, body)))


def serve(count: int) -> None:
    with socket.create_server((HOST, PORT)) as listener:
        print(f"listening on http://{HOST}:{PORT}")
        for _ in range(count):
            conn, _address = listener.accept()      # waits here for a client
            with conn:
                answer(conn)


if __name__ == "__main__":
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
