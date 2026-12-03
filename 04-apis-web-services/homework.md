# Homework: Course 04, APIs & Web Services

One block per lesson. Read the lesson first, then do the task.

## 01. How the Web Works: HTTP Fundamentals

Lesson: [01-http-fundamentals.md](01-http-fundamentals.md)

Pick a public API that needs no authentication — GitHub's user endpoint (`https://api.github.com/users/<name>`) works well. Run `curl -v` against it and read the output line by line: identify the method, the request headers (`>`), the status code, and the response headers (`<`). Then try `curl -H "Accept: application/xml" ...` and see whether the status code or Content-Type changes. Finally, hit a URL that does not exist (add `/nope` to the path) and confirm you get a 404. Write down, in your own words, one thing each header in the request seemed to do.

## 02. JSON and REST: Designing Resource APIs

Lesson: [02-json-and-rest.md](02-json-and-rest.md)

Design, on paper, a small REST API for a dataset registry. Decide on your resources (datasets, and perhaps versions within a dataset) and write out the full set of endpoints — method plus path — for listing, fetching one, creating, updating, and deleting. Add at least one query-parameter example for filtering (say, by format) and one for pagination. For each endpoint, note whether it is safe, idempotent, or neither, and justify your choice of POST versus PUT for creation. Then write a sample JSON request body and a sample JSON response body for the "create a dataset" endpoint.

## 03. Consuming APIs from Python

Lesson: [03-consuming-apis.md](03-consuming-apis.md)

Write a script that fetches *all* public repositories for a GitHub user, following the offset/limit pagination loop above, and prints how many it found along with the name of the one with the most stars. Add `raise_for_status()` and a `timeout` to every call. Then, deliberately point it at a username that does not exist and confirm your error handling surfaces a clear message rather than a raw traceback. As a stretch, rewrite the same fetch using `httpx` and compare how little had to change.

## 04. Your First FastAPI Application

Lesson: [04-first-fastapi-app.md](04-first-fastapi-app.md)

Build a small "model registry" API in a single `main.py`. Add a root route returning a status message, a `GET /models` route that accepts optional `framework` and `limit` query parameters, a `GET /models/{model_id}` route that echoes the id, and a `POST /predictions` route that returns `201`. Run it with `uvicorn ... --reload`, then open `/docs` and exercise every endpoint from the Swagger UI. Deliberately request `/models/abc` and observe the automatic `422` — then read the error body to see exactly what FastAPI told the caller.

## 05. Request and Response Models with Pydantic

Lesson: [05-pydantic-models.md](05-pydantic-models.md)

Extend the model-registry API from Lesson 04. Define a `RegisterModel` request model with a non-empty `name`, a `framework` string, and an `accuracy` field constrained to the range 0–1 using the `Annotated` + `Field` pattern. Add a `@model_validator(mode="after")` that rejects any model whose name contains a space. Then define a separate `ModelPublic` response model that omits an internal field (say, a storage path your handler includes), wire it up with `response_model=`, and confirm through `/docs` that the secret field never appears in the response. Finally, send an accuracy of `1.5` and read the `422` Pydantic returns.

## 06. Errors, Dependencies, and Middleware

Lesson: [06-errors-dependencies-middleware.md](06-errors-dependencies-middleware.md)

Extend the model-registry API from earlier lessons. Add a `GET /models/{model_id}` route that raises `HTTPException(status_code=404, detail="Model not found")` for unknown ids, and confirm the JSON body. Write a `get_settings` dependency returning a small config dict and inject it into two different routes with `Depends()`. Add a timing middleware that sets an `X-Process-Time` header, then call any endpoint with `curl -i` and read that header off the response. Finally, register an `@app.exception_handler(ValueError)` that returns a `400`, raise a `ValueError` from inside a route, and verify you get a clean `{"detail": ...}` instead of a stack trace.

## 07. Serving an ML Model Behind an Endpoint

Lesson: [07-serving-an-ml-model.md](07-serving-an-ml-model.md)

Run the `train.py` above to produce `model.joblib`, then build the serving app: load the bundle in `lifespan`, store the model and version on `app.state`, and add the `/predict`, `/health`, and validation pieces. Start it with `uvicorn main:app --reload`, open `/docs`, and POST a valid iris row like `{"features": [5.1, 3.5, 1.4, 0.2]}` to see a shaped prediction with a confidence and version. Then hit `/health` and confirm it reports the model loaded. Finally, send a body with only three features and with a `NaN`, and verify you get clean `422`s rather than a crash.

## 07b. Streaming Responses and SSE

Lesson: [07b-streaming-responses-and-sse.md](07b-streaming-responses-and-sse.md)

Install `pip install fastapi uvicorn sse-starlette anthropic` and set `ANTHROPIC_API_KEY`. Build the `/chat` route above, start it with `uvicorn main:app --reload`, and hit it with the `httpx` client snippet — watch the answer print token by token instead of all at once. Then break something on purpose: wrap the `async with` block in a `try/except` and, in the `except`, `yield {"event": "error", "data": str(e)}` — pass a bad model name and confirm the client receives a clean error event mid-stream rather than a dropped connection. Finally, compare the two response styles: add a second non-streaming route that returns `await stream.get_final_message()` and time how long until the first byte reaches the client versus the streaming route. The difference is the whole point of this lesson.

## 08. Authentication, Rate Limiting, and Security Basics

Lesson: [08-auth-and-security.md](08-auth-and-security.md)

Take the predict API from Lesson 07 and secure it. Add an `APIKeyHeader` dependency that reads valid keys from an `API_KEYS` environment variable and rejects missing or wrong keys with `401`; attach it to the `/predict` route. Test it three ways: no header (expect `401`), a wrong key (`401`), and a correct key (`200`). Then add `CORSMiddleware` allowing a single made-up front-end origin. Finally, move the key list into a `pydantic-settings` `Settings` class backed by a `.env` file, add that file to `.gitignore`, and confirm the app still starts by reading the keys from the environment rather than any literal in your code.

## 09. Async Basics and Concurrency for APIs

Lesson: [09-async-and-concurrency.md](09-async-and-concurrency.md)

Write two small `async` routes. The first, `/slow-bad`, calls `time.sleep(3)`; the second, `/slow-good`, calls `await asyncio.sleep(3)`. Start the server, then open two terminals and hit each route twice at once (e.g. with `curl` in the background). Observe that the two `/slow-bad` calls total about six seconds because the loop is blocked, while the two `/slow-good` calls finish in about three seconds because they overlap. Then write an `async` route that uses `httpx.AsyncClient` and `asyncio.gather` to fetch three public URLs concurrently, and confirm it is roughly as fast as the single slowest request rather than their sum.

## 09b. WebSockets, File Uploads, and Background Tasks

Lesson: [09b-websockets-uploads-and-background-tasks.md](09b-websockets-uploads-and-background-tasks.md)

Build a small image classifier API (any pretrained model, or a stub that returns a fixed label). Add three routes: a `POST /predict-image` that reads an uploaded image with `await file.read()` and returns a prediction, rejecting non-images with `415` and files over 5 MB with `413`; a `POST /predict-batch` that accepts a list of inputs and returns a list of predictions in order; and a `BackgroundTasks` log write on the single-image route. Confirm the log line appears *after* the response returns. Then add a `@app.websocket("/ws")` echo endpoint and connect to it with a tiny client (`websockets` library or the browser console) — send three messages and watch each echo come straight back, then close the connection and confirm your `WebSocketDisconnect` handler fires. See Lesson 07 for loading the model once at startup, Lesson 07b for one-way streaming, and Lesson 09 for keeping CPU-bound inference off the event loop.

## 10. Testing, Documentation, and API Versioning

Lesson: [10-testing-docs-versioning.md](10-testing-docs-versioning.md)

Write a full test suite for the predict API from Lesson 07. Create a `conftest.py` with a `client` fixture and a second fixture that overrides the model dependency with a stub returning a fixed class. Then write tests covering: the happy path (`200` with a valid four-feature body and a confidence in `[0, 1]`), a validation error (`422` for the wrong number of features), an auth failure if you added the Lesson 08 API key (`401` with no key), and the health check (`GET /health` returns the model-loaded status). Run it with `pytest -v`, then add `summary`, `description`, and `tags` to your routes and confirm at `/docs` that the descriptions and grouping appear.
