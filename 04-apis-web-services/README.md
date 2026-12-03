<p align="center">
  <img width="100%" src="images/banner.svg" alt="APIs &amp; Web Services cover">
</p>

<h1 align="center">APIs &amp; Web Services</h1>

<p align="center">Build and consume HTTP services, the interface between your model and the world. HTTP, REST, and a full FastAPI app serving predictions. The prereq every MLOps, GenAI, and Systems track assumes.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-04-0891b2?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-12-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [How the Web Works: HTTP Fundamentals](01-http-fundamentals.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | Programming & Tools |
| Time | About 12 hours, self-paced |
| Level | Beginner |

## About the course

Build and consume HTTP services, the interface between your model and the world. HTTP, REST, and a full FastAPI app serving predictions. The prereq every MLOps, GenAI, and Systems track assumes.

## Who should join

- Beginners who want a solid coding base
- Analysts and scientists who want to write real software
- Engineers who want cleaner, tested, shippable code

## Prerequisites

None. This course starts from the basics.

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 4.1 [How the Web Works: HTTP Fundamentals](01-http-fundamentals.md) - Almost every ML system you will build talks to the outside world over HTTP: you call an API to fetch training data, you download a model from a hub, and eventually...
- 4.2 [JSON and REST: Designing Resource APIs](02-json-and-rest.md) - In Lesson 01 you saw that most API bodies are JSON and that requests name a method and a URL.
- 4.3 [Consuming APIs from Python](03-consuming-apis.md) - You have seen HTTP on the wire with curl and learned how REST APIs are shaped.
- 4.4 [Your First FastAPI Application](04-first-fastapi-app.md) - So far you have been a *client*, calling other people's APIs.
- 4.5 [Request and Response Models with Pydantic](05-pydantic-models.md) - In Lesson 04 your routes accepted simple path and query parameters, but a real ML endpoint receives a *structured body*, a batch of features, a set of options, a...
- 4.6 [Errors, Dependencies, and Middleware](06-errors-dependencies-middleware.md) - Your API so far returns happy results, but real services spend a surprising amount of their time saying "no": the requested model does not exist, the input failed a...
- 4.7 [Serving an ML Model Behind an Endpoint](07-serving-an-ml-model.md) - This is the lesson everything so far has been building toward.
- 4.7b [Streaming Responses and SSE](07b-streaming-responses-and-sse.md) - In Lesson 07 an endpoint took a request, ran inference, and returned one response.
- 4.8 [Authentication, Rate Limiting, and Security Basics](08-auth-and-security.md) - The moment your model API is reachable by anyone, you have to answer two questions on every request: *who is this?* (authentication) and *are they allowed to do...
- 4.9 [Async Basics and Concurrency for APIs](09-async-and-concurrency.md) - FastAPI lets you write routes two ways, with def or with async def, and choosing correctly is the difference between an API that handles hundreds of simultaneous...
- 4.9b [WebSockets, File Uploads, and Background Tasks](09b-websockets-uploads-and-background-tasks.md) - Lesson 07 served a model behind a request-response endpoint, and Lesson 07b added streaming for the case where the answer arrives token by token.
- 4.10 [Testing, Documentation, and API Versioning](10-testing-docs-versioning.md) - An API you cannot test with confidence is an API you are afraid to change.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../03-software-engineering-practices/">← Software Engineering Practices</a> · <a href="../README.md">All courses</a> · <a href="../05-dsa-interview-prep/">DSA for ML Interviews →</a></p>
