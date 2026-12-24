<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Cloud and Kubernetes cover">
</p>

<h1 align="center">9. Cloud and Kubernetes: Beginner</h1>

<p align="center">From a file on a laptop to one server that answers, survives a restart, and can be built again.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [9.1 The Job: From a Laptop to a Service People Use](01-the-job.md) |
| Size | 12 lessons, 2 of them projects. About 26 hours for the lessons, and half a day and 1 to 2 days for the projects |
| Before you start | Python up to lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md), [the shell](../../01-python-software-engineering/beginner/13-the-shell.md) and [the first lesson on git](../../01-python-software-engineering/beginner/14-what-a-commit-stores.md). A few later lessons need a little more, see below |
| Tools used | Linux in a virtual machine, SSH, systemd, Docker, nginx, Terraform |
| Money | Free on your own computer. Three labs use a cloud account, and each has [a way without one](#cost) |
| Install | [Set up once](../README.md#setup) |
| Next level | [Intermediate](../intermediate/README.md) |

## Who this is for

You can write a small Python program and use a terminal. You have never looked after a server, or only by luck.

**Start here if you can** move around in a shell, read a JSON file in Python, and find out why your program stopped with an error.

If you already run containers on a server and know what a role in a cloud is, look at the check on the [Intermediate page](../intermediate/README.md#check). You may be able to start there.

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 9.3 | [1.17 GitHub, SSH Keys and Pull Requests](../../01-python-software-engineering/beginner/17-github-and-pull-requests.md), the part on SSH keys |
| 9.4 | [1.28 How a Request Travels](../../01-python-software-engineering/intermediate/28-how-a-request-travels.md) |
| 9.7 | [1.30 A Web API with FastAPI](../../01-python-software-engineering/intermediate/30-fastapi-and-validation.md), if you have never written a web service |
| 9.8 | [1.18 Packages and Environments](../../01-python-software-engineering/beginner/18-packages-and-environments.md) and [1.19 Tests](../../01-python-software-engineering/beginner/19-tests.md) |

<a id="lessons"></a>
## Lessons

- 9.1 [The Job: From a Laptop to a Service People Use](01-the-job.md)
- 9.2 [Linux on a Server](02-linux-on-a-server.md)
- 9.3 [Remote Work That Survives](03-remote-work.md)
- 9.4 [Networks](04-networks.md)
- 9.5 [A Container from Linux Parts](05-container-from-scratch.md)
- 9.6 [Images That Build Fast and Stay Small](06-images.md)
- 9.7 [Running a Model Service](07-running-a-service.md)
- 9.8 **[Project 1: Ship One Model as an Image](08-project-model-image.md)**
- 9.9 [Renting Machines](09-renting-machines.md)
- 9.10 [Who May Do What: Identity and Permissions](10-identity.md)
- 9.11 [Infrastructure as Code](11-infrastructure-as-code.md)
- 9.12 **[Project 2: One Service on One Server](12-project-one-server.md)**

Parts marked **optional** show how something works inside, or belong to GPUs. Skip them on a first reading. Nothing later in this level needs them. Links to lessons 9.13 and higher lead to the next levels, and you can leave them for later.

<a id="cost"></a>
### What can cost money

All other lessons of this level run on your own computer. The prices were read on 23 December 2026.

| Lesson | If you forget the lab for 30 days | Without an account |
| --- | --- | --- |
| [9.9 Renting Machines](09-renting-machines.md) | \$12.53 for a small machine, its address and two disks | read the steps, and say after each one what still bills |
| [9.10 Identity](10-identity.md) | less than one cent | decide the requests on paper, then with `python code/iam_lab.py --show` |
| [9.11 Infrastructure as Code](11-infrastructure-as-code.md) | nothing | `python code/mini_terraform.py` plays the same cases |
| [9.12 Project 2](12-project-one-server.md) | nothing. An optional part on a rented machine: \$12.53 | the whole project runs on your own computer |

**Which cloud?** You choose in lesson 9.1. The three labs above are written out for AWS. Each lesson has the names and short commands for Azure and Google Cloud.

<a id="check"></a>
## Are you ready to start?

Answer in your head, then open the answer. Questions 1 to 6 matter now. Questions 7 to 9 matter from the lesson that is named.

<details>
<summary>1. In a terminal, how do you go one folder up, and how do you see all files, also the hidden ones?</summary>

`cd ..` and `ls -a`. Gap: lesson [1.13](../../01-python-software-engineering/beginner/13-the-shell.md).
</details>

<details>
<summary>2. What does <code>python train.py &gt; log.txt</code> do?</summary>

It runs the program and writes what it prints into a file. Error messages still go to the screen. Gap: lesson [1.13](../../01-python-software-engineering/beginner/13-the-shell.md).
</details>

<details>
<summary>3. <code>ls -l</code> shows <code>-rw-r-----</code>. Who may read the file?</summary>

The owner and the members of its group. Nobody else. Gap: lesson [1.13](../../01-python-software-engineering/beginner/13-the-shell.md). Lesson 9.2 goes on from there.
</details>

<details>
<summary>4. How do you read a JSON file in Python, and what do you get?</summary>

`json.load` on the open file. You get dicts, lists, texts and numbers. Gap: lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md).
</details>

<details>
<summary>5. A program stops with ten lines of error text. Where do you look first?</summary>

At the last line, which names the error, and then at the last line of your own code above it. Gap: lesson [1.7](../../01-python-software-engineering/beginner/07-errors-and-debugging.md).
</details>

<details>
<summary>6. What does a git commit store: a change, or a picture of all files?</summary>

A picture of all files, with a link to the commit before. Gap: lesson [1.14](../../01-python-software-engineering/beginner/14-what-a-commit-stores.md).
</details>

<details>
<summary>7. From lesson 9.3 on: which half of an SSH key may you give away?</summary>

The public one. The private one stays on your computer. Gap: lesson [1.17](../../01-python-software-engineering/beginner/17-github-and-pull-requests.md).
</details>

<details>
<summary>8. From lesson 9.4 on: a request gets status 503, another gets no answer at all. What is the difference?</summary>

In the first case a server answered and said that it cannot serve you now. In the second you do not know whether anything was reached. Gap: lesson [1.28](../../01-python-software-engineering/intermediate/28-how-a-request-travels.md).
</details>

<details>
<summary>9. From lesson 9.8 on: what does <code>pytest</code> do with a function called <code>test_ready</code>?</summary>

It finds it by its name, runs it, and reports a failure if an `assert` in it is false. Gap: lesson [1.19](../../01-python-software-engineering/beginner/19-tests.md).
</details>

## What you can do at the end

- find the broken place between a user and a model with a few questions
- explain any "Permission denied" on a Linux machine, and keep a program running after you log out
- build a small image, name it so that it cannot change, and stop it without losing a request
- say why a cloud refuses a machine, and what a rented one costs if you forget it
- read a policy and decide whether a request will be allowed
- read a Terraform plan and find the line that destroys something
- run one service on one server, bring in a new version, go back, and repair it with a runbook

You will have two projects to show: an image with tests, and a server that you deleted and built again from files.

## What this level does not make you ready for

It does not make you ready for most jobs with a title such as Cloud Engineer or DevOps Engineer. We read 172 adverts for cloud, platform and reliability engineers on 24 December 2026. 55 had no word such as Senior or Staff in the title. 49 of those gave a number of years, and the middle value was 3. Most of the 55 also name something from the next level, above all Kubernetes. There was no advert for juniors among them, so we cannot tell you what those ask for.

It does help with support and operations work, with looking after the server of a small team, and as a base for the courses on models in use. If you want the title, go on to [Intermediate](../intermediate/README.md).
