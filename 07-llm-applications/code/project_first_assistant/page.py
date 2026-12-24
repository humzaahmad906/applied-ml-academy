"""The web page of lesson 7.10, with the assistant of Project 1 behind it.

What was tried: login, one question and the log, with the `copy` writer and requests from curl. Not tried: a real browser.

python code/assistant_page.py invite ana                                          # a password, and its hash
ASSISTANT_USERS=ana:<hash> python code/project_first_assistant/page.py serve --name best
python code/project_first_assistant/page.py log                                   # what people asked

`best` is the name of the development run whose settings you want. Then open http://127.0.0.1:8000
"""
import argparse
import json
import os

from assistant import HERE, Assistant
from assistant_page import Store, create_app, read_users
from evaluate import saved

DATABASE = HERE / "runs" / "page.db"


def show_log(store):
    rows = store.db.execute("SELECT day, person, question, record, thumb FROM answers ORDER BY rowid").fetchall()
    for day, person, question, record, thumb in rows:
        record = json.loads(record) if record else {"answer": "(no answer was finished)", "sources": []}
        vote = {None: "no vote", 1: "thumb up", 0: "thumb down"}[thumb]
        print(f"\n{day}  {person}  {vote}\n  question: {question}\n  answer:   {record['answer']}")
        print(f"  passages: {'; '.join(record['sources']) or 'none'}")
    print(f"\n{len(rows)} questions")


def main():
    parser = argparse.ArgumentParser(description="Put the assistant on a page.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve").add_argument("--name", required=True, help="the development run to use")
    commands.add_parser("log")
    args = parser.parse_args()
    if args.command == "log":
        show_log(Store(DATABASE))
    else:
        import uvicorn
        assistant = Assistant(saved(args.name)["settings"])
        uvicorn.run(create_app(Store(DATABASE), assistant, read_users(os.environ.get("ASSISTANT_USERS", ""))))


if __name__ == "__main__":
    main()
