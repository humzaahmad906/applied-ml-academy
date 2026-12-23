# 1.13 The Shell

You have typed commands in a terminal since lesson 1.1. This lesson explains what happens between the moment you press Enter and the moment a program starts. Many shell accidents happen in that gap.

By the end you will be able to:

- predict which words a program receives from the line that you typed
- say why "command not found" appears, and where the shell looked
- read and set the permissions of a file
- join small programs with pipes, and check the result by hand
- write a short script that stops when something goes wrong

**You need:** lessons 1.1 to 1.9. **Time:** about 2 hours with the lab.

**Which shell?** The terminal is the window. The **shell** is the program inside it that reads your commands. This lesson uses **bash**.

- **Linux:** type `bash` to be sure that you are in it.
- **macOS:** the normal shell has been zsh [since macOS 10.15](https://support.apple.com/en-us/102360). It differs from bash in two places that matter here. Type `bash` before you start, and `exit` when you are done.
- **Windows:** install the Windows Subsystem for Linux (WSL), a real Linux inside Windows. Open PowerShell as administrator, type `wsl --install`, and restart ([Microsoft's guide](https://learn.microsoft.com/en-us/windows/wsl/install), checked on 23 December 2026).

## 1. The problem

A program was told to write its exports to the wrong place. Your downloads folder now holds 300 files that belong in a folder called `archive`, mixed with files that must stay.

You could drag them with the mouse. At two seconds per file, that is ten minutes, and you will probably drag a wrong one.

In the shell it is one line:

```bash
mv export*.csv archive/
```

But what if `archive` does not exist, or a file is called `export march final.csv`, with spaces? To answer that, you have to know who reads the star. It is not `mv`.

First, make a safe place to practise:

```bash
mkdir -p ~/shell-practice/downloads
cd ~/shell-practice/downloads
touch export-{1..300}.csv "export march final.csv" notes.txt "holiday photo.jpg"
```

`touch` creates empty files, and the shell turns `{1..300}` into the numbers 1 to 300. So you have 301 exports and 2 files that must stay.

## 2. Where am I?

Files live in a tree of folders. The top of the tree is called `/`. A **path** is the route to one file or folder.

- An **absolute path** starts at the top: `/home/sam/shell-practice`. It is the same wherever you are.
- A **relative path** starts from the folder that you are in: `downloads/notes.txt`.

The folder you are in is the **current folder**. A program that you start gets the same current folder as the shell. That is why `spending.csv` in a Python program means "look in the folder where I was started" ([lesson 1.8](08-files-and-iterators.md)).

Three short names help: `.` is the current folder, `..` is the folder above it, and `~` is your home folder. `cd -` goes back to the folder you were in before.

These commands do most of the daily work:

| Command | What it does | Watch out for |
|---|---|---|
| `pwd` | prints the current folder | |
| `ls -la` | lists files with details | without `-a`, names that start with a dot are hidden |
| `mkdir -p a/b` | makes folders, also the ones in between | |
| `cp a b` | copies a file | replaces `b` without asking |
| `mv a b` | moves or renames | the same; `-n` prevents that |
| `rm a` | deletes a file | there is no bin and no undo |
| `less a` | shows a long file; `q` quits | |

Press **Tab** after a few letters and the shell completes the name. It also takes care of spaces in the name. **Ctrl+C** stops a running program.

## 3. What happens when you press Enter

Five things happen, in this order:

1. **Split.** The shell cuts the line into words at the spaces. Quotes hold words together.
2. **Expand.** It replaces some words with others: `~` with your home folder, `$name` with a value, `*.csv` with a list of matching files.
3. **Find.** It takes the first word and looks for a program with that name.
4. **Start.** It starts the program and hands over the other words as a list.
5. **Wait.** When the program ends, the shell keeps a small number, the **exit code**.

The order matters. Steps 1 and 2 are done before the program starts, so `mv` never sees a star. If the folder holds only `export-1.csv`, `export-2.csv` and `notes.txt`, then

```bash
mv export*.csv archive/
```

starts `mv` with three words after its name: `export-1.csv`, `export-2.csv`, `archive/`. `mv` moves the others into the last one, and refuses if that is not a folder.

So you can look before you jump. `printf` can print each word it receives between brackets, on its own line:

```bash
printf '[%s]\n' mv export*.csv archive/
```

Nothing is moved. You see the exact list. Do this before you delete or move many files.

A pattern such as `export*.csv` is called a **glob**. `*` stands for any run of characters, also none, and `?` stands for exactly one. If nothing matches, bash hands over the pattern itself, star included, so you get a strange error about a file called `*.csv`. In zsh the command does not start at all. That is the first difference.

### Quotes decide what is one word

Set a variable with no spaces around `=`, and read it with `$`:

```bash
f="export march final.csv"
```

Now work out by hand which words `mv` receives.

| You type | Words that `mv` receives | How many |
|---|---|---|
| `mv $f archive/` | `export`, `march`, `final.csv`, `archive/` | 4 |
| `mv "$f" archive/` | `export march final.csv`, `archive/` | 2 |

In the first line, bash replaces `$f` and then **splits the result again** at the spaces. `mv` looks for three files that do not exist. If a file called `march` does exist, it gets moved by mistake.

So here is the rule: **put double quotes around every variable, always.** zsh does not split again, which is [the second difference](https://zsh.sourceforge.io/FAQ/zshfaq03.html). So a line can work in your macOS terminal and fail in a bash script.

**Double quotes** keep words together, but `$name` is still replaced. **Single quotes** switch everything off: `'$f'` is a dollar sign and an f. Inside either kind, a star is just a star.

### The exit code

Every program ends with a number from 0 to 255. **0 means success, anything else means some kind of failure.** The number of the last command is in `$?`:

```bash
ls notes.txt
echo $?
```

There are many ways to fail, so the other numbers can say which. Your Spendlog script stops with exit code 1 at a bad line.

`a && b` runs `b` only if `a` succeeded. `a || b` runs `b` only if `a` failed. So `mkdir -p archive && mv -n export*.csv archive/` moves nothing when `archive` cannot be made. Do not run it yet: the lab needs the files.

## 4. How the shell finds a program

You type `python3`. Where is it? A few commands, such as `cd`, are part of the shell. For the others, bash reads a list of folders called **`PATH`**, and searches them **from left to right**. The first match wins.

Work through an example. `PATH` holds folders separated by colons:

```text
/home/sam/.local/bin:/usr/local/bin:/usr/bin
```

There is a `python3` in the second folder and another one in the third. The search stops at the second folder. The Python in `/usr/bin` is not used, even if it is newer. A package that you installed into that one will not be found.

See your own list and every match:

```bash
echo "$PATH"
type -a python3
```

If no folder has a match, you get "command not found" and exit code 127. The program may still be on your computer, in a folder that is not **on the list**.

The current folder is normally not on the list. That is why you start your own script with `./script.sh`. A word with a slash in it is a path, so the shell skips the search. If the current folder were searched first, a file called `ls` in a downloaded folder could run instead of the real one.

### Environment variables

`PATH` is an **environment variable**: a name and a text value that a program receives when it starts. Lesson 1.21 ([Settings, secrets and logs](21-settings-secrets-logs.md)) uses them for settings.

A plain shell variable stays inside the shell. `export` marks it for programs that you start from there:

```bash
LIMIT=500                      # only this shell knows it
export LIMIT                   # programs started from here get it too
LIMIT=900 python3 report.py    # another value, only for this one run
```

A started program gets a **copy**. It can change its copy, but never yours. The same is true for the current folder. So a script that runs `cd /tmp` moves only itself, not your terminal. This is also why `cd` must be part of the shell.

A variable is gone when you close the terminal. To keep it, put the `export` line in the file that your shell reads at the start: `~/.bashrc` for bash, `~/.zshrc` for zsh.

## 5. Who may do what: permissions

`ls -l` starts each line with something like `-rw-r-----`. The first character says what it is: `-` for a file, `d` for a folder. The other nine are three groups of three: the **owner**, the **group** of the file, and **everyone else**. Each group has read (`r`), write (`w`) and execute (`x`), or a dash where the right is missing.

As a number, read is 4, write is 2 and execute is 1. Add them up per group:

| Who | Letters | Sum | Digit |
|---|---|---|---|
| owner | `rw-` | 4 + 2 | 6 |
| group | `r--` | 4 | 4 |
| everyone else | `---` | 0 | 0 |

So `-rw-r-----` is **640**.

`chmod` sets them: `chmod 640 spending.csv`, or by letter, `chmod u+x script.sh` (add execute for the owner).

For a **folder** the letters mean something else. `r` lets you list the names, `w` lets you add and remove names, and `x` lets you go in. So whether you can delete a file normally depends on the folder it is in, not on the file.

When you meet "permission denied", find out which right is missing. `chmod 777` hides the problem by letting every user on the machine change the file. A private key needs the opposite: 600, for you alone (lesson 1.17, [GitHub and pull requests](17-github-and-pull-requests.md)).

## 6. Joining small programs

Every program starts with three open channels: **standard input** (0), **standard output** (1) for results, and **standard error** (2) for messages. Normally the first is your keyboard, and the other two are your screen. The shell can connect them to something else:

| You type | Effect |
|---|---|
| `cmd > file` | results go to the file, which is emptied first |
| `cmd >> file` | results are added at the end |
| `cmd 2> file` | only messages go to the file |
| `cmd < file` | the program reads the file as if you typed it |
| `a \| b` | the output of `a` becomes the input of `b` |

The shell sets up these connections **before** the program starts. So `sort names.txt > names.txt` destroys your data: the shell empties the file, and then `sort` reads an empty one. Write to a second file.

The `|` is called a **pipe**. The programs on both sides run **at the same time**. The right one reads the text as it arrives. Try it with `yes`, a program that prints the letter y for ever:

```bash
yes | head -n 3
```

`head` takes three lines and ends. The next time `yes` tries to write, nobody is reading, and the system stops it. If the first program had to finish first, you would wait for ever.

### Count the categories

Save the eight Spendlog lines. The text between the two `EOF` marks goes into the file:

```bash
cd ~/shell-practice
cat > spending.csv <<'EOF'
2026-03-01,food,12.50,groceries
2026-03-02,transport,3.00,bus
2026-03-02,food,4.80,lunch
2026-03-05,home,64.00,electricity
2026-03-08,food,21.30,"bread, milk"
2026-03-09,transport,3.00,bus
2026-03-14,fun,15.00,cinema
2026-03-20,food,6.40,lunch
EOF
```

How many entries does each category have? Three small tools are enough, one of them used twice:

- `cut -d, -f2` cuts each line at the commas (`-d,`) and keeps field 2
- `sort` puts equal lines next to each other
- `uniq -c` joins **neighbouring** equal lines into one and writes the count in front
- `sort -k1,1nr` sorts by the first column, as a number, largest first

```bash
cut -d, -f2 spending.csv | sort | uniq -c | sort -k1,1nr
```

By hand:

| After `cut` | After `sort` | After `uniq -c` |
|---|---|---|
| food | food | 4 food |
| transport | food | 1 fun |
| food | food | 1 home |
| home | food | 2 transport |
| food | fun | |
| transport | home | |
| fun | transport | |
| food | transport | |

The last `sort` puts food first with 4, then transport with 2, then fun and home with 1 each. The counts add up to 8, the number of lines.

**Now leave out the first `sort`.** Look at the left column again. No two neighbours are equal. So `uniq -c` joins nothing and gives eight lines, each with a count of 1. There is no error. `uniq` compares each line only with the one before it, and relies on you to sort first.

### Two more tools

`grep` keeps the lines that match a pattern. `grep food spending.csv` would also match a note such as "dog food", so `grep ',food,' spending.csv` is better. `-i` ignores upper and lower case, `-n` adds line numbers, `-r` searches a whole folder. The exit code is 1 when nothing matched.

`find` walks through a folder and everything below it, and can start a program on what it finds:

```bash
find downloads -type f -name 'export*.csv' -exec ls -l {} +
```

Here the pattern **is** in quotes, because `find` should get the star, not the shell. The names replace `{}`, and none of them is ever split.

## 7. A small script

A script is a text file with shell commands. This is the core of [`code/count_categories.sh`](code/count_categories.sh):

```bash
#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: bash count_categories.sh FILE" >&2
    exit 2
fi

file=$1
cut -d, -f2 -- "$file" | sort | uniq -c | sort -k1,1nr -k2
```

> Run it yourself: `bash count_categories.sh ~/shell-practice/spending.csv` (from the course's `code/` folder)

Compare each count with the table above. Then run it with no file name, and with a name that does not exist. Type `echo $?` after each run: the three cases should give three different numbers.

- `#!/usr/bin/env bash` says which program should read this file when you start it as `./count_categories.sh`. That way of starting also needs the execute right.
- `$#` is the number of words after the script's name, and `$1` is the first of them. `[` needs spaces around it, because it is a command.
- `>&2` sends the message to standard error. If the results go to a file, you still see it on the screen.
- `--` tells `cut` that no options follow, in case a file name starts with a dash.

### What `set -euo pipefail` does

Without this line, bash carries on after a failure. Think of a script with `cd build` and then `rm *`. If there is no `build`, `cd` fails, and `rm` deletes the files in the folder you are in.

- `-e` stops the script when a command fails.
- `-u` makes it an error to use a variable that was never set, such as one with a typing mistake.
- `-o pipefail` makes a pipe fail when **any** part fails. Normally only the last part counts. If `cut` cannot read the file, `sort` still sorts nothing without a problem, and the pipe reports success.

It is not a guarantee. Three gaps to know:

1. `-e` does nothing for a command that is tested by `if`, or that stands left of `&&` or `||`.
2. `grep` returns 1 when it finds nothing. So a harmless "no matches" stops your script.
3. `pipefail` also counts the case where `head` ends early and the program before it is stopped.

### The empty variable

This line is meant to empty a folder. **Read it, do not run it:**

```bash
rm -rf "$DIR/"
```

When `DIR` is empty, the word becomes `/`, the top of the whole tree. The quotes do not help, because nothing is split. `-u` does not help either: `DIR` **is** set, to an empty text. Many versions of `rm` refuse a plain `/`, but you should not depend on that.

The repair is `${DIR:?}`. It stops the script when the variable is missing **or empty**. Before you trust any delete line, put `echo` in front and read what it became:

```bash
echo rm -rf "${DIR:?is empty}/"
```

If `DIR` is empty, you get a message and not even the `echo` runs.

## 8. Lab: move 301 files and prove it

You compare two loops on the practice files. Which one handles **every** file? Then you move the files, and count before and after.

**Step 1. Predict.** This kind of loop is common:

```bash
cd ~/shell-practice/downloads
for f in $(ls export*.csv); do ls -d "$f" > /dev/null; done
```

`$(...)` runs a command and puts its output in the line. Then bash splits that text at spaces and line ends. So 300 names give 300 words, and `export march final.csv` gives 3. The loop runs 303 times, and 3 of those runs name a file that does not exist. The quotes around `$f` come too late, because the name was cut before the loop began.

Run it. Good results go to `/dev/null`, a place that throws everything away, so you should see only one message for each of the 3 false names.

**Step 2. Let the shell make the list.** Now use the glob directly:

```bash
for f in export*.csv; do ls -d "$f" > /dev/null; done
```

A name that comes from a glob is never split again. If this loop is right, it prints nothing.

**Step 3. Count, move, count.**

```bash
printf '%s\n' export*.csv | wc -l
mkdir -p archive && mv -n export*.csv archive/
ls archive | wc -l
ls
```

`wc -l` counts lines. How to read the result:

- **Both counts are 301, and only `archive` and the 2 other files are left.** All is well.
- **The second count is lower.** Some files were not moved. Look at what is left.
- **The first count is 1, although you expected many.** Nothing matched, and you counted the pattern itself. Check with `pwd`.

Use a loop only when each file needs something different, such as a new name.

## 9. Where the shell breaks

**Text with structure.** `cut` knows nothing about quotes. Ask for field 4 of our file and the fifth line gives `"bread`, because the comma inside the quotes counts as a border. Our script works only because the category comes **before** any quoted field. For real CSV use Python's `csv` module (lesson 1.8), and for JSON use `json`.

**Different systems.** The bash that comes with macOS is version 3.2, which is very old, so newer features fail there. macOS also has its own versions of tools such as `sed` and `date`, with other options than on Linux. Check with `bash --version`, and read `man sed` on the machine where the script will run.

When a script needs a dictionary or a test, write it in Python. For scripts that you keep, use [ShellCheck](https://www.shellcheck.net/). It reads a script and points out mistakes such as missing quotes.

## Exercises

**1. Words.** A folder holds `a.csv`, `b.csv` and `my c.csv`. How many words does `ls` receive from each line, not counting `ls` itself: `ls *.csv`, `ls "*.csv"`, `ls $(ls *.csv)`? (Answer: 3, 1 and 4. In the last line `my c.csv` is split into 2, so 2 + 2 = 4.)

**2. Permissions.** Write `rwxr-x--x` as a number. (Answer: 7, 4 + 1 = 5, and 1, so 751.)

**3. Another count.** Count the entries per **day**, by changing one character in the pipe from section 6. Which day comes first, and how many lines do you get? (Answer: `-f1`. 2 March comes first with 2. There are 7 lines, because 8 entries fall on 7 different days.)

**4. Find the mistakes.** What is wrong here? Name three problems, without running it.

```bash
cd $1
rm *.tmp
echo done
```

(Answer: `$1` has no quotes, so a folder with a space breaks. If `cd` fails, `rm` runs in the wrong folder. With no argument, `cd` goes to your home folder and succeeds, so the files are deleted there. Repair: `set -euo pipefail`, then `cd -- "${1:?give a folder}"`.)

**5. Harder.** Add a second argument to a copy of `count_categories.sh`: a month such as `2026-03`. Only lines that start with it should count. What happens for a month with no entries? (Answer: `grep "^$2" -- "$file"` before `cut` does the job, since `^` means "start of the line". For an empty month `grep` returns 1, and `pipefail` with `-e` ends the script with exit code 1 and no message.)

## Check yourself

<details>
<summary>Who replaces the star in <code>rm *.tmp</code>, and when?</summary>

The shell, before `rm` starts. `rm` only receives a list of file names.
</details>

<details>
<summary>Your script sets a variable with <code>export</code>. After it ends, your terminal does not have it. Why?</summary>

The script ran as a separate program with its own copy of the environment. Copies are passed down to started programs, never back up.
</details>

## Summary

- The shell splits and expands your line first, and only then starts the program. Use `printf '[%s]\n'` to see the words.
- Put double quotes around every variable. Make lists of files with globs, not with `$(ls)`.
- `PATH` is searched from left to right, and the first match wins. Started programs get a copy of the environment.
- Pipes join programs that run at the same time. Sort before `uniq`.
- `set -euo pipefail` catches many failures, not all. Guard any delete with `${DIR:?}`.

**Next: [1.14 What a commit stores](14-what-a-commit-stores.md).** One line can now change hundreds of files, so it is time for a way to get an old version back.

## Further reading

- [The bash manual page](https://man7.org/linux/man-pages/man1/bash.1.html). The section EXPANSION gives the full order of the steps in section 3.
- [Bash Pitfalls](https://mywiki.wooledge.org/BashPitfalls). A long list of common mistakes. The first one is the loop from our lab.
- [The Unix Shell](https://swcarpentry.github.io/shell-novice/) by Software Carpentry, with many exercises.
