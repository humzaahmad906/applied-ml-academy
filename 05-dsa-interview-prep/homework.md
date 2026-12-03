# Homework: Course 05, DSA for ML Interviews

One block per lesson. Read the lesson first, then do the task.

## 01. Big-O and Complexity

Lesson: [01-big-o-and-complexity.md](01-big-o-and-complexity.md)

1. **Classify these functions.** For each, state the time and space complexity and justify it in one sentence: (a) a function that prints the first element of a list; (b) a function with two nested loops that both run to `n`; (c) a function that repeatedly divides `n` by 3 until it reaches 1; (d) a function that builds and returns a list of the squares of `0..n`. Predict before checking.

2. **Spot the hidden cost.** The following looks linear but is not. Explain its true complexity and rewrite it to be O(n). *Hint: what is the cost of `x in seen` when `seen` is a list?*

   ```python
   def uniques(nums):
       seen = []
       for x in nums:
           if x not in seen:   # what does this cost?
               seen.append(x)
       return seen
   ```

3. **Amortized reasoning.** Explain in your own words why appending `n` items to a Python list is O(n) total and not O(n²), then contrast it with calling `list.insert(0, x)` `n` times. What is the total complexity of the second case, and why?

## 02. Arrays and Strings

Lesson: [02-arrays-and-strings.md](02-arrays-and-strings.md)

1. **Two-sum check, the slow way first.** Write a function that returns `True` if any two numbers in a list add up to a target. Do it with nested loops, state its complexity, and note where the O(n²) comes from. (You will make this O(n) in lesson 03 — keep this version to compare.)

2. **Palindrome in place.** Write `is_palindrome(s)` that returns whether a string reads the same forwards and backwards, using two pointers from the ends and O(1) extra space — no slicing, no reversed copy. Test it on `"racecar"`, `"hello"`, and `""`.

3. **Fix the slow builder.** The function below is O(n²). Explain why, then rewrite it to be O(n) using `join`.

   ```python
   def repeat_upper(words):
       out = ""
       for w in words:
           out += w.upper() + " "
       return out.strip()
   ```

## 03. Hashing

Lesson: [03-hashing.md](03-hashing.md)

1. **First unique character.** Given a string, return the index of the first character that appears exactly once, or -1 if there is none. Use a `Counter` in one pass to count, then a second pass to find the first with count 1. State the complexity. Test on `"leetcode"` (expect 0) and `"aabb"` (expect -1).

2. **Contains-nearby-duplicate.** Given a list and an integer `k`, return `True` if there are two equal values whose indices differ by at most `k`. Use a set (or dict of latest index) so the whole thing stays O(n). *Hint: you only need to remember values within the last `k` positions.*

3. **Intersection of two lists.** Write a function returning the unique values present in both input lists. First write it with nested loops and state the complexity, then rewrite it using set intersection and compare. Which would you say in an interview, and why?

## 04. Two Pointers and Sliding Window

Lesson: [04-two-pointers-and-sliding-window.md](04-two-pointers-and-sliding-window.md)

1. **Reverse-check with two pointers.** Write `is_palindrome(s)` using converging pointers (revisit lesson 02 if needed), then extend it to `is_palindrome_alnum(s)` that ignores non-alphanumeric characters and case, so `"A man, a plan, a canal: Panama"` returns `True`. Keep it O(n) time, O(1) space.

2. **Smallest subarray ≥ target.** Given an array of positive integers and a target, return the length of the shortest contiguous subarray whose sum is at least the target (0 if none). Use a variable-size window that grows to reach the target, then shrinks to minimize. Test on `([2,3,1,2,4,3], 7)` (expect 2, from `[4,3]`).

3. **Longest substring with at most two distinct characters.** Given a string, return the length of the longest substring containing at most two distinct characters. Use a sliding window plus a dict counting characters currently inside; shrink from the left whenever a third distinct character appears. Test on `"eceba"` (expect 3, from `"ece"`).

## 05. Stacks, Queues, and Linked Lists

Lesson: [05-stacks-queues-linked-lists.md](05-stacks-queues-linked-lists.md)

1. **Min stack.** Design a stack that also returns its current minimum in O(1). *Hint: keep a second stack that tracks the minimum so far at each level.* Support `push`, `pop`, `top`, and `get_min`, all O(1).

2. **Merge two sorted linked lists.** Given two sorted linked lists, merge them into one sorted list by splicing nodes (no new values). Use a dummy head node to simplify the edge cases, and two pointers walking the inputs. What is the complexity?

3. **Daily temperatures.** Given a list of daily temperatures, return a list where each entry is how many days you must wait for a warmer temperature (0 if none comes). Solve it with a monotonic stack of indices in O(n). Test on `[73, 74, 75, 71, 69, 72, 76, 73]` (expect `[1, 1, 4, 2, 1, 1, 0, 0]`).

## 06. Trees and Graphs

Lesson: [06-trees-and-graphs.md](06-trees-and-graphs.md)

1. **Maximum depth of a binary tree.** Write a recursive function returning the height (number of nodes on the longest root-to-leaf path). *Hint: the depth of a node is 1 plus the max depth of its children — a post-order aggregation.* What is the time and space complexity?

2. **Number of islands.** Given a grid of `"1"` (land) and `"0"` (water), count the connected groups of land (4-directionally adjacent). Treat the grid as a graph and run DFS or BFS from each unvisited land cell, marking cells visited as you go. State the complexity in terms of rows and columns.

3. **Course schedule.** Given `numCourses` and a list of `[course, prerequisite]` pairs, return whether you can finish all courses (i.e., the dependency graph has no cycle). Build an adjacency list and run a topological sort; if it cannot order every course, there is a cycle. Test on `(2, [[1,0]])` (True) and `(2, [[1,0],[0,1]])` (False).

## 07. Recursion and Dynamic Programming

Lesson: [07-recursion-and-dynamic-programming.md](07-recursion-and-dynamic-programming.md)

1. **Climbing stairs.** You can climb 1 or 2 steps at a time; how many distinct ways to reach step `n`? Solve it three ways — naive recursion, `@lru_cache` memoization, and an O(1)-space bottom-up loop — and confirm all three agree for `n = 10` (expect 89). Notice it is Fibonacci in disguise.

2. **Coin change.** Given coin denominations and an amount, return the fewest coins that sum to the amount (-1 if impossible). Define `dp[a]` as the fewest coins for amount `a`, and build up from `dp[0] = 0`. Test on `([1, 2, 5], 11)` (expect 3, from 5+5+1). State the complexity.

3. **Longest common subsequence.** Given two strings, return the length of their longest common subsequence. Set up a 2-D table like edit distance: when characters match, extend the diagonal; otherwise take the max of dropping one character from either string. Test on `("abcde", "ace")` (expect 3).

## 08. Interview Strategy

Lesson: [08-interview-strategy.md](08-interview-strategy.md)

1. **Full UMPIRE dry run.** Take Two Sum (lesson 03) and write out each UMPIRE step explicitly as comments: the clarifying questions you'd ask, the pattern you match, the plan and its complexity, the code, your review notes, and a traced example. Practicing the narration until it is automatic is the point.

2. **K-th largest, two ways.** Return the K-th largest element in an unsorted list, first by sorting (state the complexity), then with a size-K min-heap using `heapq`. Explain when the heap wins. Test on `([3,2,1,5,6,4], 2)` (expect 5).

3. **Design a moving average.** Implement a class `MovingAverage(size)` with a method `next(val)` returning the mean of the last `size` values seen. Use a `deque` bounded to `size` so each call is O(1). This is the streaming pattern ML rounds favor — test it on a stream of `[1, 10, 3, 5]` with `size=3`.
