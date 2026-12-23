#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Prompts for the task-level, matched-quality benchmark (deterministic, seed 11).

usage: make_tasks.py OUT_DIR

Writes one JSONL per family; each line: id, prompt, max_tokens, stop, and what scoring needs.
  retrieval.jsonl  long-context lookup: ~N key/value lines, ask for one value (exact match)
  code.jsonl       short Python functions checked by unit tests (run by score_bench.py)
  tool.jsonl       80 of the tool-call tasks from tools/tasks, as plain prompts (gold call match)
"""
import json, os, random, sys

R = random.Random(11)
HERE = os.path.dirname(os.path.abspath(__file__))


def retrieval(n_tasks=24):
    out = []
    for i in range(n_tasks):
        lines = 80 if i % 2 else 40  # about 1,000 and 2,000 tokens
        keys = R.sample(range(10000, 99999), lines)
        vals = [R.randint(100000, 999999) for _ in keys]
        k = R.randrange(lines)
        body = "\n".join(f"Record {a}: access code {b}." for a, b in zip(keys, vals))
        prompt = (f"Below is a list of records.\n\n{body}\n\n"
                  f"Question: What is the access code of record {keys[k]}?\nAnswer: The access code is")
        out.append({"id": f"retrieval-{i}", "prompt": prompt, "max_tokens": 8, "stop": "\n",
                    "answer": str(vals[k]), "lines": lines, "position": k / lines})
    return out


CODE = [
    ("add_one", "Return the list with 1 added to every element.", "def add_one(xs):",
     ["add_one([1,2,3]) == [2,3,4]", "add_one([]) == []"]),
    ("is_even", "Return True if n is even.", "def is_even(n):", ["is_even(4)", "not is_even(7)"]),
    ("reverse", "Return the string reversed.", "def reverse(s):", ["reverse('abc') == 'cba'", "reverse('') == ''"]),
    ("max_of", "Return the largest number in a non-empty list.", "def max_of(xs):",
     ["max_of([3,9,2]) == 9", "max_of([-5]) == -5"]),
    ("count_vowels", "Count the vowels (a, e, i, o, u) in a lowercase string.", "def count_vowels(s):",
     ["count_vowels('banana') == 3", "count_vowels('xyz') == 0"]),
    ("factorial", "Return n factorial for n >= 0.", "def factorial(n):", ["factorial(0) == 1", "factorial(5) == 120"]),
    ("fib", "Return the n-th Fibonacci number with fib(0) = 0 and fib(1) = 1.", "def fib(n):",
     ["fib(0) == 0", "fib(1) == 1", "fib(10) == 55"]),
    ("is_palindrome", "Return True if the string reads the same backwards.", "def is_palindrome(s):",
     ["is_palindrome('level')", "not is_palindrome('abc')"]),
    ("sum_squares", "Return the sum of the squares of a list of numbers.", "def sum_squares(xs):",
     ["sum_squares([1,2,3]) == 14", "sum_squares([]) == 0"]),
    ("unique", "Return the distinct elements in order of first appearance.", "def unique(xs):",
     ["unique([1,2,1,3,2]) == [1,2,3]"]),
    ("celsius", "Convert Fahrenheit to Celsius.", "def celsius(f):",
     ["abs(celsius(212) - 100) < 1e-9", "abs(celsius(32)) < 1e-9"]),
    ("word_count", "Return the number of words in a sentence separated by spaces.", "def word_count(s):",
     ["word_count('a b c') == 3", "word_count('one') == 1"]),
    ("clamp", "Clamp x to the range [lo, hi].", "def clamp(x, lo, hi):",
     ["clamp(5, 0, 3) == 3", "clamp(-1, 0, 3) == 0", "clamp(2, 0, 3) == 2"]),
    ("first_upper", "Return the string with its first letter in upper case.", "def first_upper(s):",
     ["first_upper('hello') == 'Hello'"]),
    ("evens", "Return only the even numbers of a list, in order.", "def evens(xs):",
     ["evens([1,2,3,4]) == [2,4]", "evens([1,3]) == []"]),
    ("gcd", "Return the greatest common divisor of two positive integers.", "def gcd(a, b):",
     ["gcd(12, 18) == 6", "gcd(7, 5) == 1"]),
    ("flatten", "Flatten a list of lists by one level.", "def flatten(xss):",
     ["flatten([[1,2],[3],[]]) == [1,2,3]"]),
    ("digits_sum", "Return the sum of the decimal digits of a non-negative integer.", "def digits_sum(n):",
     ["digits_sum(1234) == 10", "digits_sum(0) == 0"]),
    ("count_char", "Count how many times character c occurs in s.", "def count_char(s, c):",
     ["count_char('banana', 'a') == 3", "count_char('', 'a') == 0"]),
    ("mean", "Return the arithmetic mean of a non-empty list.", "def mean(xs):", ["mean([1,2,3,4]) == 2.5"]),
    ("is_prime", "Return True if n is a prime number.", "def is_prime(n):",
     ["is_prime(7)", "not is_prime(9)", "not is_prime(1)", "is_prime(2)"]),
    ("swap_case", "Swap upper and lower case letters.", "def swap_case(s):", ["swap_case('aB') == 'Ab'"]),
    ("last", "Return the last element of a non-empty list.", "def last(xs):", ["last([1,2,3]) == 3"]),
    ("repeat", "Return the string s repeated n times.", "def repeat(s, n):", ["repeat('ab', 3) == 'ababab'"]),
    ("min_index", "Return the index of the smallest element (the first one on ties).", "def min_index(xs):",
     ["min_index([3,1,2,1]) == 1"]),
    ("to_binary", "Return the binary representation of a non-negative integer as a string without prefix.",
     "def to_binary(n):", ["to_binary(5) == '101'", "to_binary(0) == '0'"]),
    ("capitalize_words", "Capitalize the first letter of every word.", "def capitalize_words(s):",
     ["capitalize_words('hello big world') == 'Hello Big World'"]),
    ("dedupe_sorted", "Return the sorted distinct values of a list.", "def dedupe_sorted(xs):",
     ["dedupe_sorted([3,1,3,2]) == [1,2,3]"]),
    ("product", "Return the product of a list of numbers (1 for an empty list).", "def product(xs):",
     ["product([2,3,4]) == 24", "product([]) == 1"]),
    ("starts_with_vowel", "Return True if the word starts with a vowel.", "def starts_with_vowel(w):",
     ["starts_with_vowel('apple')", "not starts_with_vowel('pear')"]),
]

CODE_SHOT = '''# Python functions, each with a docstring and a working body.

def square(x):
    """Return x squared."""
    return x * x


def total_length(words):
    """Return the total number of characters in a list of words."""
    return sum(len(w) for w in words)


'''


def code():
    out = []
    for name, doc, sig, tests in CODE:
        prompt = CODE_SHOT + f'{sig}\n    """{doc}"""\n'
        out.append({"id": f"code-{name}", "prompt": prompt, "max_tokens": 96, "stop": "\n\n\n",
                    "signature": sig, "doc": doc, "tests": tests})
    return out


def tool():
    shot = open(os.path.join(HERE, "..", "tasks", "tool_prompt.txt")).read()
    out = []
    # every other task (80): the 160 are measured in full by `tidal tasks`
    for l in list(open(os.path.join(HERE, "..", "tasks", "tool_calls.jsonl")))[::2]:
        t = json.loads(l)
        out.append({"id": t["id"], "prompt": shot + f"Request: {t['request']}\nCall:", "max_tokens": 64,
                    "stop": "\n", "request": t["request"], "gold": t["gold"]})
    return out


def main():
    d = sys.argv[1]
    os.makedirs(d, exist_ok=True)
    for name, rows in (("retrieval", retrieval()), ("code", code()), ("tool", tool())):
        with open(os.path.join(d, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
