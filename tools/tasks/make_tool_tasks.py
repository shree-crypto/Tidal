#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Writes the mock tool-call tasks for `tidal tasks` (deterministic, seed 7).

Each task is a natural-language request and the gold tool call. Half the requests carry a
distractor (a second number or name that is not the answer), and some need one step of
arithmetic (split a bill, hours to minutes), so a model can be wrong in ways that the
independent checks in `tidal tasks` catch (a hallucinated value) and in ways they cannot
(the wrong one of two values in the request)."""
import json, random, sys

R = random.Random(7)
NAMES = ["Priya", "Sam", "Arjun", "Mei", "Tenzing", "Lara", "Omar", "Nima", "Rosa", "Kofi"]
PLACES = ["Luigi's", "Blue Lotus", "Hill Cafe", "Momo House", "The Grill", "Sakura", "Casa Rio"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CUR = {"dollars": "USD", "euros": "EUR", "rupees": "INR", "pounds": "GBP", "yen": "JPY"}
NOTES = ["dinner", "rent", "tickets", "groceries", "the cab", "lunch"]
TODO = ["call mom", "water the plants", "take the medicine", "submit the report", "check the oven"]


def hhmm(h, m):
    return f"{h:02d}:{m:02d}"


def spoken(h, m):
    ap = "am" if h < 12 else "pm"
    h12 = h % 12 or 12
    return f"{h12}{':%02d' % m if m else ''} {ap}"


def book(i):
    n, p, d = R.randint(2, 9), R.choice(PLACES), R.choice(DAYS)
    h, m = R.choice([12, 13, 18, 19, 20, 21]), R.choice([0, 0, 15, 30, 45])
    t = spoken(h, m) if R.random() < 0.6 else hhmm(h, m)
    if i % 2:
        k = R.choice([x for x in range(2, 10) if x != n])
        req = f"Last time we were {k}, but this time book a table for {n} at {p} on {d} at {t}."
    else:
        req = f"Book a table for {n} at {p} on {d} at {t}."
    return req, {"tool": "book_table", "party_size": n, "restaurant": p, "day": d, "time": hhmm(h, m)}


def send(i):
    who, note = R.choice(NAMES), R.choice(NOTES)
    if i % 3 == 2:
        k = R.choice([2, 3, 4, 5])
        each = R.randint(8, 60)
        req = f"Split the ${each * k} {note} bill evenly between {k} of us and send {who} one share."
        amt = each
    elif i % 2:
        amt, old = R.randint(5, 400), R.randint(5, 400)
        other = R.choice([x for x in NAMES if x != who])
        req = f"{other} already got ${old}. Send ${amt} to {who} for {note}."
    else:
        amt = R.randint(5, 400)
        req = f"Send ${amt} to {who} for {note}."
    return req, {"tool": "send_money", "amount": amt, "to": who, "note": note}


def remind(i):
    what = R.choice(TODO)
    if i % 2:
        h = R.randint(1, 6)
        req, mins = f"Remind me to {what} in {h} hours.", 60 * h
    else:
        mins = R.choice([5, 10, 15, 20, 25, 30, 40, 45, 50])
        req = f"Remind me to {what} in {mins} minutes."
    return req, {"tool": "set_reminder", "minutes": mins, "text": what}


def convert(i):
    a, b = R.sample(list(CUR), 2)
    amt = R.randint(2, 900)
    if i % 2:
        k = R.randint(2, 900)
        req = f"I had {k} {a} yesterday. How much is {amt} {a} in {b}?"
    else:
        req = f"How much is {amt} {a} in {b}?"
    return req, {"tool": "convert", "amount": amt, "from": CUR[a], "to": CUR[b]}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    out = []
    for f in (book, send, remind, convert):
        for i in range(n):
            req, gold = f(i)
            out.append({"id": f"{gold['tool']}-{i}", "family": "tool", "request": req, "gold": gold})
    for t in out:
        print(json.dumps(t))


if __name__ == "__main__":
    main()
