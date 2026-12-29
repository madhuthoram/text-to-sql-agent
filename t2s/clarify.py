"""When the agent is torn between two readings of a question, ask the person which one is meant."""

import re

from .agent import preview

ASK = """Two analysts read this question differently.

Question: {question}{hint}

Reading A:
```sql
{a}
```
It returned:
{rows_a}

Reading B:
```sql
{b}
```
It returned:
{rows_b}

Write ONE short question to the person who asked, in everyday words and without any SQL, so that the answer shows which reading is meant. \
Then name both readings in at most ten words each. Reply exactly like this:
QUESTION: ...
A: ...
B: ..."""


def ask_back(llm, question, hint, first, second):
    """dict(question, a, b) or None if the model's reply cannot be used. `first` and `second` are entries of Answer.groups."""
    prompt = ASK.format(question=question, hint=f"\nHint: {hint}" if hint else "", a=first["sql"], b=second["sql"],
                        rows_a=preview(first["rows"], 3), rows_b=preview(second["rows"], 3))
    head = "<|im_start|>system\nYou help people to say exactly what they want to know.<|im_end|>\n<|im_start|>user\n"
    text = llm.write(head, f"{prompt}<|im_end|>\n<|im_start|>assistant\n", max_tokens=160)[0][0]
    return read(text)


def read(text):
    found = {k: re.search(rf"^\W*{k}\W*[:：]\s*(.+)$", text, re.M | re.I) for k in ("QUESTION", "A", "B")}
    if not all(found.values()):
        return None
    q, a, b = (found[k].group(1).strip().strip("*").strip()[:200] for k in ("QUESTION", "A", "B"))
    return None if a.lower() == b.lower() or "select " in q.lower() else dict(question=q, a=a, b=b)


def is_part_of(small, big):
    """True if the result `small` is `big` with some columns left out."""
    if not small or len(small) != len(big) or not 0 < len(small[0]) < len(big[0]):
        return False
    there = list(zip(*big))
    return all(column in there for column in zip(*small))


def only_the_columns_differ(first, second):
    """Both readings found the same thing, but one shows more columns. No model is needed to say that.

    `first` and `second` have "rows" and "columns". None if the results really differ."""
    if not (is_part_of(first["rows"], second["rows"]) or is_part_of(second["rows"], first["rows"])) or not (first["columns"] and second["columns"]):
        return None
    names = [", ".join(x["columns"])[:200] for x in (first, second)]
    return dict(question="Both readings found the same, but one shows more. Which columns do you want?", a=names[0], b=names[1])


def with_choice(hint, asked, choice):
    """The hint for the second try, after the person has chosen "a" or "b"."""
    return "; ".join(filter(None, [hint.strip().rstrip(";"), f"{asked['question']} Answer: {asked[choice]}"]))
