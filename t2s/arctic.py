"""How to talk to Arctic-Text2SQL-R1-7B. It thinks first, then answers.

The prompt is the one from its paper (arXiv 2505.20315, figure C.1). The tables are written as CREATE TABLE with notes, the
way its training data did it."""

import re

from .agent import extract_sql
from .db import _columns, _descriptions, connect, quote

MODEL = "data/models/arctic-4bit"
FULL = "Snowflake/Arctic-Text2SQL-R1-7B", "2d73facaf7e15831d0b918d219e0d565f113f592"  # the original and its exact version
SYSTEM = ("You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to "
          "understand the schema and generate a valid SQL query to answer the question.")
RULES = """Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.

Output Format:
Please provide a detailed chain-of-thought reasoning process and include your thought process within `<think>` tags. Your final answer should be enclosed within `<answer>` tags.

Ensure that your SQL query follows the correct syntax and is formatted as follows:

```sql
-- Your SQL query here
```

Example format:
<think> Step-by-step reasoning, including self-reflection and corrections if necessary. [Limited by 4K tokens] </think>
<answer> Summary of the thought process leading to the final SQL query. [Limited by 1K tokens]

```sql
Correct SQL query here
```
</answer>"""
START = "Let me solve this step by step.\n<think>"


class Thinking:
    longest = 1600
    marker = "<answer>"  # what comes before it is thinking

    @staticmethod
    def prefix(schema):
        return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nDatabase Engine:\nSQLite\n\nDatabase Schema:\n{schema}\n"
                "This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant "
                "relationships or constraints.\n\n")

    @staticmethod
    def ask(question, hint="", values=""):
        before = "".join(part.strip() + "\n" for part in (hint, values) if part.strip())
        return f"Question:\n{before}{question}\n\n{RULES}<|im_end|>\n<|im_start|>assistant\n{START}"

    @staticmethod
    def read(text):
        """The last query of the answer. Queries inside the thinking are only drafts."""
        answer = text.rpartition("<answer>")[2] if "<answer>" in text else text.rpartition("</think>")[2]
        blocks = re.findall(r"```(?:sqlite|sql)?\s*.*?(?:```|$)", answer, re.S | re.I)
        return extract_sql(blocks[-1]) if blocks else extract_sql(answer)

    @staticmethod
    def fix(prompt, sql, error):
        return (f"{prompt}\n</think>\n<answer>\n```sql\n{sql}\n```\n</answer><|im_end|>\n<|im_start|>user\n"
                f"SQLite says: {error}\nFix the query.<|im_end|>\n<|im_start|>assistant\n{START}")


def tables(path, notes_folder=None, hidden=None, examples=2):
    """All tables as CREATE TABLE, with notes and a few stored values."""
    conn, out = connect(path), []
    names = [t for t, in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    for table in names:
        columns, notes, lines = _columns(conn, table), _descriptions(notes_folder, table), []
        for column, kind, _ in columns:
            if hidden and (table, column) == tuple(hidden):
                continue
            values = [v for v, in conn.execute(
                f"SELECT DISTINCT {quote(column)} FROM (SELECT {quote(column)} FROM {quote(table)} LIMIT 2000)"
                f" WHERE {quote(column)} IS NOT NULL LIMIT {examples}")]
            values = [v for v in values if len(str(v)) <= 40 and not isinstance(v, bytes)]
            about = ", ".join(filter(None, [notes.get(column.lower(), ""), f"example: {values}" if values else ""]))
            lines.append((f"    {quote(column)} {kind.lower()}".rstrip(), about))
        if not lines:
            continue
        keys = [c for c, _, key in sorted(columns, key=lambda x: x[2]) if key and not (hidden and (table, c) == tuple(hidden))]
        if keys:
            lines.append((f"    PRIMARY KEY ({', '.join(map(quote, keys))})", ""))
        for _, place, other, here, there, *_ in conn.execute(f"PRAGMA foreign_key_list({quote(table)})"):
            if there is None:
                there = {key: name for name, _, key in _columns(conn, other)}.get(place + 1)
            if there:
                lines.append((f"    FOREIGN KEY ({quote(here)}) REFERENCES {quote(other)} ({quote(there)})", ""))
        body = "\n".join(text + ("," if i < len(lines) - 1 else "") + (f" -- {about}" if about else "") for i, (text, about) in enumerate(lines))
        out.append(f"CREATE TABLE {quote(table)} (\n{body}\n);\n")
    conn.close()
    return "\n".join(out)
