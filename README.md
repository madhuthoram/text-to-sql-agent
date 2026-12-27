# A text-to-SQL agent that says "I'm not sure"

**The problem.** A manager asks, "What were last month's sales in Delhi?" An AI writes a database query, the query runs, and a
number comes back. If the number is wrong, nobody notices: a wrong query looks exactly like a right one.

**What this does.** A small language model on a laptop writes the query. The agent then estimates how likely its answer is to be
right, and says "I am not sure" when the chance is too low.

**Result** on 497 benchmark questions about 11 databases:

| | Answers everything | May say "not sure" |
|---|---|---|
| Questions answered | 100% | 52% |
| Wrong among the answers it gives | 40.0% | **20.5%** |
| Its wrong answers that never reach the user | 0% | **73%** |
| Its right answers that are lost | 0% | 31% |

So it halves the errors, and pays for that with half of the answers. One in five answers is still wrong: this is a filter,
not a guarantee.

**Three real answers** from a small made-up shop (`examples/make_shop.py`), which it had never seen:

| Question | What the agent does | Really |
|---|---|---|
| How many customers live in Pune? | "20", 90% sure | Right |
| Which city had the highest sales value in November 2026? Count only paid orders. | "I am not sure (64%)". Shows Chennai and its query, to be checked | Right, but too careful |
| What is the average delivery time in days? | "I am not sure (14%)". Shows two readings that disagree | The shop has no delivery dates |

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Describe | The tables, columns, notes and links become one text for the model | `t2s/db.py` |
| 2. Write | The model writes its best guess and 8 random variations | `t2s/llm.py` |
| 3. Repair | If the best guess fails, the model sees the error and may fix it, twice at most | `t2s/agent.py` |
| 4. Vote | All queries run. The answer that most of them agree on wins | `t2s/agent.py` |
| 5. Check itself | The model sees the query and its result: "Does this answer the question? Yes or No" | `t2s/agent.py` |
| 6. Decide | Eight signals, such as agreement and step 5, become one number between 0 and 1 | `t2s/confidence.py` |

Step 6 is plain logistic regression, about 40 lines, so every weight can be read. The model is Qwen2.5-Coder-7B (4-bit), which runs
on a Mac with 16 GB of memory. A question takes about 12 seconds.

**Queries from a model are not trusted.** They can only read: SQLite refuses everything else, and the file is opened read-only. They run
in a separate process, which is killed when a query takes too long and stops when a result gets too big.

## Is the test fair?

* **The confidence is always tested on a database it has never seen.** With 11 databases, that means 11 rounds: learn on 10, judge
  on the last one. The threshold is chosen the same way.
* **The corrected answers are used.** [A study](https://arxiv.org/abs/2601.08778) found errors in 52.8% of the questions of this benchmark
  and published corrections. It matters: 17% of my answers are judged differently by the old answer key.
* **The ranges in brackets are honest.** They show what could happen with *other databases* (95%), not just other questions.

## Results in detail

**How often is it right?**

| | Right |
|---|---|
| One answer | 54.3% (45.8 to 62.0) |
| + repair after an error | 57.3% (49.2 to 64.7) |
| + vote | **60.0%** (52.2 to 66.5) |
| Same, if repeated rows must also be repeated equally often | 53.9% (46.0 to 61.0) |
| Same, with the old answer key | 56.3% (48.5 to 65.0) |

Like the benchmark, "right" means the same set of rows. Numbers are compared to 9 digits; the benchmark's own rule, every digit equal,
gives 59.8%.

**Does it know when it is wrong?** The score below is the chance that a right answer gets a higher confidence than a wrong one: 0.5 is
guessing, 1.0 is perfect.

| Signal | Score |
|---|---|
| All signals together | **0.79** (0.75 to 0.84) |
| Asking the model "is this right?" | 0.77 (0.73 to 0.81) |
| How many of the 9 tries agree | 0.74 (0.70 to 0.78) |
| The model's own word probabilities | 0.64 (0.59 to 0.68) |

**The combination is not proven better than simply asking the model.** The difference is 0.02, and its range (-0.03 to 0.07) includes zero.

**Choose how careful it should be:**

| "At most this share may be wrong" | Questions answered | Really wrong | Worst database |
|---|---|---|---|
| 30% | 79% | 30.2% (25.3 to 36.0) | 62% wrong |
| 20% | 52% | 20.5% (15.2 to 25.7) | 40% wrong |
| 10% | 7% | 5.9% (0.0 to 12.8) | 10% wrong |

The promise holds on average, **but not for every database**. On `california_schools`, a hard one, it is broken twice.

**What if the question cannot be answered?** For 130 questions, a column that the answer needs was removed from the database, together with
the part of the hint that names it. At the 20% setting:

| Same 130 questions | Says "not sure" |
|---|---|
| The column is missing | **86.9%** (83.1 to 90.8) |
| The column is there | 53.8% (41.3 to 68.0) |

It notices that something is missing. But it is also unsure about many questions that it could answer.

## What went wrong on the way

| What I believed first | What was true |
|---|---|
| "My confidence score reaches 0.85." | One signal, "the query found no rows", gave the answer away: in this benchmark a correct answer is never empty. In real life it often is. The signal is now left out. |
| "The impossible questions are impossible." | 13 of 143 could be answered another way (for example, spent = amount - remaining). They are listed with proof in `still_possible.json` and not counted. |
| "It refuses them well." | At first most hints *named* the missing column. The model asked for it, got an error, and refusing was easy. Those parts are now removed. |
| "The query runs, so the column exists." | SQLite reads an unknown `"name"` as plain text and returns nonsense. That is now an error. |
| "Two answers differ." | `a / b * 100` and `a * 100 / b` differ in the 16th digit. Numbers are now compared to 9 digits. |
| "The model must see correct links between tables." | Two links were wrong for one database. After the fix I asked its 51 questions again: 36 were right before, and 36 after. |
| "A time limit stops every query." | Not inside one function call on a huge text. That is why queries now run in a process that can be killed. |

## Limits

* **One small model, one benchmark, 11 databases.** A larger model would be right more often. Whether its confidence would be better is not tested.
* **Not comparable with the public leaderboard,** which uses other questions and the old answer key.
* **Every question came with a hint** written by the benchmark's authors, such as what "excellent" means. Real users do not write such hints.
* **On your own database the thresholds are only a guide.** They were learned here, and one database here already breaks them.
* **It cannot ask back.** It shows the readings it was torn between, but does not hold a conversation.

## Run it

You need a Mac with Apple Silicon, 16 GB of memory, [uv](https://docs.astral.sh/uv/), and about 7 GB of disk.

```bash
uv sync                                  # Python packages
uv run pytest                            # all tests, without the model (one is skipped if the benchmark is not there)
uv run python tests/mutants.py           # plants 54 bugs, one at a time; the tests must notice each one
```

Ask a question about this shop, or about your own SQLite file. The first run downloads the model (about 4 GB):

```bash
uv run python examples/make_shop.py shop.sqlite
uv run python ask.py shop.sqlite "How many customers live in Pune?"
uv run python ask.py shop.sqlite "..." --hint "only paid orders count as sales" --allow 0.1
```

Repeat the experiment. The scores can be recomputed from the saved answers in a few seconds; asking everything again takes several hours:

```bash
uv run python evaluate.py results/answers.jsonl results/hidden.jsonl results/control.jsonl

mkdir -p data/bird_dev data/corrected
curl -L -o data/bird_dev/dev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip      # 346 MB
unzip -q data/bird_dev/dev.zip -d data/bird_dev
unzip -q data/bird_dev/dev_20240627/dev_databases.zip -d data/bird_dev/dev_20240627
git clone https://github.com/uiuc-kang-lab/text_to_sql_benchmarks data/corrected/repo
uv run python run.py --out results/new.jsonl                                  # stop and restart at any time
```

| File | What is in it |
|---|---|
| `results/report.txt`, `summary.json` | Every number in this README |
| `results/answers.jsonl` | All queries, signals and verdicts for the 498 questions |
| `results/hidden.jsonl`, `control.jsonl` | The same with a column missing, and with only the hint shortened |

**Data licence.** Questions, hints and databases come from [BIRD](https://bird-bench.github.io/), the corrections from
[Jin and others](https://github.com/uiuc-kang-lab/text_to_sql_benchmarks); both are CC BY-SA 4.0. The databases are not included here. The saved
hints and official-answer comparisons in `results/` are adapted from them and stay under the same licence.
