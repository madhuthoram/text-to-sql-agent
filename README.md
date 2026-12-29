# A text-to-SQL agent that says "I'm not sure"

**The problem.** A manager asks, "What were last month's sales in Delhi?" An AI writes a database query, the query runs, and a
number comes back. If the number is wrong, nobody notices: a wrong query looks exactly like a right one.

**What this does.** Two small language models on a laptop write the query, each on its own. The agent then estimates how likely the best
answer is to be right, and says "I am not sure" when the chance is too low.

**Result** on 497 benchmark questions about 11 databases, when one in five answers may be wrong:

| | First version, one model | Second version, two models |
|---|---|---|
| Questions it answers | 52% | **74%** |
| Wrong among the answers it gives | 20.5% | 20.0% |
| Its right answers that are lost | 31% | **16%** |
| Its wrong answers that never reach the user | **73%** | 49% |
| Right, if it must answer everything | 60.0% | **70.8%** |
| Says "not sure" when the database lacks a needed column | **87%** | 68% |

So it answers many more questions at the same error rate. The price: it is bolder, and a question that has no answer gets one more often.
One in five answers is still wrong: this is a filter, not a guarantee.

**Real answers** from a small made-up shop (`examples/make_shop.py`), which it had never seen:

| Question | What the agent does | Really |
|---|---|---|
| How many customers live in Pune? | "20", 92% sure | Right |
| What was the total value of paid orders in October 2026? *Hint: value = price \* quantity* | "577,473", 90% sure | Right |
| Which city had the highest sales value in November 2026? Count only paid orders. | "I am not sure (26%)". It found Chennai twice, once with the amount, and asks which columns you want. After one click: "Chennai" | Right, but too careful |
| What is the average delivery time in days? | "I am not sure (28%)". Shows three readings that disagree | The shop has no delivery dates |

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Describe | The tables, columns, notes and links become one text for the models | `t2s/db.py` |
| 2. Write | Qwen2.5-Coder-7B writes its best guess and 8 variations. Arctic-Text2SQL-R1-7B, trained for SQL, thinks first and writes its best guess and 2 variations | `t2s/llm.py`, `t2s/arctic.py` |
| 3. Repair | If a best guess fails, its model sees the error and may fix it, twice at most | `t2s/agent.py` |
| 4. Compare | All queries run. Queries that return the same rows count as one answer | `t2s/agent.py` |
| 5. Check itself | Each model sees its 4 most frequent answers with their results: "Does this answer the question? Yes or No" | `t2s/agent.py` |
| 6. Choose and decide | Every different answer gets one number between 0 and 1. The highest wins, and its number says how sure the agent is | `t2s/pick.py`, `t2s/confidence.py` |
| 7. Ask back | If it is not sure, it shows up to three readings and asks which one you mean. Your choice goes into the next try | `t2s/clarify.py`, `t2s/service.py` |

Step 6 is plain logistic regression over 12 signals, such as the votes, step 5, and whether both models gave the answer. Every weight can be
read. Both models are 4-bit and run on a Mac with 16 GB of memory, where they take turns (9 GB at the peak).
On an M2, a question takes about 33 seconds in the test, and 23 to 47 seconds in the shop above, where the models are also swapped.

**Queries from a model are not trusted.** They can only read: SQLite refuses everything else, and the file is opened read-only. They run
in a separate process, which is killed when a query takes too long and stops when a result gets too big.

## Is the test fair?

* **The confidence is always tested on a database it has never seen.** With 11 databases, that means 11 rounds: learn on 10, judge
  on the last one. The threshold is chosen the same way.
* **The second version was tested once.** Every idea was tried on 215 other questions. The choice was then written down in
  [`results/v2/PLAN.md`](results/v2/PLAN.md) with fingerprints of the code, before the 497 test questions were scored.
* **One thing may flatter the second version.** The makers of Arctic-Text2SQL-R1 used the benchmark's development questions, which contain
  my test questions, to choose their best model. They did not train on them.
* **The corrected answers are used.** [A study](https://arxiv.org/abs/2601.08778) found errors in 52.8% of the questions of this benchmark
  and published corrections. It matters: 17% of my answers are judged differently by the old answer key.
* **The ranges in brackets are honest.** They show what could happen with *other databases* (95%), not just other questions.

## Results in detail

**What did each part bring?**

| | Right | Average error | Knows when it is wrong | Answered when 20% may be wrong |
|---|---|---|---|---|
| First version | 60.0% (52.2 to 66.5) | 21.0% | 0.79 (0.75 to 0.84) | 52% |
| First model, new way of choosing | 62.8% (55.3 to 68.6) | 20.1% | 0.77 (0.73 to 0.80) | 56% |
| New model alone | 70.8% (64.1 to 75.7) | 18.6% | 0.70 (0.66 to 0.76) | 69% |
| **Both models** | **70.8%** (64.1 to 75.7) | **15.4%** | 0.76 (0.72 to 0.82) | **74%** |

"Average error" is the share of wrong answers, averaged over all levels of caution. "Knows when it is wrong" is the chance that a right answer
gets a higher confidence than a wrong one: 0.5 is guessing, 1.0 is perfect.

* **The new model brings the right answers, the pair brings the caution.** Alone, the new model is right just as often (352 of 497, by chance
  the same number). But it is worse at knowing when it is wrong. If both models gave the chosen answer, it is right in 78% of the cases,
  otherwise in 42%.
* **Against the first version,** the average error falls by 5.7 points (1.9 to 10.5), and it answers 22 points more questions (16 to 28).
* **It is not better at knowing when it is wrong than the first version** (0.76 against 0.79). It answers more because it is right more often.

Like the benchmark, "right" means the same set of rows. Numbers are compared to 9 digits.

**Choose how careful it should be:**

| "At most this share may be wrong" | Questions answered | Really wrong | Worst database |
|---|---|---|---|
| 30% | 100% | 29.2% (24.3 to 35.9) | 53% wrong |
| 20% | 74% | 20.0% (15.1 to 25.5) | 47% wrong |
| 10% | 23% | 11.2% (3.4 to 17.1) | 21% wrong |

The promise holds on average, **but not for every database**. On `california_schools`, a hard one, it is broken twice.

**When it is not sure, it shows up to three readings.** Of these 127 questions, the first reading is right in 44%, and one of the three in 65%.

**What if the question cannot be answered?** For 130 questions, a column that the answer needs was removed from the database, together with
the part of the hint that names it. At the 20% setting:

| It says "not sure" about | First version | Second version |
|---|---|---|
| 130 questions, the column is missing | **86.9%** (83.1 to 90.8) | 67.7% (59.6 to 78.4) |
| The same questions, the column is there | 53.8% (41.3 to 68.0) | **33.1%** (20.4 to 47.1) |
| Difference | 33 points | 35 points |

Both versions notice that something is missing, about equally well. The second one is bolder in both rows, so **it answers one in three questions
that have no answer**. With `--allow 0.1` it refuses 98% of them, but also 77% of the same questions when the column is there.

## What went wrong on the way

| What I believed first | What was true |
|---|---|
| "My confidence score reaches 0.85." | One signal, "the query found no rows", gave the answer away: in this benchmark a correct answer is never empty. In real life it often is. The signal is now left out. |
| "The impossible questions are impossible." | 13 of 143 could be answered another way (for example, spent = amount - remaining). They are listed with proof in `still_possible.json` and not counted. |
| "It refuses them well." | At first most hints *named* the missing column. The model asked for it, got an error, and refusing was easy. Those parts are now removed. |
| "The query runs, so the column exists." | SQLite reads an unknown `"name"` as plain text and returns nonsense. That is now an error. |
| "Two answers differ." | `a / b * 100` and `a * 100 / b` differ in the 16th digit. Numbers are now compared to 9 digits. |
| "The model must see correct links between tables." | Two links were wrong for one database. After the fix I asked its 51 questions again: 36 were right before, and 36 after. |
| "Showing the model how words are spelled in the database will help." | It did not. On the practice questions the share of right answers fell from 69.3% to 67.0%, so the idea was dropped. |
| "A time limit stops every query." | Not inside one function call on a huge text. That is why queries now run in a process that can be killed. |

## Limits

* **Two small models, one benchmark, 11 databases.** A larger model would probably be right more often. Whether its confidence would be better is not tested.
* **Not comparable with the public leaderboard,** which uses other questions and the old answer key.
* **Every question came with a hint** written by the benchmark's authors, such as what "excellent" means. Real users do not write such hints.
* **On your own database the thresholds are only a guide.** They were learned here, and one database here already breaks them.
* **Asking back is tried, not measured.** I checked it by hand on a few questions. If two readings differ in more than their columns, the small
  model words the question, and it can describe a reading wrongly. So the results and queries of the readings are always shown below it.

## Run it

You need a Mac with Apple Silicon, 16 GB of memory, [uv](https://docs.astral.sh/uv/), and about 7 GB of disk (first model only) or 26 GB while the second model is built.

```bash
uv sync                                  # Python packages
uv run pytest                            # all tests, without the model (two are skipped if the benchmark is not there)
uv run python tests/mutants.py           # plants 92 bugs, one at a time; the tests must notice each one
```

Build the second model once (downloads about 15 GB, keeps 4 GB). Without it, `ask.py` works with the first model alone:

```bash
uv run python -m mlx_lm convert --hf-path Snowflake/Arctic-Text2SQL-R1-7B --mlx-path data/models/arctic-4bit -q
```

Ask a question about this shop, or about your own SQLite file. The first run downloads the first model (about 4 GB):

```bash
uv run python examples/make_shop.py shop.sqlite
uv run python ask.py shop.sqlite "How many customers live in Pune?"
uv run python ask.py shop.sqlite "..." --hint "only paid orders count as sales" --allow 0.1
uv run python web.py shop.sqlite         # the same as a web page, on this computer only: http://127.0.0.1:8765
```

Repeat the experiment. The scores can be recomputed from the saved answers in about a minute and a half; asking everything again takes several hours:

```bash
uv run python evaluate_v2.py results/answers.jsonl results/v2                               # second version against the first
uv run python evaluate.py results/answers.jsonl results/hidden.jsonl results/control.jsonl  # first version
uv run python compare.py results/v2/practice/coder.jsonl results/v2/practice/arctic.jsonl   # practice questions

mkdir -p data/bird_dev data/corrected
curl -L -o data/bird_dev/dev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip      # 346 MB
unzip -q data/bird_dev/dev.zip -d data/bird_dev
unzip -q data/bird_dev/dev_20240627/dev_databases.zip -d data/bird_dev/dev_20240627
git clone https://github.com/uiuc-kang-lab/text_to_sql_benchmarks data/corrected/repo
mkdir -p results/new
uv run python run.py --checks 4 --out results/new/coder.jsonl                               # stop and restart at any time
uv run python run.py --checks 4 --model arctic --samples 2 --out results/new/arctic.jsonl
```

| File | What is in it |
|---|---|
| `results/v2/report.txt`, `summary.json` | The numbers of the second version |
| `results/v2/PLAN.md` | The rules, the practice results and the choice, written before the final test |
| `results/v2/coder.jsonl`, `arctic.jsonl`, `practice/` | All queries, signals and verdicts of the two models |
| `results/v2/*_hidden.jsonl`, `*_control.jsonl` | The same with a column missing, and with only the hint shortened |
| `results/report.txt`, `summary.json` | The numbers of the first version |
| `results/answers.jsonl` | The first version's queries, signals and verdicts for the 498 questions |
| `results/hidden.jsonl`, `control.jsonl` | The first version with a column missing, and with only the hint shortened |

**Data licence.** Questions, hints and databases come from [BIRD](https://bird-bench.github.io/), the corrections from
[Jin and others](https://github.com/uiuc-kang-lab/text_to_sql_benchmarks); both are CC BY-SA 4.0. The databases are not included here. The saved
hints and official-answer comparisons in `results/` are adapted from them and stay under the same licence.
