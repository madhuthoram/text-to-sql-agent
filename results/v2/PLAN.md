# Plan for the second version, written on 28 December 2026 before any experiment

**Starting point.** The agent is right on 60.0% of 497 benchmark questions. When 20% of its answers may be wrong, it answers 52%.

**What the saved answers show.** In 71% of the questions at least one of the 9 tries was right, so 11 points are lost by the vote. Of the
wrong queries, 62% use another filter value than the official query and 40% other tables.

**Question.** Can it answer clearly more questions without being wrong more often?

## Rules

| | Fixed now |
|---|---|
| Questions for all experiments | 215 of the 1,034 questions of the BIRD dev set that are not in the test and not near copies of a test question. Same mix as the test: 30% simple, 50% moderate, 20% challenging. Drawn at random with a fixed seed |
| Their answer key | The original one. It has many mistakes, so numbers on these questions are lower and only comparisons count |
| What counts | The average share of wrong answers over all levels of caution (`area` in `t2s/metrics.py`). It improves when the agent is right more often, and also when it knows better when it is wrong |
| An idea is kept if | this number falls by at least 1 point, and the share of right answers does not fall |
| Final test | The 497 test questions, once, after the choice is written below. Same corrected key and same evaluation as before |
| Main result | Share of questions answered when 20% of the answers may be wrong, and how many were really wrong |
| Then | The test with a missing column is repeated with the new agent |
| Publishing | The result is published either way |

## Ideas

| Name | What |
|---|---|
| values | Look up words of the question in the database and show the model the stored spelling |
| model | Arctic-Text2SQL-R1-7B instead of Qwen2.5-Coder-7B: same size, trained for SQL. It thinks before it answers |
| pick | Choose among the different answers with votes and the self-check together, not with votes alone |
| two | Both models answer. Agreement of two different models is a new signal |

**What is already known.** The test questions were used once before, for the first version. The error analysis above looked at the answers to
them. No idea is chosen by its result on them.

**A known risk.** The makers of Arctic-Text2SQL-R1 used the whole BIRD dev set, which contains our test questions, to choose their
model. They did not train on it. Its result here may still be a little too good, and the README will say so.

## Notes during the practice runs

- 28 December 2026, 13:50. All 215 practice questions are answered by both models (without stored values). Average error: first version 19.3%,
  new model alone 15.6%, both models together 14.2%. Right answers: 57.2%, 67.4%, 68.8%.
- With both models together, the new model needs only 2 extra tries instead of 8 (average error 14.4% instead of 14.5% when fewer tries are
  simulated from the saved ones). So `values` is tested with 2 extra tries of the new model, and the final test uses 2 as well.
- 28 December 2026, 16:03. `values`, compared with equal numbers of tries, in a team of both models:

  | Stored values shown to | Right | Average error | Change of the average error (95% range) |
  |---|---|---|---|
  | nobody | 69.3% | 13.9% | |
  | the new model | 67.0% | 13.3% | -0.6 (-3.1 to +2.0) |
  | the first model | 67.0% | 13.9% | 0.0 (-3.6 to +3.8) |
  | both | 67.0% | 16.1% | +2.2 (-2.3 to +6.7) |

  No variant gains 1 point, and the share of right answers falls. The idea is dropped.

## The choice, frozen on 28 December 2026, 16:04, before the final test

| | |
|---|---|
| Models | Both: Qwen2.5-Coder-7B with its best guess and 8 more tries, Arctic-Text2SQL-R1-7B with its best guess and 2 more tries. Both 4-bit |
| Stored values | No |
| Self-check | Each model looks again at its 4 most frequent answers |
| Choosing | Logistic regression over the inputs `TWO` in `t2s/pick.py`, nothing tuned |
| Practice result | 69.3% right and 13.9% average error. The first version: 57.2% and 19.3% |

**How the final test is judged.** As for the first version: 11 rounds, and in each one the picker and the threshold are learned on 10 databases
and judged on the last one. The first version is judged from its own saved answers to the same 497 questions, so nothing is changed in its
favour or against it. The difference between the two is given with a range over databases.

**Three numbers are reported whatever they are:** the share answered at 20% allowed wrong, how many of these were really wrong, and the share
of right answers when everything is answered. The two models alone are reported too.

Fingerprints of the code (sha256, first 12 characters): agent.py 463f87f1b910, llm.py cabcb2a8dbe2, arctic.py 68beb6e5adb2, pick.py 6028fe663d0d,
confidence.py 8f747e7d6def, db.py c22e5e591772, run.py 2ba5ba222028.
- 28 December 2026, 16:07. The scoring script `evaluate_v2.py` (130bc3363167) is written and tried on the practice answers while the final test runs.
  No test answer has been scored yet. Given the first version's saved answers, it gives the first version's published numbers.

## The result, 28 December 2026, 21:23. Scored once, after both models had finished

The seven files above still had the same fingerprints. All 497 questions counted. Full output: `report.txt`.

| | First version | Second version |
|---|---|---|
| Questions answered when 20% may be wrong | 52.1% | **74.4%** (+22.3 points, range 16.2 to 28.3) |
| Really wrong among these | 20.5% | 20.0% (range 15.1 to 25.5) |
| Right when everything is answered | 60.0% | **70.8%** (+10.9 points, range 6.6 to 15.1) |
| Average error | 21.0% | 15.4% (-5.7 points, range -10.5 to -1.9) |

**Looked at afterwards, not planned:**

- The new model alone is right on exactly as many questions as both together: 352 of 497. This is chance, not a mistake: on 7 questions only
  the new model alone is right, on 7 others only the pair.
- So the gain in right answers comes from the new model. The first model still helps to know when an answer is wrong: with it, the average
  error is 3.3 points lower (range 0.7 to 6.7). If both models gave the chosen answer, it is right in 78% of the cases, otherwise in 42%.
- Against the first version, 78 questions are won and 24 are lost.

## The test with a missing column, 29 December 2026, 17:18. Scored once, same script and fingerprints

130 questions, asked with the needed column removed and with the column there. Share of "not sure":

| Setting | Missing, first version | Missing, second version | There, first version | There, second version |
|---|---|---|---|---|
| 30% | 62.3% | 2.3% | 26.2% | 0.0% |
| 20% | 86.9% | 67.7% | 53.8% | 33.1% |
| 10% | 100.0% | 98.5% | 94.6% | 76.9% |

The second version is not better at noticing a missing column. At the 20% setting it is bolder with both kinds of questions, and the difference
between them stays about the same (33 and 35 points). At the 30% setting it answers nearly everything, so it gives no protection there.
