# 5760626-WM189_project
# WM189 Data Structures and Algorithms Coursework

Policy-Driven Dependency Scheduling and Value-Aware Task Selection System.

Student ID: 5760626

All CSV files in `data/` were created with the supplied generator scripts and my own student ID. The generator files are kept in `supplied/`.

## What it does

Given 42 tasks, 47 dependencies and a policy (76 hours, at most 15 tasks, weights, bonuses and rules), the program:

1. Builds a dependency graph, checks it for cycles and computes a topological order.
2. Scores every task with a policy-driven adjusted score.
3. Works out which mandatory tasks can be included together, and explains any that cannot.
4. Selects tasks with two strategies: a greedy baseline and an exact backtracking search with pruning.
5. Orders each selection into a dependency-respecting schedule and checks it is valid.
6. Saves the selected tasks, rejected tasks (with reasons), schedules and summaries.

## Requirements

Python 3.12 or later. The standard library only, so there is nothing to install.

## How to run

Run every command from the project root (the folder containing `src/` and `tests/`).

```
python -m src.main 5760626
```
Runs the full pipeline on the main data and prints the graph, scores, mandatory analysis, both strategies and the final schedule. Also saves the score table, schedules, rejected-task files and summaries to `outputs/`.

```
python -m src.experiments 5760626
```
Runs the five required tests (normal feasible, resource-constrained, dependency-sensitive, artificial cycle, greedy failure), times each strategy over 20 runs and saves a report per test to `outputs/`.

```
python -m src.trace 5760626
```
Runs the backtracking search on an 8-task subset and saves every include, skip and prune decision to `outputs/trace_backtracking_5760626.txt`.

```
python -m unittest discover tests
```
Runs the unit tests (87 tests).

Optional: use `--data-dir <folder>` with the first three commands to read the CSV files from another folder.

## Project structure

```
data/         CSV inputs (main data and greedy-failure data)
supplied/     Generator and starter scripts provided with the coursework
src/
  models.py       Task, Policy and Dataset definitions
  loader.py       CSV loading and input checks
  graph.py        Dependency graph, cycle detection, topological sort, prerequisites
  scoring.py      Adjusted score and ranking
  mandatory.py    Mandatory task analysis (must_include_if_feasible)
  results.py      Shared result format and validity checking
  strategies.py   Greedy baseline and backtracking search
  schedule.py     Schedule building and output files
  experiments.py  The five required tests, timing and reproducibility
  trace.py        Worked backtracking trace
  main.py         Entry point
tests/        Unit tests
outputs/      Generated results (rerun the commands above to recreate them)
DEVLOG.md     Development log
```

## Output files

| File | Contents |
|---|---|
| `adjusted_scores_5760626.csv` | Score breakdown for all 42 tasks |
| `schedule_<strategy>_5760626.csv` | Selected tasks in running order with start, finish, deadline and reason |
| `rejected_<strategy>_5760626.csv` | Every unselected task with the reason it was left out |
| `summary_<strategy>_5760626.txt` | Totals, validity, mandatory handling and search statistics |
| `test1_...` to `test5_...` reports and folders | Results and checks for the five required tests |
| `trace_backtracking_5760626.txt` | Decision-by-decision backtracking trace |

`<strategy>` is `greedy` or `backtracking`.

## Main results (main data)

| Strategy | Tasks | Hours | Adjusted score |
|---|---|---|---|
| Greedy baseline | 15 | 74 | 1734.02 |
| Backtracking (proven optimal) | 15 | 73 | 2042.20 |

Both include 5 of the 6 mandatory tasks. Not all six can fit, because the mandatory tasks plus their prerequisites need 16 tasks and 80 hours against limits of 15 and 76.

## Notes

- Results are deterministic: the same input always gives the same selection and schedule.
- Deadlines are a score bonus in the policy, not a hard constraint, so late finishes are reported in the schedule rather than treated as errors.
