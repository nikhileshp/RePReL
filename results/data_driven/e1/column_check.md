# Old and new `others:on_agent_cell` on the E0 logs

Git hash `6acefa7`; `uv run python scripts/data_driven_e1_column_check.py`;
1150 logs (the E0 logs: sizes 100 to 10,000, seeds 0 to 9, Noisy 0 to
199), collected again from their generator seeds. A value is compared
for the current and for the next state of every lifted row.

| domain | operator | values compared | values that differ | old column true |
|---|---|---|---|---|
| grabber_distinct | get | 238,594 | 0 | 45,178 |
| grabber_distinct | put | 185,874 | 69,675 | 69,675 |
| grabber_shared | get | 290,094 | 1,878 | 52,465 |
| grabber_shared | put | 170,344 | 58,397 | 58,397 |
| noisy | turn_on | 0 (no such column) | 0 | 0 |
| switches | turn_on | 0 (no such column) | 0 | 0 |

Values that differ in all: 129,950.
