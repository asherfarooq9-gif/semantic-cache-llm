# Verification

Local verification recorded on 2026-12-19 UTC.

The dependency audit checks the locked runtime dependencies against PyPI advisory data.

## Locked environment

Command `uv sync --locked`.

Exit status `0`.

```text
Resolved 14 packages in 1ms
Checked 13 packages in 0.20ms
```

## Tests

Command `uv run --locked pytest -q`.

Exit status `0`.

```text
.......................                                                  [100%]
23 passed in 0.03s
```

## Lint

Command `uv run --locked ruff check .`.

Exit status `0`.

```text
All checks passed!
```

## Formatting

Command `uv run --locked ruff format --check .`.

Exit status `0`.

```text
7 files already formatted
```

## Static security scan

Command `uv run --locked bandit -r src`.

Exit status `0`.

```text
[main]	INFO	profile include tests: None
[main]	INFO	profile exclude tests: None
[main]	INFO	cli include tests: None
[main]	INFO	cli exclude tests: None
[main]	INFO	running on Python 3.12.14
Run started:2026-12-19 09:22:45.937152+00:00

Test results:
	No issues identified.

Code scanned:
	Total lines of code: 298
	Total lines skipped (#nosec): 0
	Total potential issues skipped due to specifically being disabled (e.g., #nosec BXXX): 0

Run metrics:
	Total issues (by severity):
		Undefined: 0
		Low: 0
		Medium: 0
		High: 0
	Total issues (by confidence):
		Undefined: 0
		Low: 0
		Medium: 0
		High: 0
Files skipped (0):
```

## Runtime dependency audit

The locked export contains zero third-party runtime dependencies.
