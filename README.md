# Claim to Fame runner

## Setup

The environment and case archives are prepared by Codex. Put credentials in `.env`:

```dotenv
TEAM_API_KEY=...
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-5-mini
OPENAI_EFFORT=low
# Optional when cases/ is not stored inside this repository:
CASES_DIR=/absolute/path/to/cases
# Refinement is disabled by default until it proves a holdout benefit:
ENABLE_REFINEMENT=false
```

Never commit or share `.env`.

## Commands

```powershell
.\.venv\Scripts\python.exe claim_runner.py schedule
.\.venv\Scripts\python.exe claim_runner.py run 0
.\.venv\Scripts\python.exe claim_runner.py run 1 --submit
.\.venv\Scripts\python.exe claim_runner.py watch --submit
```

On macOS/Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

`run` and `watch` are dry-run only unless `--submit` is explicitly included.
Analyses are saved under `artifacts/`; exact live payloads use
`game_XX_submitted_STAGE.json`; operational logs go to `logs/`.

The production baseline charges 90% of the model's best gross fair-value
estimate and accepts up to 100%. Keep these multipliers frozen unless a
chronological holdout—not a single completed game—supports a change.

## Synthetic regression suite

Adversarial synthetic ZIPs cover partial coverage, betterment, bundled work,
quantity semantics, generic support lines, duplicates, conflicting evidence,
and malformed invoice numbering. They test reasoning and reliability only;
their invented value ranges never enter real threshold or opponent-model
training.

```bash
PYTHONPATH=. .venv/bin/python synthetic_benchmark.py build
PYTHONPATH=. .venv/bin/python synthetic_benchmark.py list
PYTHONPATH=. .venv/bin/python synthetic_benchmark.py run S001 S003
PYTHONPATH=. .venv/bin/python synthetic_benchmark.py evaluate
```

The model runner checks the live schedule before every optional request and
stops when the next round is less than three minutes away. Full design and
isolation rules are in `synthetic_cases/README.md`.
