# Claim to Fame runner

## Setup

The environment and case archives are prepared by Codex. Put credentials in `.env`:

```dotenv
TEAM_API_KEY=...
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-5-mini
```

Never commit or share `.env`.

## Commands

```powershell
.\.venv\Scripts\python.exe claim_runner.py schedule
.\.venv\Scripts\python.exe claim_runner.py run 0
.\.venv\Scripts\python.exe claim_runner.py run 1 --submit
.\.venv\Scripts\python.exe claim_runner.py watch --submit
```

`run` and `watch` are dry-run only unless `--submit` is explicitly included.
Analyses are saved under `artifacts/`; operational logs go to `logs/`.
