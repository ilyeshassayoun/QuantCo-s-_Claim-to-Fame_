# Claim to Fame

A Python team project for QuantCo’s Claim to Fame challenge. The task is to price individual insurance invoice items and choose acceptance limits under uncertain fair-value thresholds and competitor behavior.

## How it works

| Component | Source |
| --- | --- |
| Identify invoice lines and generate structured estimates | [Runner](claim_runner.py), [invoice parser](invoice_lines.py) |
| Use comparable historical lines and adjust estimates by category | [Historical retrieval](historical_retrieval.py), [category calibration](calibration.py) |
| Model partially observed thresholds and compare expected payoffs | [Threshold model](threshold_model.py), [pricing optimizer](optimizer.py) |
| Replay completed rounds and compare candidate strategies | [Payoff simulator](simulate.py), [counterfactual evaluator](evaluate.py), [charge and limit sweep](backtest.py) |

## Evaluation

The evaluator reconstructs ranges for fair-value thresholds and competitors’ acceptance limits from completed rounds. Its rolling-origin function calibrates a policy on earlier rounds before scoring the next round. The sensitivity scenarios vary the unknown thresholds and acceptance limits to show how those assumptions affect simulated payoffs. The [unit tests](tests/) cover payoff rules, historical retrieval, estimation and optimization.

## Local checks

With [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer:

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests
```

Historical replay depends on the completed-round data available to the relevant script. The parameter sweep can fetch missing round data and generate missing estimates, so it may require authorized challenge access and an OpenAI API key.

## Authorized challenge use

Copy [`.env.example`](.env.example) to `.env` and supply your own authorized credentials. Set `CASES_DIR` if case files are stored elsewhere. Keep credentials outside version control.

```bash
uv run --locked python claim_runner.py schedule
uv run --locked python claim_runner.py run 0
```

`run` and `watch` are dry-run by default. Live submissions require an explicit `--submit` flag. The runner writes analysis to `artifacts/` and operational logs to `logs/`. The runner records live payloads as `artifacts/game_XX_submitted_STAGE.json`.

The default model settings are `OPENAI_MODEL=gpt-5-mini` and `OPENAI_EFFORT=low`. Refinement is disabled by default (`ENABLE_REFINEMENT=false`). The live baseline charges 90% of the runner’s reference estimate and accepts up to 100%. Use a chronological holdout to evaluate changes to those multipliers.

For authorized live runs, pass the flag explicitly:

```bash
uv run --locked python claim_runner.py run 1 --submit
uv run --locked python claim_runner.py watch --submit
```
