# Decision ledger

Immutable copies of every saved analysis and every exact submitted payload.

`artifacts/` is rewritten whenever a completed game is re-analysed, which
destroys the record of what was actually submitted during the live window.  This
directory is the append-only copy: nothing here is overwritten, so per-game
strategy attribution stays reproducible.  `estimates.py` reads `artifacts/`
first and falls back to the cache, so restore from here if a replay has
overwritten a live analysis.
