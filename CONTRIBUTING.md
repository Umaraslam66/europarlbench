# Contributing

The contribution that matters most: **put another model in the rapporteur's
chair.**

## Run a row

1. `cp .env.example .env` and add your API keys (`LLM_PROVIDER` picks the
   endpoint; any OpenAI-compatible provider works).
2. `make data` then `make amendments` — the local database and the groups'
   tabled amendments, all from public sources. No LLM calls.
3. `python -m src.game.v21.run --pilot` — one episode, to check your setup.
4. `python -m src.game.v21.run --row --all` — 12 files × 3 episodes, the full row.

Runs are resumable: completed calls are cached on disk, so an interrupted row
continues where it stopped.

Every run estimates its cost first and refuses to start if that estimate is more
than 70% of your remaining balance; set `EPB_MAX_BALANCE_SHARE` to a fraction to
move that threshold.

## Submit it

Open a pull request adding your run's episode records (the JSON and
transcript files the runner writes) under `results/v21/` following the
existing layout, with your model and provider named exactly as served. Scores
are recomputed from your committed records before merge — the transcript is
the evidence, not the claim.

Two rules keep rows comparable: the game definitions under `evals/` and the
scoring path are frozen (a PR that edits them is a discussion, not a row),
and a model served through a different provider or a rolling alias is its own
row.

## Everything else

Bug fixes and player improvements are welcome as normal pull requests;
`make test` must stay green (run `make data` first; the database-backed tests need it).
