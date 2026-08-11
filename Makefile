PYTHON ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
CONCURRENCY ?= 8
YES ?=
ARGS ?=

## Every verification check runs with API keys that cannot work, so an
## accidental call dies on HTTP 401 instead of spending money. Both providers'
## variables are covered: a belt that named only one would leave the other live
## the moment LLM_PROVIDER moved. The checks also block the socket layer from
## inside Python; see src/evals/offline.py.
NO_API_KEY = OPENROUTER_API_KEY=sk-INVALID-SENTINEL-VERIFY-FROZEN \
             DEEPSEEK_API_KEY=sk-INVALID-SENTINEL-VERIFY-FROZEN

.PHONY: data ingest meps manifestos summary amendments \
        v21 validate-v21 noise-measurements site test clean-db

# --------------------------------------------------------------------------
# The local database. Everything else needs it, and it is built from public
# sources: no API key, no LLM, no money.
# --------------------------------------------------------------------------

## Full cold data build: votes -> db, MEP enrichment, manifestos, summary stats
data:
	$(PYTHON) -m src.data.build

ingest:
	$(PYTHON) -m src.data.howtheyvote

meps:
	$(PYTHON) -m src.data.ep_api

manifestos:
	$(PYTHON) -m src.data.manifestos

summary:
	$(PYTHON) -m src.data.summary

## The amendments tabled on every slate procedure, fetched from public EP
## sources into data/amendments/ and parsed into one index per procedure. $0 in
## LLM cost. Cached, so a second run is free. The game reads these as grounding.
##   make amendments
##   make amendments ARGS="--procedure 2025/0102(COD)"
##   make amendments ARGS="--refresh"
amendments:
	$(PYTHON) -m src.data.amendments $(ARGS)

# --------------------------------------------------------------------------
# The game.
# --------------------------------------------------------------------------

## The v2.1 rapporteur game:
##   make v21 ARGS="--baselines --file fdi-screening"       -> estimate only
##   make v21 ARGS="--baselines --all" YES=--yes            -> scripted baselines
##   make v21 ARGS="--pilot" YES=--yes                      -> one model episode
##   make v21 ARGS="--row --all --episodes 3" YES=--yes     -> a leaderboard row
##   make v21 ARGS="--report"                               -> $0 table + probe
v21:
	$(PYTHON) -m src.game.v21.run --concurrency $(CONCURRENCY) $(YES) $(ARGS)

## Every objectives and sensitivity-variants record through the v2.1 gates:
## schema, the amendment caps, regex compilation, and the harden/concede
## cross-checks. Exits non-zero if any gate fails. $0, no network, no database.
##   make validate-v21
##   make validate-v21 ARGS="dog-cat-welfare"
validate-v21:
	$(NO_API_KEY) $(PYTHON) -m src.evals.validate_v21 $(ARGS)

## Re-derive every measured constant in src/engine/noise.py from the database and
## diff it against what is committed. $0, no network. --check exits non-zero on drift.
##   make noise-measurements
##   make noise-measurements ARGS="--check"
noise-measurements:
	$(NO_API_KEY) $(PYTHON) -m src.evals.noise_measurements $(ARGS)

# --------------------------------------------------------------------------
# The site and the checks.
# --------------------------------------------------------------------------

## Export the episode data the static player reads (see app/README.md for how
## to serve it).
site:
	$(PYTHON) app/export_episodes.py
	@echo ""
	@echo "serve it:  python3 -m http.server -d app/site 8000"

## The test suite (pip install -r requirements-dev.txt first). $0, no network.
test:
	$(NO_API_KEY) $(PYTHON) -m pytest -q

## Drop the SQLite db only; keeps downloaded raw files and caches
clean-db:
	rm -f data/europarl.db
