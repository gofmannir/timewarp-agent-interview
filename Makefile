# TimeWarp interview workspace.  Run `make help`.
SHELL := /bin/bash
PY    := .venv/bin/python
TW    := $(PY) tools/twctl.py

VERSION ?= 1
SITE    ?=
GREP    ?=
TYPE    ?=
SPLIT   ?=
LIMIT   ?= 40
ID      ?=
ANSWER  ?=

.DEFAULT_GOAL := help
.PHONY: help setup doctor up down restart status env logs tasks task score episode test verify verify-all kit-test clean

help:  ## show this help
	@echo "TimeWarp workspace - Wiki / News / Shop in 6 UI eras, 226 tasks"; echo
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/^([a-z-]+):.*## (.*)/  make \1\t\2/' | expand -t 26
	@echo; echo "Examples:"
	@echo "  make up VERSION=3                         # all three sites, UI era 3"
	@echo "  make tasks SITE=webshop TYPE=number       # browse the dataset"
	@echo "  make task ID=206"
	@echo "  make episode ID=206 ANSWER='yes'          # real BrowserGym episode, prints reward"
	@echo "  make score ID=206 ANSWER='yes'            # grade text only (no browser)"
	@echo "  eval \"\$$(make -s env)\"                    # export TW_WIKI / TW_NEWS / TW_WEBSHOP"

setup:  ## one-time install (uv venv, JDK 21, data ~600MB, search index)
	@bash tools/setup.sh

doctor:  ## check the install
	@$(TW) doctor

up:  ## start Wiki(:8101) News(:8102) Shop(:8103); VERSION=1..6 selects the UI era
	@$(TW) up --version $(VERSION)

down:  ## stop the sites
	@$(TW) down

restart: down up  ## restart (honours VERSION=)

status:  ## health of the three sites
	@$(TW) status

env:  ## print TW_* exports:  eval "$$(make -s env)"
	@$(TW) env

logs:  ## tail site logs
	@tail -n 20 .run/logs/*.log

tasks:  ## list tasks: SITE=wiki|news|webshop TYPE=text|number|list|judge GREP=word SPLIT=dev|heldout LIMIT=n
	@$(TW) tasks $(if $(SITE),--site $(SITE)) $(if $(TYPE),--type $(TYPE)) $(if $(GREP),--grep "$(GREP)") $(if $(SPLIT),--split $(SPLIT)) --limit $(LIMIT)

task:  ## show one task: ID=n
	@test -n "$(ID)" || { echo "usage: make task ID=<n>  (see make tasks)"; exit 1; }
	@$(TW) task $(ID)

score:  ## grade an answer offline (no browser): ID=n ANSWER='...'
	@test -n "$(ID)" || { echo "usage: make score ID=<n> ANSWER='...'"; exit 1; }
	@$(TW) score $(ID) --answer "$(ANSWER)" || [ $$? -eq 2 ]   # exit 2 = graded FAIL (not an error)

episode:  ## run a real BrowserGym episode: ID=n [ANSWER='...'] [HEADED=1]
	@test -n "$(ID)" || { echo "usage: make episode ID=<n> [ANSWER='...']"; exit 1; }
	@$(TW) episode $(ID) $(if $(ANSWER),--answer "$(ANSWER)") $(if $(HEADED),--headed)

test:  ## run the benchmark's own unit tests (90, offline)
	@.venv/bin/pytest timewarp/src/tests/timewarp/test_evaluators.py -q

verify:  ## end-to-end smoke test against running sites
	@$(PY) tools/verify.py

verify-all:  ## boot each of the 6 UI eras in turn and run verify on it (~4 min)
	@for v in 1 2 3 4 5 6; do echo "=================== UI version $$v"; $(TW) up --version $$v >/dev/null && $(PY) tools/verify.py || exit 1; done

kit-test:  ## self-test of the twkit Python API (starts and stops the sites)
	@$(PY) -m twkit.selftest

clean:  ## remove run state and logs (keeps data and venv)
	@$(TW) down; rm -rf .run

-include local.mk  # optional, untracked local overrides
