#!/bin/bash
# CAMELYON17 at 20x for the pathology draft. Steps: setup, check, embed, experiments, pack (or all).
set -e
cd "$(dirname "$0")"
step=${1:-all}
if [ "$step" = setup ] || [ "$step" = all ]; then
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python get_phikon.py
fi
PY=.venv/bin/python
if [ "$step" = check ] || [ "$step" = all ]; then $PY check_device.py; fi
if [ "$step" = embed ] || [ "$step" = all ]; then caffeinate -is $PY embed_20x.py 2>&1 | tee -a embed_log.txt; fi
if [ "$step" = experiments ] || [ "$step" = all ]; then caffeinate -is $PY run_experiments.py 2>&1 | tee -a experiments_log.txt; fi
if [ "$step" = pack ] || [ "$step" = all ]; then $PY pack_results.py; fi
