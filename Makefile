PYTHON ?= python3
VENV_PYTHON := .venv/bin/python
VENV_PIP := .venv/bin/pip
VENV_JUPYTER := .venv/bin/jupyter
FINAL_NOTEBOOK := notebooks/final_checkin.ipynb

.PHONY: help setup inputs final legacy

help:
	@printf '%s\n' \
	  'setup    Create .venv and install pinned requirements' \
	  'inputs   Check local LAMP alert and ArcGIS cross-check files' \
	  'final    Execute the final notebook from the repository root' \
	  'legacy   Run the October/November scripts in src/ order'

setup:
	$(PYTHON) -m venv .venv
	$(VENV_PIP) install -r requirements.txt

inputs:
	$(VENV_PYTHON) src/check_final_inputs.py

final: inputs
	$(VENV_JUPYTER) nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $(FINAL_NOTEBOOK)

legacy:
	cd src && ../.venv/bin/python extract.py
	cd src && ../.venv/bin/python process.py
	cd src && ../.venv/bin/python visualize.py
	cd src && ../.venv/bin/python download_schedule.py
	cd src && ../.venv/bin/python features.py
	cd src && ../.venv/bin/python model.py
	cd src && ../.venv/bin/python visualize_model.py
	cd src && ../.venv/bin/python audit_new_data.py
