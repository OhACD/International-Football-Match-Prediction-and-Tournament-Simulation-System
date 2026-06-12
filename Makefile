PYTHON ?= python

.PHONY: phase1 phase2 phase3 phase4 phase5 phase5-audit phase6 test

phase1:
	$(PYTHON) scripts/run_phase1_pipeline.py

phase2:
	$(PYTHON) scripts/run_phase2_pipeline.py

phase3:
	$(PYTHON) scripts/run_phase3_pipeline.py

phase4:
	$(PYTHON) scripts/run_phase4_pipeline.py

phase5:
	$(PYTHON) scripts/run_phase5_pipeline.py

phase5-audit:
	$(PYTHON) scripts/run_phase5_audit.py

phase6:
	$(PYTHON) scripts/run_phase6_pipeline.py

test:
	$(PYTHON) -m pytest -q
