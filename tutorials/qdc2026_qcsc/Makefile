# QDC 2026 QCSC session tutorial.
#
# `make check` first, always. It tells you which tier this machine can run before you
# spend time on a pip install that cannot succeed.
#
# Windows: run these inside WSL2. Native Windows has no pyscf wheel, so no tier works.

PY      ?= python3
VENV    ?= .venv
ACT      = . $(VENV)/bin/activate
SYSTEM  ?= fe2s2
RANKS   ?= 4
RUNS    ?= runs

.DEFAULT_GOAL := help

.PHONY: help venv check install-phase1 install-sbd install-phase3 install-dev \
        phase1 phase1-sbd phase2 phase3 refs test lint fmt data data-fe4s4 \
        clean distclean

help:
	@echo "Setup"
	@echo "  make venv               create $(VENV)"
	@echo "  make check              diagnose which install tier this machine supports"
	@echo "  make install-phase1     wheels only: no compiler, no MPI"
	@echo "  make install-sbd        compiles sbd-eigensolver: needs system MPI + OpenMP"
	@echo "  make install-phase3     orchestration only"
	@echo ""
	@echo "Run  (SYSTEM=n2|fe2s2|fe4s4, default $(SYSTEM))"
	@echo "  make phase1             single process, built-in pyscf solver"
	@echo "  make phase1-sbd         single process, real SBD eigensolver"
	@echo "  make phase2 RANKS=$(RANKS)       multi-rank under mpirun"
	@echo "  make phase3             submit through Prefect (see phase3_orchestrate/README.md)"
	@echo ""
	@echo "Support"
	@echo "  make refs               regenerate classical reference energies for SYSTEM"
	@echo "  make data               list the fetchable assets and what is already here"
	@echo "  make data-fe4s4         fetch the [4Fe-4S] FCIDUMP (9.6 MB, required for fe4s4)"
	@echo "  make test lint fmt      developer checks"

venv:
	$(PY) -m venv $(VENV)
	@echo "activate it with:  . $(VENV)/bin/activate"

check:
	$(PY) scripts/check_env.py

install-phase1:
	$(PY) -m pip install -e '.[phase1]'

# sbd-eigensolver ships an sdist only, so this compiles. If it fails, `make check` says why.
install-sbd:
	$(PY) -m pip install -e '.[phase1-sbd]'

install-phase3:
	$(PY) -m pip install -e '.[phase3]'

install-dev:
	$(PY) -m pip install -e '.[phase1,dev]'

phase1:
	$(PY) phase1_baseline/run.py --system $(SYSTEM) --solver pyscf \
	    --report $(RUNS)/phase1_$(SYSTEM)_pyscf.json

phase1-sbd:
	$(PY) phase1_baseline/run.py --system $(SYSTEM) --solver sbd \
	    --report $(RUNS)/phase1_$(SYSTEM)_sbd.json

# The MPI grid defaults to adet-only decomposition, which is the safe starting point:
# alpha-string partitioning needs no assumption about the beta space's size.
phase2:
	mpirun -n $(RANKS) $(PY) phase2_scaleout/run_mpi.py --system $(SYSTEM) --solver sbd \
	    --adet_comm_size $(RANKS) \
	    --report $(RUNS)/phase2_$(SYSTEM)_n$(RANKS).json

phase3:
	$(PY) phase3_orchestrate/flow.py --system $(SYSTEM) --report $(RUNS)/phase3_$(SYSTEM).json

# Reuses the repo's existing, Prefect-free reference generator rather than a second copy.
refs:
	REF_FCIDUMP=$$($(PY) -c "import sys; sys.path.insert(0,'src'); \
	    from qdc26_qcsc.systems import get_system; print(get_system('$(SYSTEM)').fcidump())") \
	REFS_OUT=data/refs_$(SYSTEM).json \
	    $(PY) ../../algorithms/sbd/sweep/build_fe2s2_refs.py

data:
	$(PY) scripts/fetch_data.py --list

# The one download Phase 1's headline system cannot do without. 9.6 MB, SHA-256 verified,
# lands in the gitignored data/fcidump/.
data-fe4s4:
	$(PY) scripts/fetch_data.py fe4s4_fcidump

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

fmt:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

clean:
	rm -rf $(RUNS) .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

distclean: clean
	rm -rf $(VENV) src/*.egg-info
