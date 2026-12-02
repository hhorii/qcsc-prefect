"""Checkpoint of a walker's configuration-recovery loop, so a long recovery can resume.

Ported from kunalroy332/qcsc-prefect main at 149c564 (``algorithms/sbd/sbd/sqd.py``; commits
4a60460, dbf25c9, 34d89f2 and, for the per-spin carryover, 73aa034): after every recovery step
the walker writes ``ckpt_t<trial>_w<walker>.npz`` atomically, and a later run that finds it
continues with the next step. Two things differ from the source:

- **The whole loop state is kept**, so that a resumed run makes the same draws and reaches the
  same energies as an uninterrupted one. The source kept the occupancies, the best energy and the
  best carryover; it restarted the walker's random generator from its seed and fed the best
  carryover, not the last one, to the next step. Here the file also holds the generator state,
  the carryover of the last step, the best pass and the recovery trace.
- **The file records what it belongs to** (:func:`resume_key`): the samples, the Hamiltonian and
  reference, ``sqd_dim``, ``n_batches`` and the walker seed. A run with another key refuses it
  instead of resuming from it. The source had no such check in the flow. ``n_recovery_steps`` may
  change, which is how a run adds steps; so may the solver block.

An unreadable file is ignored with a warning and the walker starts from step 0, as in the source.
A failed write is logged and never stops the calculation.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "uhf-sqd-recovery-checkpoint/1"


def checkpoint_path(directory: str | os.PathLike, trial_index: int, walker_index: int) -> Path:
    """The source's file name, one per trial and walker."""
    return Path(directory).expanduser() / f"ckpt_t{trial_index:02d}_w{walker_index}.npz"


def resume_key(
    *,
    packed_bits: np.ndarray,
    num_bits: int,
    elec_props,
    sqd_dim: int,
    n_batches: int,
    walker_seed: int,
) -> dict[str, Any]:
    """What a checkpoint belongs to: the samples, the reference and the subspace settings."""
    packed = np.ascontiguousarray(packed_bits, dtype=np.uint8)
    return {
        "samples_sha256": hashlib.sha256(packed.tobytes()).hexdigest(),
        "samples_shape": [int(n) for n in packed.shape],
        "num_bits": int(num_bits),
        "norb": int(elec_props.num_orbitals),
        "nelec": [int(n) for n in elec_props.num_electrons],
        "reference_cache_key": str(elec_props.reference_cache_key),
        "sqd_dim": int(sqd_dim),
        "n_batches": int(n_batches),
        "walker_seed": int(walker_seed),
    }


@dataclass
class RecoveryState:
    """The recovery loop's state after ``next_step`` completed steps."""

    next_step: int
    avg_occ: tuple[np.ndarray, np.ndarray]
    carryover: np.ndarray
    carryover_b: np.ndarray
    rng_state: dict[str, Any]
    best_energy: float | None = None
    best_carryover: np.ndarray | None = None
    best_carryover_b: np.ndarray | None = None
    best_report: str | None = None
    best_num_post: int = 0
    best_net_dim: int = 0
    recovery_trace: list[dict] = field(default_factory=list)


def _text(value: Any) -> np.ndarray:
    data = json.dumps(value, sort_keys=True)
    return np.array([data], dtype=f"<U{max(1, len(data))}")


def _json(array: np.ndarray) -> Any:
    return json.loads(str(np.asarray(array).reshape(-1)[0]))


def _bool_rows(array: np.ndarray | None, norb: int) -> np.ndarray:
    if array is None:
        return np.empty((0, norb), dtype=bool)
    array = np.asarray(array, dtype=bool)
    return array.reshape(-1, norb) if array.size else np.empty((0, norb), dtype=bool)


def save_checkpoint(path: Path, key: dict, state: RecoveryState, logger) -> None:
    """Write ``state`` atomically (tmp file, then rename). A failure is logged, never raised."""
    path = Path(path)
    norb = int(key["norb"])
    tmp = path.with_name(path.name + ".tmp")
    best = state.best_energy
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # np.savez appends ".npz" to a string path; a file handle keeps the tmp name.
        with open(tmp, "wb") as fh:
            np.savez(
                fh,
                format=_text(FORMAT),
                resume_key=_text(key),
                next_step=np.int64(state.next_step),
                occ_a=np.asarray(state.avg_occ[0], dtype=np.float64),
                occ_b=np.asarray(state.avg_occ[1], dtype=np.float64),
                carryover=_bool_rows(state.carryover, norb),
                carryover_b=_bool_rows(state.carryover_b, norb),
                rng_state=_text(state.rng_state),
                best_energy=np.float64(np.nan if best is None else best),
                best_carryover=_bool_rows(state.best_carryover, norb),
                best_carryover_b=_bool_rows(state.best_carryover_b, norb),
                best_report=_text(state.best_report),
                best_num_post=np.int64(state.best_num_post),
                best_net_dim=np.int64(state.best_net_dim),
                recovery_trace=_text(state.recovery_trace),
            )
        os.replace(tmp, path)
        logger.info(
            "[ckpt] wrote %s (next_step=%d, best=%s)",
            path,
            state.next_step,
            "none" if best is None else f"{best:.10f}",
        )
    except Exception as exc:  # checkpointing must never break the calculation
        logger.warning(
            "[ckpt] checkpoint save failed (non-fatal): %s: %s", type(exc).__name__, str(exc)[:160]
        )


def load_checkpoint(path: Path, key: dict, logger) -> RecoveryState | None:
    """The state saved in ``path``, or None if there is none or it cannot be read.

    Raises:
        ValueError: The checkpoint belongs to other samples, another reference or other
            subspace settings.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as ck:
            if "format" not in ck.files or _json(ck["format"]) != FORMAT:
                raise ValueError("not a uhf-sqd recovery checkpoint (no format record)")
            saved_key = _json(ck["resume_key"])
            norb = int(key["norb"])
            best = float(ck["best_energy"])
            state = RecoveryState(
                next_step=int(ck["next_step"]),
                avg_occ=(np.array(ck["occ_a"]), np.array(ck["occ_b"])),
                carryover=_bool_rows(ck["carryover"], norb),
                carryover_b=_bool_rows(ck["carryover_b"], norb),
                rng_state=_json(ck["rng_state"]),
                best_energy=None if np.isnan(best) else best,
                best_carryover=_bool_rows(ck["best_carryover"], norb),
                best_carryover_b=_bool_rows(ck["best_carryover_b"], norb),
                best_report=_json(ck["best_report"]),
                best_num_post=int(ck["best_num_post"]),
                best_net_dim=int(ck["best_net_dim"]),
                recovery_trace=list(_json(ck["recovery_trace"])),
            )
    except Exception as exc:  # an unreadable checkpoint must never block a fresh start
        logger.warning("[ckpt] ignoring unreadable checkpoint %s (%s)", path, exc)
        return None
    diffs = sorted(
        name for name in set(key) | set(saved_key) if key.get(name) != saved_key.get(name)
    )
    if diffs:
        raise ValueError(
            f"Checkpoint {path} belongs to another run ({', '.join(diffs)} differ). Use another "
            "checkpoint_dir, or remove the file to start this walker from step 0."
        )
    logger.info(
        "[ckpt] RESUME from %s: completed %d step(s), best_energy so far=%s",
        path,
        state.next_step,
        "none" if state.best_energy is None else f"{state.best_energy:.10f}",
    )
    return state
