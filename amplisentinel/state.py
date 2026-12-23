"""Per-run state machine.

A run (one sequencing run, for example P1 or P10a) moves through fixed states.
Only the transitions listed in TRANSITIONS are allowed. Every transition is
written to the ledger. BLOCKED can only be left by a human decision with a
written justification.
"""

from __future__ import annotations

import json
from pathlib import Path

from .ledger import Ledger, _exclusive, replacing

STATES = [
    "PENDING",
    "FETCHING",
    "MD5_OK",
    "PROCESSING",
    "MEASURED",
    "PUBLISHED",
    "CLEANED",
    "BLOCKED",
]

TRANSITIONS: dict[str, set[str]] = {
    "PENDING": {"FETCHING"},
    "FETCHING": {"MD5_OK", "BLOCKED"},
    "MD5_OK": {"PROCESSING"},
    "PROCESSING": {"MEASURED", "BLOCKED"},
    "MEASURED": {"PUBLISHED", "BLOCKED"},
    "PUBLISHED": {"CLEANED"},
    "CLEANED": set(),
    "BLOCKED": {"PENDING", "FETCHING", "PROCESSING", "MEASURED"},
}

# A hash check comes before these states, so only the command that does it sets them.
SET_BY_COMMAND = {"PUBLISHED": "publish", "CLEANED": "clean"}


def by_hand(state: str) -> list[str]:
    """States that the researcher can choose from `state` with `amplisentinel move`."""
    return sorted(TRANSITIONS.get(state, set()) - set(SET_BY_COMMAND))


class TransitionError(Exception):
    pass


class RunState:
    def __init__(self, path: Path, ledger: Ledger):
        self.path = Path(path)
        self.ledger = ledger
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, states: dict[str, str]) -> None:
        with replacing(self.path) as tmp:
            tmp.write_text(json.dumps(states, indent=2, sort_keys=True), encoding="utf-8")

    def all(self) -> dict[str, str]:
        return self._load()

    def get(self, run: str) -> str:
        return self._load().get(run, "PENDING")

    def _lock(self):
        """Two processes may change different runs at the same time (for example `run` and `watch`)."""
        return _exclusive(self.path.with_name(self.path.name + ".lock"))

    def register(self, runs: list[str]) -> list[str]:
        with self._lock():
            states = self._load()
            new = [r for r in runs if r not in states]
            for r in new:
                states[r] = "PENDING"
            if new:
                self._save(states)
        if new:
            self.ledger.append("runs_registered", {"runs": new})
        return new

    def move(self, run: str, to: str, justification: str | None = None) -> None:
        if to not in STATES:
            raise TransitionError(f"estado desconhecido: {to}")
        with self._lock():
            states = self._load()
            current = states.get(run, "PENDING")
            if to not in TRANSITIONS[current]:
                raise TransitionError(f"{run}: transição {current} -> {to} não permitida")
            actor = "amplisentinel"
            if current == "BLOCKED":
                if not justification or not justification.strip():
                    raise TransitionError(
                        f"{run}: sair de BLOCKED exige justificativa escrita pela pesquisadora"
                    )
                actor = "human"
            states[run] = to
            self._save(states)
        self.ledger.append(
            "state_change",
            {"run": run, "from": current, "to": to, "justification": justification},
            actor=actor,
        )
