"""Thread-safe local structured JSONL audit logger (FR-012, NFR-009, TDD §17.1).

Writes immutable UTF-8 JSON-Lines audit records under ``{log_dir}/audit_{run_id}.jsonl``
with zero external telemetry and graceful handling of transient I/O errors.
"""

from __future__ import annotations

import json
import sys
import threading
from _thread import LockType
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from src.contracts.models import AgentState, FinalAnswer
from src.observability.hw_monitor import HardwareSnapshot

# Share the write lock when separate logger instances point to the same audit file.
_path_locks: WeakValueDictionary[Path, LockType] = WeakValueDictionary()
_path_locks_lock = threading.Lock()


class StructuredAuditLogger:
    """Thread-safe JSONL audit logger for question traces, security events, and boot probes."""

    def __init__(self, log_dir: Path | str, run_id: str) -> None:
        self.log_dir = Path(log_dir)
        self.run_id = run_id.strip() or "default"
        self.log_path = self.log_dir / f"audit_{self.run_id}.jsonl"
        try:
            lock_path = self.log_path.resolve()
        except (OSError, RuntimeError):
            lock_path = self.log_path.absolute()
        with _path_locks_lock:
            lock = _path_locks.get(lock_path)
            if lock is None:
                lock = threading.Lock()
                _path_locks[lock_path] = lock
            self._lock = lock
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(
                f"[AUDIT LOGGER WARNING] Could not create log directory {self.log_dir}: {exc}",
                file=sys.stderr,
            )

    def write_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        question_id: str | None = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> bool:
        """Append one UTF-8 JSON object line safely without crashing the caller."""
        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "event_type": event_type,
            "question_id": question_id,
            "payload": payload,
        }
        if extra_fields:
            record.update(extra_fields)

        serialized = json.dumps(record, ensure_ascii=False)
        with self._lock:
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(serialized + "\n")
                    handle.flush()
                return True
            except OSError as exc:
                print(
                    f"[AUDIT LOGGER WARNING] Failed writing audit record to {self.log_path}: {exc}",
                    file=sys.stderr,
                )
                return False

    def write_question_record(
        self,
        final_answer: FinalAnswer,
        state: AgentState,
    ) -> bool:
        """Log a complete traceable question record combining FinalAnswer and AgentState."""
        final_dict = final_answer.model_dump(mode="json")
        state_dict = state.model_dump(mode="json")
        return self.write_event(
            event_type="question_completed",
            question_id=final_answer.question_id,
            payload={
                "final_answer": final_dict,
                "agent_state": state_dict,
            },
            extra_fields={
                "answer": final_answer.formatted_answer(),
                "answers": [lbl.value for lbl in final_answer.answers],
                "question_type": final_answer.question_type.value,
                "mandatory_retrieval_executed": final_answer.mandatory_retrieval_executed,
                "cited_evidence_ids": list(final_answer.cited_evidence_ids),
                "used_tools": list(final_answer.used_tools),
                "fallback_used": final_answer.fallback_used,
                "metrics": final_dict["metrics"],
            },
        )

    def write_security_event(
        self,
        question_id: str | None,
        event_code: str,
        details: dict[str, Any],
    ) -> bool:
        """Log a security or guardrail intervention event (blocked tool, injection, etc.)."""
        return self.write_event(
            event_type="security_event",
            question_id=question_id,
            payload={
                "event_code": event_code,
                "details": details,
            },
            extra_fields={"event_code": event_code},
        )

    def write_boot_probe(
        self,
        hw_info: dict[str, Any] | HardwareSnapshot,
    ) -> bool:
        """Log hardware probe telemetry captured during container startup."""
        payload = (
            hw_info.model_dump(mode="json")
            if isinstance(hw_info, HardwareSnapshot)
            else dict(hw_info)
        )
        return self.write_event(
            event_type="boot_probe",
            question_id=None,
            payload=payload,
        )

    def read_records(self) -> list[dict[str, Any]]:
        """Read back all JSONL records currently stored in ``self.log_path``."""
        with self._lock:
            if not self.log_path.is_file():
                return []
            raw_lines = self.log_path.read_text(encoding="utf-8").splitlines()
        records: list[dict[str, Any]] = []
        for raw_line in raw_lines:
            line = raw_line.strip()
            if line:
                records.append(json.loads(line))
        return records
