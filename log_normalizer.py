import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd


class LogNormalizer:
    """
    Modular log normalizer that parses raw logs from multiple sources
    into a unified schema and can export rows as dicts, JSONL, or a DataFrame.
    """

    def __init__(self) -> None:
        self.parsers = {
            "nginx": self._parse_nginx,
            "windows_auth": self._parse_windows_auth,
            "syslog": self._parse_syslog,
            "custom_json": self._parse_json_app,
        }

    def register_parser(self, source_type: str, parser_fn) -> None:
        """Register or override a custom parser function."""
        self.parsers[source_type] = parser_fn

    def normalize(self, source_type: str, raw_log: str) -> Dict[str, Any]:
        """Normalize a single raw log line."""
        parser = self.parsers.get(source_type)
        if not parser:
            raise ValueError(f"Unsupported log source type: {source_type}")

        parsed = parser(raw_log.strip())
        return self._apply_base_schema(source_type, raw_log.strip(), parsed)

    def normalize_batch(
        self, entries: Iterable[tuple[str, str]], skip_errors: bool = False
    ) -> List[Dict[str, Any]]:
        """Normalize an iterable of (source_type, raw_log) tuples."""
        results: List[Dict[str, Any]] = []
        for source_type, raw_log in entries:
            try:
                results.append(self.normalize(source_type, raw_log))
            except Exception as exc:
                if not skip_errors:
                    raise
                results.append(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "log_source": source_type,
                        "event": {"category": "parse_error", "action": "error", "outcome": "failure"},
                        "source": {"ip": None, "port": None},
                        "user": {"name": None},
                        "http": {"status": None, "bytes": None},
                        "error": str(exc),
                        "raw": raw_log,
                    }
                )
        return results

    def to_dataframe(self, normalized_records: List[Dict[str, Any]]) -> pd.DataFrame:
        """Flatten normalized records into a pandas DataFrame."""
        if not normalized_records:
            return pd.DataFrame()
        return pd.json_normalize(normalized_records, sep=".")

    def _apply_base_schema(
        self, source_type: str, raw_log: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        src_port = data.get("src_port")
        status_code = data.get("status_code")
        bytes_sent = data.get("bytes_sent")

        return {
            "timestamp": data.get("timestamp") or datetime.now(timezone.utc).isoformat(),
            "log_source": source_type,
            "event": {
                "category": data.get("category", "unknown"),
                "action": data.get("action", "unknown"),
                "outcome": data.get("outcome", "unknown"),
            },
            "source": {
                "ip": data.get("src_ip"),
                "port": int(src_port) if src_port is not None else None,
            },
            "user": {
                "name": data.get("username"),
            },
            "http": {
                "status": int(status_code) if status_code is not None else None,
                "bytes": int(bytes_sent) if bytes_sent is not None else None,
            },
            "raw": raw_log,
        }

    # --- Source-Specific Parsers ---

    def _parse_nginx(self, raw_log: str) -> Dict[str, Any]:
        pattern = (
            r'(?P<ip>\S+) \S+ \S+ \[(?P<time>[^\]]+)\] '
            r'"(?P<method>\S+) (?P<path>\S+) \S+" (?P<status>\d{3}) (?P<bytes>\d+|-)'
        )
        match = re.search(pattern, raw_log)
        if not match:
            return {"category": "web", "action": "parse_failed", "outcome": "unknown"}

        groups = match.groupdict()
        ts_iso: Optional[str] = None
        try:
            dt = datetime.strptime(groups["time"], "%d/%b/%Y:%H:%M:%S %z").astimezone(timezone.utc)
            ts_iso = dt.isoformat()
        except ValueError:
            ts_iso = None

        status_code = int(groups["status"])
        bytes_val = None if groups["bytes"] == "-" else int(groups["bytes"])

        return {
            "timestamp": ts_iso,
            "category": "web",
            "action": f"http_{groups['method'].lower()}",
            "outcome": "success" if status_code < 400 else "failure",
            "src_ip": groups["ip"],
            "status_code": status_code,
            "bytes_sent": bytes_val,
        }

    def _parse_windows_auth(self, raw_log: str) -> Dict[str, Any]:
        kv_pairs = dict(re.findall(r"(\w+)=([^\s]+)", raw_log))
        ts_match = re.match(r"^(\S+)", raw_log)
        event_id = kv_pairs.get("EventID")

        return {
            "timestamp": ts_match.group(1) if ts_match else None,
            "category": "authentication",
            "action": "logon",
            "outcome": "success" if event_id == "4624" else "failure",
            "src_ip": kv_pairs.get("SrcIP"),
            "src_port": kv_pairs.get("SrcPort"),
            "username": kv_pairs.get("User"),
        }

    def _parse_syslog(self, raw_log: str) -> Dict[str, Any]:
        # Example: Jan 2 17:10:00 fw01 sshd[1234]: Failed password for admin from 10.0.0.9 port 51234 ssh2
        ip_match = re.search(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b", raw_log)
        port_match = re.search(r"\bport\s+(\d+)\b", raw_log, re.IGNORECASE)
        user_match = re.search(r"\b(?:user|for)\s+([A-Za-z0-9_.-]+)\b", raw_log)

        lowered = raw_log.lower()
        if "failed" in lowered or "invalid" in lowered or "denied" in lowered:
            outcome = "failure"
        elif "accepted" in lowered or "succeeded" in lowered:
            outcome = "success"
        else:
            outcome = "unknown"

        return {
            "category": "host",
            "action": "syslog_event",
            "outcome": outcome,
            "src_ip": ip_match.group(0) if ip_match else None,
            "src_port": port_match.group(1) if port_match else None,
            "username": user_match.group(1) if user_match else None,
        }

    def _parse_json_app(self, raw_log: str) -> Dict[str, Any]:
        payload = json.loads(raw_log)
        ok_val = payload.get("ok")
        outcome = "unknown" if ok_val is None else ("success" if bool(ok_val) else "failure")

        return {
            "timestamp": payload.get("ts") or payload.get("timestamp"),
            "category": payload.get("category", "application"),
            "action": payload.get("op") or payload.get("action", "unknown"),
            "outcome": outcome,
            "src_ip": payload.get("client_address") or payload.get("src_ip"),
            "src_port": payload.get("src_port"),
            "username": payload.get("actor") or payload.get("user"),
            "status_code": payload.get("status"),
            "bytes_sent": payload.get("bytes"),
        }


def save_normalized_csv(records: List[Dict[str, Any]], output_path: str | Path) -> Path:
    """Write flattened normalized logs to CSV."""
    normalizer = LogNormalizer()
    df = normalizer.to_dataframe(records)
    path = Path(output_path)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    normalizer = LogNormalizer()
    sample_entries = [
        ("nginx", '192.168.1.10 - - [02/Jan/2027:10:15:30 +0000] "POST /login HTTP/1.1" 401 128'),
        ("windows_auth", "2027-01-02T10:16:00Z EventID=4624 User=admin SrcIP=10.0.0.55 SrcPort=49812"),
        ("syslog", "Jan 2 17:10:00 fw01 sshd[1234]: Failed password for admin from 10.0.0.9 port 51234 ssh2"),
        ("custom_json", '{"ts": "2027-01-02T10:17:05Z", "op": "file_delete", "ok": true, "client_address": "172.16.0.4", "actor": "alice", "status": 200, "bytes": 64}'),
    ]

    normalized = normalizer.normalize_batch(sample_entries)
    df = normalizer.to_dataframe(normalized)
    print(df[["timestamp", "log_source", "event.category", "event.outcome", "source.ip", "user.name"]])
