#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

TERMINAL_STATUS = {"SUCCESS", "SUCCEEDED", "FAILED", "CANCELLED", "STOPPED", "KILLED", "ERROR", "FINISHED"}
SUCCESS_STATUS = {"SUCCESS", "SUCCEEDED", "COMPLETED", "FINISHED"}


class NhApiError(RuntimeError):
    pass


@dataclass
class NhClient:
    base_url: str
    user_id: str
    zone: str
    token: Optional[str] = None

    def request(
        self,
        method: str,
        path: str,
        *,
        query: Optional[Dict[str, Any]] = None,
        payload: Optional[Dict[str, Any]] = None,
        token_required: bool = True,
    ) -> Dict[str, Any]:
        url = self.base_url.rstrip("/") + path
        if query:
            cleaned = {k: v for k, v in query.items() if v not in (None, "")}
            if cleaned:
                url += "?" + urllib.parse.urlencode(cleaned)

        headers = {"Content-Type": "application/json"}
        if self.zone:
            headers["Zone"] = self.zone
        if token_required:
            if not self.token:
                raise NhApiError("accessToken is missing")
            headers["accessToken"] = self.token

        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url=url, method=method.upper(), headers=headers, data=data)

        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                text = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise NhApiError(f"HTTP {exc.code} calling {url}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise NhApiError(f"Network error calling {url}: {exc}") from exc

        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise NhApiError(f"Non-JSON response from {url}: {text[:400]}") from exc

    def authenticate(self, app_key: str, app_secret: str) -> str:
        response = self.request(
            "POST",
            "/api/open/credentials",
            payload={"appKey": app_key, "appSecret": app_secret},
            token_required=False,
        )
        ensure_success(response, "auth")
        token = ((response.get("data") or {}).get("accessToken"))
        if not token:
            raise NhApiError(f"Auth response missing accessToken: {response}")
        self.token = token
        return token

    def create_algorithm(self, payload: Dict[str, Any]) -> str:
        response = self.request(
            "POST",
            "/api/open/dros-ic-platform/open-job/algorithms",
            query={"userId": self.user_id},
            payload=payload,
        )
        ensure_success(response, "create algorithm")
        algo_id = response.get("data")
        if not algo_id:
            raise NhApiError(f"Create algorithm response missing data: {response}")
        return str(algo_id)

    def create_job(self, payload: Dict[str, Any]) -> str:
        response = self.request(
            "POST",
            "/api/open/dros-ic-platform/open-job/v3/create",
            query={"userId": self.user_id},
            payload=payload,
        )
        ensure_success(response, "create job")
        data = response.get("data")
        if isinstance(data, dict):
            for key in ("jobId", "id", "taskId"):
                value = data.get(key)
                if value:
                    return str(value)
        if isinstance(data, (str, int)):
            return str(data)
        raise NhApiError(f"Create job response missing id: {response}")

    def get_job_detail(self, job_id: str) -> Dict[str, Any]:
        return self.request(
            "GET",
            "/api/open/dros-ic-platform/open-job/v2/detail",
            query={"userId": self.user_id, "id": job_id},
        )

    def get_job_logs(self, job_id: str, extra_query: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        query = {"userId": self.user_id, "jobId": job_id}
        if extra_query:
            query.update(extra_query)
        return self.request("GET", "/api/open/job-service/log/info", query=query)


def ensure_success(response: Dict[str, Any], action: str) -> None:
    code = str(response.get("code", ""))
    if code not in {"0", "200"}:
        raise NhApiError(f"{action} failed: {response}")


def must_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise NhApiError(f"Missing required env: {name}")
    return value


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def extract_status(detail_response: Dict[str, Any]) -> str:
    data = detail_response.get("data") if isinstance(detail_response, dict) else None
    candidates: List[str] = []
    if isinstance(data, dict):
        for key in ("status", "jobStatus", "state", "phase"):
            value = data.get(key)
            if value:
                candidates.append(str(value).upper())
    for key in ("status", "jobStatus", "state", "phase"):
        value = detail_response.get(key) if isinstance(detail_response, dict) else None
        if value:
            candidates.append(str(value).upper())
    return candidates[0] if candidates else "UNKNOWN"


def is_terminal(status: str) -> bool:
    up = status.upper()
    if up in TERMINAL_STATUS:
        return True
    return any(k in up for k in ("SUCC", "FAIL", "CANCEL", "STOP", "KILL", "ERROR", "FINISH"))


def is_success(status: str) -> bool:
    up = status.upper()
    return up in SUCCESS_STATUS or "SUCC" in up
