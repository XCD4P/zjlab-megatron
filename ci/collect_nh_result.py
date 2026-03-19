#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List

from common import NhClient, dump_json, is_success, load_json, must_env


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Nanhu job logs and output final summary")
    parser.add_argument("--input", default="nh_ci_artifacts/poll.json")
    parser.add_argument("--summary", default="nh_ci_artifacts/summary.json")
    parser.add_argument("--log-dir", default="nh_ci_artifacts/logs")
    args = parser.parse_args()

    app_key = must_env("NH_APP_KEY")
    app_secret = must_env("NH_APP_SECRET")
    user_id = must_env("NH_USER_ID")
    base_url = must_env("NH_V5000_API_BASE")
    zone = os.environ.get("NH_ZONE", "V5000")

    poll_data = load_json(args.input)
    jobs: List[Dict[str, Any]] = poll_data.get("submitted_jobs") or []
    status_by_job: Dict[str, Dict[str, Any]] = poll_data.get("job_status") or {}

    client = NhClient(base_url=base_url, user_id=user_id, zone=zone)
    client.authenticate(app_key, app_secret)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    failed = False
    for job in jobs:
        job_id = job["job_id"]
        case_name = job["name"]
        status_entry = status_by_job.get(job_id, {})
        status = str(status_entry.get("status", "UNKNOWN"))
        detail = status_entry.get("detail", {})
        log_query = dict(job.get("log_query") or {})
        logs = client.get_job_logs(job_id, log_query)

        dump_json(log_dir / f"{case_name}_{job_id}_detail.json", detail)
        dump_json(log_dir / f"{case_name}_{job_id}_logs.json", logs)

        success = is_success(status)
        if not success:
            failed = True

        results.append(
            {
                "name": case_name,
                "job_id": job_id,
                "status": status,
                "success": success,
                "algorithm_id": poll_data.get("algorithm_id"),
            }
        )
        print(f"[COLLECT] case={case_name} job_id={job_id} status={status} success={success}")

    dump_json(args.summary, results)
    print(f"[COLLECT] saved summary to {args.summary}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
