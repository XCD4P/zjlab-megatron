#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import time
from typing import Any, Dict, List

from common import NhApiError, NhClient, dump_json, extract_status, is_terminal, must_env, load_json


DEFAULT_POLL_SECONDS = 30
DEFAULT_TIMEOUT_SECONDS = 4 * 60 * 60


def main() -> int:
    parser = argparse.ArgumentParser(description="Poll Nanhu job status until all jobs are terminal")
    parser.add_argument("--input", default="nh_ci_artifacts/submit.json")
    parser.add_argument("--output", default="nh_ci_artifacts/poll.json")
    args = parser.parse_args()

    app_key = must_env("NH_APP_KEY")
    app_secret = must_env("NH_APP_SECRET")
    user_id = must_env("NH_USER_ID")
    base_url = must_env("NH_V5000_API_BASE")
    zone = os.environ.get("NH_ZONE", "V5000")

    poll_seconds = int(os.environ.get("NH_POLL_SECONDS", str(DEFAULT_POLL_SECONDS)))
    timeout_seconds = int(os.environ.get("NH_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))

    submit_data = load_json(args.input)
    jobs: List[Dict[str, Any]] = submit_data.get("submitted_jobs") or []
    if not jobs:
        raise NhApiError(f"No submitted jobs found in {args.input}")

    client = NhClient(base_url=base_url, user_id=user_id, zone=zone)
    client.authenticate(app_key, app_secret)

    status_by_job_id: Dict[str, Dict[str, Any]] = {
        job["job_id"]: {"name": job["name"], "status": "UNKNOWN", "detail": {}} for job in jobs
    }

    deadline = time.time() + timeout_seconds
    pending = set(status_by_job_id.keys())
    while pending and time.time() < deadline:
        for job in jobs:
            job_id = job["job_id"]
            if job_id not in pending:
                continue
            detail = client.get_job_detail(job_id)
            status = extract_status(detail)
            status_by_job_id[job_id] = {"name": job["name"], "status": status, "detail": detail}
            print(f"[POLL] case={job['name']} job_id={job_id} status={status}")
            if is_terminal(status):
                pending.remove(job_id)

        if pending:
            time.sleep(poll_seconds)

    if pending:
        pending_ids = ",".join(sorted(pending))
        raise NhApiError(f"Polling timeout, unfinished jobs: {pending_ids}")

    output = {
        "algorithm_id": submit_data.get("algorithm_id"),
        "submitted_jobs": jobs,
        "job_status": status_by_job_id,
    }
    dump_json(args.output, output)
    print(f"[POLL] saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
