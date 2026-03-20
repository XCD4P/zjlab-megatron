#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path
from typing import Any, Dict, List

from common import NhApiError, NhClient, dump_json, load_json, must_env


def _resolve_algorithm_id(client: NhClient, config: Dict[str, Any], timestamp: str) -> str:
    env_algorithm_id = os.environ.get("NH_ALGORITHM_ID", "").strip()
    if env_algorithm_id:
        return env_algorithm_id

    algorithm_cfg = config.get("algorithm", {})
    existing_algorithm_id = str(algorithm_cfg.get("existing_algorithm_id", "")).strip()
    if existing_algorithm_id:
        return existing_algorithm_id

    payload = copy.deepcopy(algorithm_cfg.get("create_payload") or {})
    if not payload:
        raise NhApiError(
            "No algorithm id configured. Set NH_ALGORITHM_ID or tests/configs file algorithm.existing_algorithm_id "
            "or algorithm.create_payload."
        )
    payload.setdefault("name", f"ci-algo-{os.environ.get('CI_PIPELINE_ID', 'local')}-{timestamp}")
    return client.create_algorithm(payload)


def _render_vars(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _render_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_render_vars(v) for v in obj]
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    return obj


def _validate_job_payload(case_name: str, payload: Dict[str, Any]) -> None:
    required_top_level = ["algorithmImageUrl", "jobType", "resource", "startCmd"]
    missing_top_level = [k for k in required_top_level if not payload.get(k)]
    if missing_top_level:
        raise NhApiError(f"Case '{case_name}' missing required fields: {', '.join(missing_top_level)}")

    resource = payload.get("resource") if isinstance(payload.get("resource"), dict) else {}
    required_resource = ["projectUuid", "subMissionName", "computeSpecUuid", "computeSpecName", "workerNum"]
    missing_resource = [k for k in required_resource if not resource.get(k)]
    if missing_resource:
        raise NhApiError(f"Case '{case_name}' resource missing required fields: {', '.join(missing_resource)}")

    has_git_repo = bool(payload.get("gitRepoInfo"))
    has_algo_oss = bool(payload.get("algoOssVolume"))
    if has_git_repo and has_algo_oss:
        raise NhApiError(
            f"Case '{case_name}' should only configure one algorithm code source: gitRepoInfo or algoOssVolume."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit Nanhu jobs for all configured test cases")
    parser.add_argument("--config", default="tests/configs/nh_jobs.json")
    parser.add_argument("--output", default="nh_ci_artifacts/submit.json")
    args = parser.parse_args()

    app_key = must_env("NH_APP_KEY")
    app_secret = must_env("NH_APP_SECRET")
    user_id = must_env("NH_USER_ID")
    base_url = must_env("NH_V5000_API_BASE")
    zone = os.environ.get("NH_ZONE", "V5000")

    config = load_json(args.config)
    config = _render_vars(config)
    cases: List[Dict[str, Any]] = config.get("cases") or []
    if not cases:
        raise NhApiError(f"No test case found in {args.config}")

    client = NhClient(base_url=base_url, user_id=user_id, zone=zone)
    client.authenticate(app_key, app_secret)
    timestamp = str(int(time.time()))

    algorithm_id = _resolve_algorithm_id(client, config, timestamp)

    submitted: List[Dict[str, Any]] = []
    for case in cases:
        case_name = case["name"]
        job_payload = copy.deepcopy(case["job_payload"])
        if "algorithmId" not in job_payload and "algorithmUuid" not in job_payload:
            job_payload["algorithmId"] = algorithm_id
        job_payload.setdefault("name", f"ci-{case_name}-{os.environ.get('CI_JOB_ID', 'local')}-{timestamp}")
        _validate_job_payload(case_name, job_payload)

        job_id = client.create_job(job_payload)
        submitted.append(
            {
                "name": case_name,
                "job_id": job_id,
                "job_payload": job_payload,
                "log_query": case.get("log_query", {}),
            }
        )
        print(f"[SUBMIT] case={case_name}, algorithm_id={algorithm_id}, job_id={job_id}")

    output = {
        "config": str(Path(args.config)),
        "algorithm_id": algorithm_id,
        "submitted_jobs": submitted,
        "submitted_at": timestamp,
    }
    dump_json(args.output, output)
    print(f"[SUBMIT] saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
