"""Export the logs, metrics and videos of finished Nailong jobs for publication."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
RECORDINGS = WORKSPACE / "recordings/nailong"
JOBS = RECORDINGS / "training_jobs"
WANDB = WORKSPACE / "supermimic/wandb"
CHECKPOINTS = WORKSPACE / "supermimic/logs/SuperMimic-GenCoord-K1"
JOB_ID = re.compile(r"\d{8}T\d{6}\.\d{6}Z")
TERMINAL_RECORDINGS = {"completed", "failed", "interrupted", "skipped"}
TERMINAL_BACKENDS = {"recorded", "failed", "interrupted"}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
TOKENS = re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{28,}|github_pat_[A-Za-z0-9_]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{28,})")
CREDENTIALS = re.compile(
    rb"(?i)(\b(?:WANDB_API_KEY|GITHUB_TOKEN|GH_TOKEN|AWS_SECRET_ACCESS_KEY|OPENAI_API_KEY|password|access_token)"
    rb"\b[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9+/=_-]{15,}"
)
PRIVATE_KEY = re.compile(rb"-----BEGIN [^\r\n]*PRIVATE KEY-----.*?-----END [^\r\n]*PRIVATE KEY-----", re.DOTALL)


def redact(data):
    data = PRIVATE_KEY.sub(b"[redacted private key]", data)
    data = re.sub(rb"(https?://)[^\s/:@]+:[^\s/@]+@", rb"\1[redacted]@", data)
    return CREDENTIALS.sub(rb"\1[redacted]", TOKENS.sub(b"[redacted]", data))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def contained(path, root):
    path = Path(path).resolve()
    path.relative_to(root.resolve())
    return path


def ready_jobs():
    reports = {}
    for path in sorted(RECORDINGS.glob("*/*/recording.json")):
        report = read_json(path)
        if report.get("training_job"):
            reports[Path(report["training_job"]).resolve()] = path
    for path in sorted(JOBS.glob("*/job.json")):
        tag = path.parent.name
        job = read_json(path)
        if not JOB_ID.fullmatch(tag) or job.get("status") not in {"completed", "failed", "interrupted"}:
            continue
        if job.get("recording_status") in TERMINAL_RECORDINGS:
            report = contained(job["recording_report"], RECORDINGS) if job.get("recording_report") else None
        else:
            # A complete report also covers runs made before job finalization was added.
            report = reports.get(path.resolve())
            if job["status"] == "completed":
                data = read_json(report) if report else {}
                backends = data.get("backends", {})
                if not backends or set(backends) != set(data.get("requested_backends", data.get("profile_settings", {}))):
                    continue
                if any(result.get("status") not in TERMINAL_BACKENDS for result in backends.values()):
                    continue
        yield tag, job, report


def offline_history(path):
    from wandb.proto.wandb_internal_pb2 import Record
    from wandb.sdk.internal.datastore import DataStore

    config, rows = {}, []
    dataset = DataStore()
    dataset.open_for_scan(str(path))
    try:
        while (buffer := dataset.scan_data()) is not None:
            record = Record.FromString(buffer)
            if record.HasField("run"):
                config.update({item.key: json.loads(item.value_json) for item in record.run.config.update
                               if item.key in {"env_cfg", "runner_cfg"}})
            if record.HasField("history"):
                numbers = {}
                for item in record.history.item:
                    value = json.loads(item.value_json)
                    if isinstance(value, (int, float)) and math.isfinite(value):
                        numbers[item.key or ".".join(item.nested_key)] = value
                if "_step" in numbers:
                    rows.append(numbers)
    finally:
        dataset.close()
    return config, rows


def write_csv(rows, log_interval):
    file = io.StringIO(newline="")
    fields = sorted(set().union(*(row.keys() for row in rows)) - {"_step"})
    writer = csv.DictWriter(file, fieldnames=["training_iteration", "_step", *fields])
    writer.writeheader()
    for row in rows:
        writer.writerow({"training_iteration": row["_step"] * log_interval, **row})
    return file.getvalue().encode("utf-8")


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def export_job(tag, job, report_path):
    log = JOBS / tag / "train.log"
    console = log.read_bytes() if log.is_file() else b""
    text = ANSI.sub("", console.decode("utf-8", errors="replace"))
    report = read_json(report_path) if report_path else {}
    if report and Path(report["training_job"]).resolve() != (JOBS / tag / "job.json").resolve():
        raise ValueError(f"Recording report belongs to another job: {report_path}")
    results = report.get("backends", {})
    mjlab, mujoco = results.get("mjlab", {}), results.get("mujoco", {})
    stamp = None
    if job.get("run_dir"):
        stamp = contained(job["run_dir"], CHECKPOINTS).name
    else:
        match = re.search(r"Logging to logs/SuperMimic-GenCoord-K1/(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})", text)
        stamp = match[1] if match else None
    wandb_path = None
    if stamp:
        time_key = datetime.strptime(stamp, "%Y-%m-%d_%H-%M-%S").strftime("%Y%m%d_%H%M%S")
        matches = list(WANDB.glob(f"*run-{time_key}-*/run-*.wandb"))
        if len(matches) == 1:
            wandb_path = contained(matches[0], WANDB)
    config, history = {}, []
    metrics_error = None
    if wandb_path:
        try:
            config, history = offline_history(wandb_path)
        except (AssertionError, ImportError, OSError, ValueError) as exc:
            metrics_error = str(exc)
    runner = config.get("runner_cfg", {})
    env = config.get("env_cfg", {})
    label = re.search(r"Run name:\s*([^\n]+)", text)
    run_name = runner.get("run_name") or (label[1].strip() if label else "nailong")
    version = re.sub(r"^k1_nailong_laugh_", "", run_name)
    variant = re.sub(r"[^a-zA-Z0-9_.-]+", "-", version).strip(".-_")[:70] or "nailong"
    run_id = f"{tag}_{variant}"
    started = datetime.strptime(tag, "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc)
    maximum = runner.get("max_iterations")
    checkpoint = maximum - 1 if isinstance(maximum, int) and job.get("status") == "completed" and job.get("run_dir") else None
    files = {"reports/training_job.json": json_bytes(job)}
    videos = []
    if console:
        files["train.log"] = console
    if config:
        files["wandb/config.json"] = json_bytes(config)
    if history:
        files["metrics.csv"] = write_csv(history, runner.get("log_interval", 10))
    if report:
        files["reports/recording.json"] = report_path.read_bytes()
        for name in ("mjlab", "mujoco"):
            for filename in ("record.log", "rollout.json"):
                source = report_path.parent / name / filename
                if source.is_file():
                    files[f"reports/{name}/{filename}"] = contained(source, report_path.parent).read_bytes()
            for video in results.get(name, {}).get("videos", []):
                source = contained(report_path.parent / video["path"], report_path.parent / name)
                if source.suffix != ".mp4":
                    raise ValueError(f"Expected an MP4: {source}")
                data = source.read_bytes()
                if len(data) != video["bytes"]:
                    raise ValueError(f"Video changed after recording: {source}")
                destination = f"videos/{name}/{source.name}"
                files[destination] = data
                videos.append({**video, "file": destination, "source": str(source.relative_to(WORKSPACE)),
                               "kind": "mjlab_training_environment" if name == "mjlab" else "native_mujoco",
                               "checkpoint_iteration": checkpoint, "sha256": hashlib.sha256(data).hexdigest()})
    row = {
        "id": run_id, "job_id": tag, "version": version, "started_at_utc": started.isoformat(),
        "started_at": started.astimezone(timezone(timedelta(hours=8))).isoformat(), "status": job["status"],
        "task": mjlab.get("task") or "SuperMimic-GenCoord-K1", "runner_name": run_name,
        "motion": env.get("commands", {}).get("motion", {}).get("motion_file"),
        "num_envs": env.get("scene", {}).get("num_envs"), "configured_training_iterations": maximum,
        "latest_saved_checkpoint_iteration": checkpoint, "checkpoint_is_partial": job["status"] != "completed",
        "remote_checkpoint_dir": job.get("run_dir"), "actor_sha256": mjlab.get("inputs", {}).get("actor", {}).get("sha256"),
        "policy_motion_sha256": mujoco.get("inputs", {}).get("policy", {}).get("sha256"),
        "wandb_id": wandb_path.stem.removeprefix("run-") if wandb_path else None,
        "remote_wandb": str(wandb_path) if wandb_path else None, "raw_log": str(log.relative_to(WORKSPACE)) if console else None,
        "history": {"count": len(history), "log_interval": runner.get("log_interval"),
                    "last_numeric_metrics": history[-1] if history else None, "error": metrics_error},
        "recording_status": job.get("recording_status") or ("completed" if report else "skipped"),
        "videos": videos, "sim2sim_verdict": mujoco.get("verdict"),
    }
    files["run.json"] = json_bytes(row)
    with zipfile.ZipFile(sys.stdout.buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        for name, data in sorted(files.items()):
            bundle.writestr(f"{run_id}/{name}", data if name.endswith(".mp4") else redact(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", help="UTC training job ID to export. Omit it to list finished jobs.")
    args = parser.parse_args()
    jobs = list(ready_jobs())
    if not args.job:
        print(json.dumps([tag for tag, _, _ in jobs]))
        return
    for tag, job, report in jobs:
        if tag == args.job:
            export_job(tag, job, report)
            return
    parser.error(f"No finished job matching {args.job}")


if __name__ == "__main__":
    main()
