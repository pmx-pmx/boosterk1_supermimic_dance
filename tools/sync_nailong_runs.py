"""Publish finished Nailong runs using the local GitHub credential helper."""

import argparse
import base64
import csv
import io
import json
import logging
import os
import re
import shlex
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path, PurePosixPath


WORKSPACE = Path(__file__).resolve().parents[1]
REMOTE = "/home/cx/k1_supermimic_ws"
HOST = "192.168.9.11"
REPOSITORY = "pmx-pmx/boosterk1_supermimic_dance"
BRANCH = "main"
ARCHIVE = "runs/nailong"
BEGIN = "<!-- nailong-training-sync -->"
END = "<!-- /nailong-training-sync -->"
RUN_COLUMNS = (
    "id", "version", "started_at", "started_at_utc", "status", "runner_name", "num_envs",
    "configured_training_iterations", "latest_saved_checkpoint_iteration", "wandb_id", "raw_log", "primary_video",
)


def command(args, data=None, timeout=60):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"}
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    result = subprocess.run(args, input=data, capture_output=True, env=env, timeout=timeout, **options)
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{Path(args[0]).name} exited {result.returncode}: {detail[-1200:]}")
    return result.stdout


def on_training_host(ssh, *args):
    python = f"{REMOTE}/supermimic/.venv/bin/python"
    script = f"{REMOTE}/tools/export_nailong_run.py"
    remote = shlex.join(["env", "PYTHONDONTWRITEBYTECODE=1", python, script, *args])
    return command([ssh, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=15", HOST, remote])


class GitHub:
    def __init__(self, git):
        request = b"protocol=https\nhost=github.com\n\n"
        result = command([git, "-c", "credential.interactive=never", "credential", "fill"], request, timeout=15)
        entries = dict(line.split("=", 1) for line in result.decode("utf-8").splitlines() if "=" in line)
        token = entries.get("password")
        if not token:
            raise ValueError("GitHub authentication is missing from the local Git credential helper")
        self.headers = {"User-Agent": "nailong-training-sync", "Authorization": f"Bearer {token}",
                        "Accept": "application/vnd.github+json", "Cache-Control": "no-cache"}

    def request(self, endpoint, method="GET", body=None):
        url = f"https://api.github.com/repos/{REPOSITORY}/{endpoint}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(url, data=data, method=method,
                                         headers={**self.headers, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            response = exc.read(4096)
            try:
                detail = json.loads(response).get("message", exc.reason)
            except ValueError:
                detail = exc.reason
            raise RuntimeError(f"GitHub {method} {endpoint}: HTTP {exc.code} {detail}") from None

    def head(self):
        return self.request(f"git/ref/heads/{BRANCH}")["object"]["sha"]

    def file(self, path, commit):
        endpoint = f"contents/{urllib.parse.quote(path)}?ref={commit}"
        return base64.b64decode(self.request(endpoint)["content"])

    def publish(self, parent, files, message):
        if self.head() != parent:
            raise RuntimeError(f"GitHub {BRANCH} changed during export. The next sync can use the new head.")
        base = self.request(f"git/commits/{parent}")["tree"]["sha"]
        def upload(item):
            path, data = item
            blob = self.request("git/blobs", "POST", {"content": base64.b64encode(data).decode("ascii"),
                                                       "encoding": "base64"})["sha"]
            mode = "100755" if path == "train_nailong_laugh_v8.sh" else "100644"
            return {"path": path, "mode": mode, "type": "blob", "sha": blob}

        with ThreadPoolExecutor(max_workers=4) as pool:
            tree = list(pool.map(upload, sorted(files.items())))
        tree_sha = self.request("git/trees", "POST", {"base_tree": base, "tree": tree})["sha"]
        commit = self.request("git/commits", "POST", {"message": message, "tree": tree_sha, "parents": [parent]})["sha"]
        updated = self.request(f"git/refs/heads/{BRANCH}", "PATCH", {"sha": commit, "force": False})
        if updated["object"]["sha"] != commit:
            raise RuntimeError("GitHub did not confirm the published commit")
        return commit


def export_files(ssh, job):
    if not re.fullmatch(r"\d{8}T\d{6}\.\d{6}Z", job):
        raise ValueError(f"Invalid job ID: {job}")
    payload = on_training_host(ssh, "--job", job)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        clean = [PurePosixPath(name) for name in names]
        if any(p.is_absolute() or ".." in p.parts or len(p.parts) < 2 or "\\" in n for n, p in zip(names, clean)):
            raise ValueError(f"Unsafe path in archive for {job}")
        run_ids = {p.parts[0] for p in clean}
        if len(run_ids) != 1 or not next(iter(run_ids)).startswith(job + "_") or len(set(names)) != len(names):
            raise ValueError(f"Unexpected run directory for {job}")
        run_id = next(iter(run_ids))
        row = json.loads(archive.read(f"{run_id}/run.json"))
        if row.get("job_id") != job or row.get("id") != run_id:
            raise ValueError(f"Export metadata does not match {job}")
        return row, {f"{ARCHIVE}/{name}": archive.read(name) for name in names}


def primary_video(run):
    return next((video["file"] for video in run.get("videos", []) if video.get("kind") == "mjlab_training_environment"), "")


def update_archive(index, readme, new_runs):
    runs = index["runs"] + new_runs
    runs.sort(key=lambda run: run["started_at_utc"])
    videos = [video for run in runs for video in run.get("videos", [])]
    completed = sum(run["status"].startswith("completed") for run in runs)
    index.update(runs=runs, count=len(runs), completed=completed, failed=len(runs) - completed,
                 video_file_count=len(videos), unique_video_count=len({video["sha256"] for video in videos}))
    file = io.StringIO(newline="")
    writer = csv.DictWriter(file, fieldnames=RUN_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for run in runs:
        writer.writerow({**run, "primary_video": primary_video(run)})

    updated = (
        f"当前已归档 **{len(runs)} 次 Nailong 训练**，其中 **{completed} 次完成，{len(runs) - completed} 次失败或中断**。"
        "以下时间为训练机时间（UTC+8）。"
    )
    readme = re.sub(r"(?m)^(?:截至 .*?次 Nailong 训练启动.*|当前已归档 .*?次 Nailong 训练.*)$", lambda _: updated, readme, count=1)
    lines = [BEGIN, "## 后续训练", "",
             "| 启动时间 | 版本 | 状态 | 保存轮次 | 日志 | 训练环境 | 原生 MuJoCo |",
             "| --- | --- | --- | ---: | --- | --- | --- |"]
    status = {"completed": "完成", "failed": "失败", "interrupted": "中断"}
    for run in reversed(runs):
        if not run.get("job_id"):
            continue
        run_id = run["id"]
        date = datetime.fromisoformat(run["started_at"]).strftime("%m-%d %H:%M:%S")
        name = run["version"].replace("|", "-").replace("\n", " ")
        video_paths = {item["kind"]: item["file"] for item in run.get("videos", [])}
        mjlab = f"[MP4]({run_id}/{video_paths['mjlab_training_environment']})" if "mjlab_training_environment" in video_paths else "—"
        mujoco = f"[MP4]({run_id}/{video_paths['native_mujoco']})" if "native_mujoco" in video_paths else "—"
        log = f"[日志]({run_id}/train.log)" if run.get("raw_log") else "—"
        checkpoint = run["latest_saved_checkpoint_iteration"]
        lines.append(f"| {date} | [{name}]({run_id}/run.json) | {status[run['status']]} | "
                     f"{checkpoint if checkpoint is not None else '—'} | {log} | {mjlab} | {mujoco} |")
    lines.append(END)
    section = "\n".join(lines)
    if BEGIN in readme:
        readme = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _: section, readme, flags=re.DOTALL)
    else:
        readme = readme.rstrip() + "\n\n" + section + "\n"
    return {f"{ARCHIVE}/index.json": (json.dumps(index, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            f"{ARCHIVE}/runs.csv": file.getvalue().encode("utf-8-sig"),
            f"{ARCHIVE}/README.md": readme.encode("utf-8")}


def mirror(files):
    for relative, data in files.items():
        if not relative.startswith(f"{ARCHIVE}/"):
            continue
        path = WORKSPACE / relative
        path.resolve().relative_to(WORKSPACE)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary.write(data)
        Path(temporary.name).replace(path)


def sync(ssh="ssh", git="git", extra_files=None):
    jobs = json.loads(on_training_host(ssh))
    if not jobs and not extra_files:
        logging.info("No finished runs")
        return None
    repo = GitHub(git)
    head = repo.head()
    index = json.loads(repo.file(f"{ARCHIVE}/index.json", head))
    published = {run.get("job_id") for run in index["runs"]}
    new_runs, files = [], dict(extra_files or {})
    for job in jobs:
        if job in published:
            continue
        row, artifacts = export_files(ssh, job)
        new_runs.append(row)
        files.update(artifacts)
    if not files:
        logging.info("No new runs; checked %s finished job(s) against GitHub", len(jobs))
        return None
    if new_runs:
        readme = repo.file(f"{ARCHIVE}/README.md", head).decode("utf-8")
        files.update(update_archive(index, readme, new_runs))
    message = f"Sync {len(new_runs)} Nailong training run(s)"
    if extra_files:
        message += " and training sync tools"
    commit = repo.publish(head, files, message)
    logging.info("Published %s new run(s) to %s/%s at %s", len(new_runs), REPOSITORY, BRANCH, commit)
    mirror(files)
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh", default="ssh")
    parser.add_argument("--git", default="git")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=args.log, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        sync(args.ssh, args.git)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired, zipfile.BadZipFile) as exc:
        logging.error("Training sync interrupted: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
