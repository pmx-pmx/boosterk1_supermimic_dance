#!/usr/bin/env python3
"""Record a checkpoint manually or after a foreground training command exits."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


TOOLS = Path(__file__).resolve().parent
WORKSPACE = TOOLS.parent
MODEL = re.compile(r"model_(\d+)\.pt$")
SUPERMIMIC_FILES = {"actor.pt", "world_model.pt", "policy_motion.onnx"}
BACKEND_ORDER = ("isaac", "mjlab", "mujoco")


def absolute(value, base=WORKSPACE):
    return (base / Path(value).expanduser()).resolve()


def python_path(value):
    # The venv interpreter may be a symlink. Its entry path selects the venv.
    return str(WORKSPACE / Path(value).expanduser())


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(path):
    path = require_file(path)
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def model_files(directory):
    if directory.is_dir():
        for path in directory.iterdir():
            if path.is_file() and (path.name in SUPERMIMIC_FILES or MODEL.fullmatch(path.name)):
                yield path


def checkpoint_snapshot(directories):
    snapshot = {}
    for directory in directories:
        states = {}
        for path in model_files(directory):
            stat = path.stat()
            states[path.name] = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
        if states:
            snapshot[directory.resolve()] = states
    return snapshot


def after_training(args, profile, command):
    run_root = absolute(profile["run_root"])

    def snapshot():
        directories = [args.run_dir] if args.run_dir else sorted(run_root.glob("*/"))
        return checkpoint_snapshot(directories)

    before = snapshot()
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory = args.output_root / profile["name"] / "training_jobs" / tag
    directory.mkdir(parents=True, exist_ok=False)
    log_path = directory / "train.log"
    job_path = directory / "job.json"
    job = {"command": command, "cwd": str(Path.cwd()), "log": str(log_path),
           "status": "running", "recording_status": "pending"}
    write_json(job_path, job)
    print(f"Training log {log_path}", flush=True)
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    try:
        with log_path.open("wb") as log, subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                                            stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
            code = proc.wait()
    except (OSError, KeyboardInterrupt) as exc:
        write_json(job_path, {**job, "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                              "recording_status": "skipped", "error": str(exc)})
        raise
    job.update(status="failed" if code else "completed", exit_code=code,
               recording_status="skipped" if code else "pending")
    write_json(job_path, job)
    if code:
        print(f"Training exited with code {code}. See {log_path}", file=sys.stderr)
        return None, code if code > 0 else 128 - code, job_path
    changed = {}
    for directory, files in snapshot().items():
        old = before.get(directory, {})
        updated = sorted(name for name, signature in files.items() if old.get(name) != signature)
        if updated:
            changed[directory] = updated
    if len(changed) != 1:
        matches = ", ".join(str(path) for path in changed) or "none"
        write_json(job_path, {**job, "checkpoint_selection": "unresolved", "recording_status": "skipped",
                              "changed_run_dirs": list(map(str, changed))})
        raise ValueError(f"Expected one run with new or updated checkpoints, found {matches}. Use --run-dir for a specific run.")
    run_dir, updated = next(iter(changed.items()))
    write_json(job_path, {**job, "run_dir": str(run_dir), "updated_checkpoints": updated,
                          "recording_status": "skipped" if args.no_video else "pending"})
    return run_dir, 0, job_path


def latest_rl_checkpoint(run_dir):
    models = [(int(match[1]), path) for path in model_files(run_dir) if (match := MODEL.fullmatch(path.name))]
    if not models:
        raise FileNotFoundError(f"No model_<iteration>.pt in {run_dir}")
    return max(models)[1]


def run_backend(command, workdir, environment, log_path, timeout):
    print(f"Recording in {log_path.parent} (log: {log_path.name})", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(json.dumps(command) + "\n")
        log.flush()
        proc = subprocess.run(command, cwd=workdir, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    return proc.returncode


def render_environment(backend, args, out):
    env = os.environ.copy()
    cache = WORKSPACE / "cache/video_recording" / backend
    for key, target in {
        "XDG_CACHE_HOME": cache / "xdg-cache",
        "XDG_CONFIG_HOME": cache / "xdg-config",
        "XDG_DATA_HOME": cache / "xdg-data",
        "CUDA_CACHE_PATH": cache / "cuda-cache",
        "TMPDIR": out / "tmp",
    }.items():
        target.mkdir(parents=True, exist_ok=True)
        env[key] = str(target)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("OMP_NUM_THREADS", "4")
    if args.gpu is not None:
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu))
    if backend != "isaac" and sys.platform.startswith("linux"):
        env.setdefault("MUJOCO_GL", "egl")
    return cache, env


def find_wandb(run_dir, profile):
    try:
        timestamp = datetime.strptime(run_dir.name, "%Y-%m-%d_%H-%M-%S").strftime("%Y%m%d_%H%M%S")
    except ValueError:
        return None
    wandb_dir = absolute(profile["wandb_dir"])
    matches = sorted(wandb_dir.glob(f"*run-{timestamp}-*/run-*.wandb"))
    if len(matches) > 1:
        raise ValueError(f"Multiple W&B files match {run_dir.name}. Select one with --wandb.")
    return matches[0] if matches else None


def supermimic_inputs(args, profile, run_dir, needs_config):
    workdir = absolute(profile["supermimic_dir"])
    source = args.wandb or (find_wandb(run_dir, profile) if needs_config or not args.motion else None)
    config = {}
    if source:
        require_file(source)
        if source.suffix == ".json":
            config = json.loads(source.read_text(encoding="utf-8"))
        else:
            command = [python_path(profile["supermimic_python"]), str(TOOLS / "record_mjlab.py"), "config", str(source)]
            config = json.loads(subprocess.check_output(command, cwd=workdir, text=True, timeout=30))
    if needs_config and not config.get("runner_cfg"):
        raise ValueError("Missing SuperMimic runner configuration. Supply --wandb with the run's .wandb or config.json.")
    motion = args.motion
    if motion is None:
        stored = config.get("env_cfg", {}).get("commands", {}).get("motion", {}).get("motion_file")
        if isinstance(stored, list) and len(stored) == 1:
            stored = stored[0]
        if not isinstance(stored, str) or not stored:
            raise ValueError("Select a reference motion with --motion (one .npz file).")
        motion = absolute(stored, workdir)
    return require_file(motion), config, source


def record_isaac(args, settings, run_dir, output, env, cache, export_policy):
    task = args.task or settings["task"]
    checkpoint = args.checkpoint or latest_rl_checkpoint(run_dir)
    inputs = {"checkpoint": fingerprint(checkpoint)}
    motion = args.motion or (absolute(settings["motion"]) if settings.get("motion") else None)
    overrides = list(settings.get("overrides", []))
    if motion:
        inputs["motion"] = fingerprint(motion)
        overrides.append(f"env.commands.motion.motion_file={json.dumps(str(motion))}")
    overrides.append(f"hydra.run.dir={json.dumps(str(output / 'hydra'))}")
    workdir = absolute(settings["workdir"])
    steps = args.steps or settings.get("steps", 1100)
    if args.seconds is not None and args.seconds > 0 and args.steps is None:
        steps = math.ceil(args.seconds * settings["control_hz"])
    command = [str(TOOLS / "record_isaaclab.py"), "--task", task, "--task-module", settings["task_module"],
               "--agent", settings.get("agent", "rsl_rl_cfg_entry_point"), "--headless", "--steps", str(steps),
               "--output", str(output), "--width", str(settings.get("width", 1280)),
               "--height", str(settings.get("height", 720)), "--device", args.device or settings.get("device", "cuda:0")]
    if export_policy:
        command.append("--export-policy")
    if settings.get("portable_kit", True) and not any(char.isspace() for char in str(cache)):
        command += ["--kit_args", f"--portable --portable-root {cache / 'kit'}"]
    if "server_env" in settings:
        command = ["bash", "-c", 'source "$1" || exit; shift; exec "$PY" "$@"',
                   "isaac-video", str(require_file(absolute(settings["server_env"]))), *command]
    else:
        command = [python_path(settings["python"]), *command]
    code = run_backend(command + ["--checkpoint", str(checkpoint), *overrides], workdir, env,
                       output / "record.log", args.timeout)
    result = {"task": task, "requested_steps": steps, "inputs": inputs, "returncode": code}
    if (output / "rollout.json").is_file():
        result["rollout"] = json.loads((output / "rollout.json").read_text(encoding="utf-8"))
    return result


def record_mjlab(args, profile, settings, run_dir, output, env, motion, config, source):
    saved_cfg = output / "config.json"
    write_json(saved_cfg, config)
    task = args.task or settings["task"]
    inputs = {"actor": fingerprint(run_dir / "actor.pt"), "world_model": fingerprint(run_dir / "world_model.pt"),
              "motion": fingerprint(motion), "config": fingerprint(saved_cfg)}
    command = [python_path(profile["supermimic_python"]), str(TOOLS / "record_mjlab.py"), "record",
               "--run-dir", str(run_dir), "--motion", str(motion), "--config", str(saved_cfg), "--task", task,
               "--output", str(output), "--device", args.device or settings.get("device", "cuda:0"),
               "--seconds", str(args.seconds or 0), "--width", str(settings.get("width", 1280)),
               "--height", str(settings.get("height", 720)), "--fps", str(settings.get("fps", 25))]
    code = run_backend(command, absolute(profile["supermimic_dir"]), env, output / "record.log", args.timeout)
    result = {"task": task, "inputs": inputs, "wandb_source": str(source), "returncode": code}
    if (output / "rollout.json").is_file():
        result["rollout"] = json.loads((output / "rollout.json").read_text(encoding="utf-8"))
    return result


def record_mujoco(args, profile, settings, run_dir, output, env, motion):
    if settings["driver"] == "backflip":
        exports = sorted((output.parent / "isaac/exported").glob("*.pt"))
        policy = args.policy or (exports[0] if len(exports) == 1 else None)
        if policy is None:
            raise ValueError("Use the paired Isaac backend or provide --policy with a deployment TorchScript or ONNX file.")
        motion = args.motion or absolute(settings["motion"])
        inputs = {"policy": fingerprint(policy), "motion": fingerprint(motion)}
        command = [python_path(settings["python"]), str(TOOLS / "record_backflip_mujoco.py"),
                   "--evaluator", str(require_file(absolute(settings["evaluator"]))),
                   "--policy", str(policy), "--motion", str(motion), "--output-dir", str(output / "episodes"),
                   "--episodes", str(settings.get("episodes", 1)), "--width", str(settings.get("width", 640)),
                   "--height", str(settings.get("height", 360)), "--video-fps", str(settings.get("fps", 50))]
        command += list(settings.get("options", []))
        code = run_backend(command, absolute(settings["workdir"]), env, output / "record.log", args.timeout)
        result = {"inputs": inputs, "returncode": code, "policy_from_isaac_export": args.policy is None}
        summary = output / "episodes/summary.json"
        if summary.is_file():
            result["evaluation"] = json.loads(summary.read_text(encoding="utf-8"))["aggregate"]
        return result

    policy = args.policy or run_dir / "policy_motion.onnx"
    if policy.suffix.lower() != ".onnx":
        raise ValueError("SuperMimic native replay expects policy_motion.onnx.")
    xml = args.xml or absolute(settings["xml"])
    inputs = {"policy": fingerprint(policy), "motion": fingerprint(motion), "xml": fingerprint(xml)}
    command = [python_path(profile["supermimic_python"]), str(require_file(absolute(settings["play"]))),
               "--onnx", str(policy), "--motion", str(motion), "--xml", str(xml),
               "--seconds", str(args.seconds or 0), "--video", str(output / "mujoco.mp4")]
    command += list(settings.get("options", []))
    log_path = output / "record.log"
    code = run_backend(command, absolute(profile["supermimic_dir"]), env, log_path, args.timeout)
    summaries = [line for line in log_path.read_text(errors="replace").splitlines() if line.startswith("ran ")]
    result = {"inputs": inputs, "returncode": code}
    if summaries:
        result["evaluation"] = summaries[-1]
        result["verdict"] = summaries[-1].rsplit(" | ", 1)[-1]
    return result


def probe_video(path, root):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "stream=width,height,avg_frame_rate,duration,nb_frames", "-of", "json", str(path)],
                            capture_output=True, text=True, check=True, timeout=20)
    streams = json.loads(result.stdout)["streams"]
    if not streams or float(streams[0].get("duration", 0)) <= 0:
        raise ValueError(f"No playable video stream in {path}")
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, **streams[0]}


def require_updated_checkpoint(backend, settings, run_dir, args, updated):
    if backend == "isaac":
        required = {latest_rl_checkpoint(run_dir).name}
    elif backend == "mjlab":
        required = {"actor.pt", "world_model.pt"}
    elif settings["driver"] == "supermimic" and not args.policy:
        required = {"policy_motion.onnx"}
    else:
        return
    if required - updated:
        raise ValueError(f"Training did not update {', '.join(sorted(required - updated))} in {run_dir}")


def finish_recording(training_job, status, report=None):
    if training_job:
        job = json.loads(training_job.read_text(encoding="utf-8"))
        job["recording_status"] = status
        if report:
            job["recording_report"] = str(report)
        write_json(training_job, job)


def record_all(args, profile, run_dir, backends, training_job):
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    session = args.output_root / profile["name"] / run_dir.name / tag
    session.mkdir(parents=True, exist_ok=False)
    manifest_path = session / "recording.json"
    manifest = {"created_utc": tag, "run_dir": str(run_dir), "profile": str(args.profile),
                "profile_settings": profile["backends"], "requested_backends": backends, "backends": {}}
    if training_job:
        manifest["training_job"] = str(training_job)
        updated = set(json.loads(training_job.read_text(encoding="utf-8"))["updated_checkpoints"])
    write_json(manifest_path, manifest)
    print(f"Session {session}", flush=True)
    for name in backends:
        output = session / name
        output.mkdir()
        settings = profile["backends"][name]
        result = {"status": "running"}
        manifest["backends"][name] = result
        write_json(manifest_path, manifest)
        try:
            if training_job:
                require_updated_checkpoint(name, settings, run_dir, args, updated)
            cache, env = render_environment(name, args, output)
            if name == "isaac":
                export = "mujoco" in backends and not args.policy
                result.update(record_isaac(args, settings, run_dir, output, env, cache, export_policy=export))
            elif name == "mjlab":
                motion, config, source = supermimic_inputs(args, profile, run_dir, needs_config=True)
                result.update(record_mjlab(args, profile, settings, run_dir, output, env, motion, config, source))
            else:
                motion = None
                if settings["driver"] == "supermimic":
                    motion, _, _ = supermimic_inputs(args, profile, run_dir, needs_config=False)
                elif not args.policy and manifest["backends"].get("isaac", {}).get("status") == "failed":
                    raise ValueError("Paired MuJoCo playback requires a successful Isaac recording or --policy.")
                result.update(record_mujoco(args, profile, settings, run_dir, output, env, motion))
            videos = [probe_video(path, session) for path in sorted(output.rglob("*.mp4"))]
            result["videos"] = videos
            for info in result["inputs"].values():
                if sha256(Path(info["path"])) != info["sha256"]:
                    raise ValueError(f"Recording input changed: {info['path']}")
            if result["returncode"] or not videos:
                raise ValueError(f"Recorder exit {result['returncode']}, valid videos: {len(videos)}. See {output / 'record.log'}.")
            result["status"] = "recorded"
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            result.update(status="failed", error=str(exc))
            print(f"{name}: {exc}", file=sys.stderr)
        except KeyboardInterrupt:
            result["status"] = "interrupted"
            raise
        finally:
            write_json(manifest_path, manifest)
            if result["status"] == "interrupted":
                finish_recording(training_job, "interrupted", manifest_path)
    print(f"Report {manifest_path}", flush=True)
    failed = any(report["status"] != "recorded" for report in manifest["backends"].values())
    finish_recording(training_job, "failed" if failed else "completed", manifest_path)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "after"))
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--backend", action="append", choices=BACKEND_ORDER, help="Repeat to select multiple backends. Defaults to all in profile.")
    parser.add_argument("--run-dir", type=Path, help="Checkpoint directory; for after, optional exact destination.")
    parser.add_argument("--checkpoint", type=Path, help="Isaac RSL-RL .pt checkpoint (manual recording).")
    parser.add_argument("--policy", type=Path, help="Override native MuJoCo deployment policy.")
    parser.add_argument("--motion", type=Path, help="Override the reference .npz.")
    parser.add_argument("--wandb", type=Path, help="SuperMimic run .wandb or archived wandb/config.json.")
    parser.add_argument("--xml", type=Path, help="Override the native SuperMimic model XML.")
    parser.add_argument("--task", help="Override the Isaac or mjlab task ID.")
    parser.add_argument("--gpu", type=int, help="Physical CUDA GPU index. The child then uses cuda:0.")
    parser.add_argument("--device", help="Isaac or mjlab inference device within the visible GPU set.")
    parser.add_argument("--seconds", type=float, help="Playback duration. 0 plays all of a SuperMimic motion.")
    parser.add_argument("--steps", type=int, help="Isaac simulation steps; takes precedence over --seconds.")
    parser.add_argument("--output-root", type=Path, default=WORKSPACE / "recordings")
    parser.add_argument("--timeout", type=int, default=900, help="Timeout for each recording backend in seconds.")
    parser.add_argument("--no-video", action="store_true", help="Keep the training log without recording a video after training.")
    tokens = sys.argv[1:]
    boundary = tokens.index("--") if "--" in tokens else len(tokens)
    command = tokens[boundary + 1:]
    args = parser.parse_args(tokens[:boundary])
    if (args.mode == "after") != bool(command):
        parser.error("Use 'after ... -- <foreground training command>' or 'record ...' without a command.")
    if args.mode == "after" and args.checkpoint:
        parser.error("--checkpoint is for manual recording; use --run-dir with 'after'.")
    if args.no_video and args.mode != "after":
        parser.error("--no-video requires 'after'.")
    if args.timeout < 1 or (args.steps is not None and args.steps < 1) or (args.gpu is not None and args.gpu < 0):
        parser.error("Check --timeout, --steps, and --gpu for valid positive values (GPU may be 0).")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds < 0):
        parser.error("--seconds must be finite and nonnegative.")
    for attr in ("profile", "run_dir", "checkpoint", "policy", "motion", "wandb", "xml", "output_root"):
        value = getattr(args, attr)
        if value is not None:
            setattr(args, attr, value.expanduser().resolve())
    if args.mode == "record" and not shutil.which("ffprobe"):
        parser.error("Install ffprobe (provided by FFmpeg) before recording.")
    training_job = None
    try:
        profile = json.loads(args.profile.read_text(encoding="utf-8"))
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", profile["name"]):
            raise ValueError("Profile name must be a directory name without spaces or slashes.")
        requested = set(args.backend or profile["backends"])
        if not requested or requested - (profile["backends"].keys() & set(BACKEND_ORDER)):
            raise ValueError("Selected backend is not defined by the profile.")
        backends = [backend for backend in BACKEND_ORDER if backend in requested]
        if command:
            run_dir, code, training_job = after_training(args, profile, command)
            if code or args.no_video:
                return code
        else:
            run_dir = args.run_dir or (args.checkpoint.parent if args.checkpoint else None)
            if not run_dir or not run_dir.is_dir():
                raise ValueError("Select an existing --run-dir or an Isaac --checkpoint.")
        return record_all(args, profile, run_dir, backends, training_job)
    except (OSError, ValueError, KeyError) as exc:
        finish_recording(training_job, "failed")
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
