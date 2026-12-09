"""Run the installed K1 evaluator with an explicit policy and reference motion."""

import argparse
import importlib.util
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    args, evaluator_args = parser.parse_known_args()
    if args.policy.suffix.lower() not in {".pt", ".onnx"}:
        parser.error("The deployment policy must be TorchScript (.pt) or ONNX (.onnx).")

    spec = importlib.util.spec_from_file_location("k1_backflip_video_evaluator", args.evaluator)
    evaluator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = evaluator
    spec.loader.exec_module(evaluator)
    config_type = evaluator.K1BackflipControllerCfg
    policy_module = sys.modules[evaluator.BeyondMimicPolicy.__module__]
    task_root = Path(policy_module.__file__).resolve().parent

    def configured_controller():
        cfg = config_type()
        cfg.policy.checkpoint_path = str(args.policy.resolve())
        # BeyondMimic's motion loader joins this field to its task directory.
        cfg.policy.motion_path = os.path.relpath(args.motion.resolve(), task_root)
        return cfg

    evaluator.K1BackflipControllerCfg = configured_controller
    sys.argv = [str(args.evaluator), *evaluator_args]
    return evaluator.main()


if __name__ == "__main__":
    raise SystemExit(main())
