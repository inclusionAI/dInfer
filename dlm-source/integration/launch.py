"""LLaDA service entry: default|stack × schema|any, strict Kimi counter."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .configuration import (
    ROOT,
    ConfigurationError,
    RuntimeChoice,
    check_parent_environment,
    make_plan,
    read_deployment,
    validate_deployment,
)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiler", choices=["default", "stack"], required=True)
    p.add_argument("--order", choices=["schema", "any"], required=True)
    p.add_argument("--commit-policy", choices=["original", "refresh", "compare"], default="original")
    p.add_argument("--confidence", choices=["local", "global", "compare"], default="local")
    p.add_argument("--name", required=True)
    p.add_argument("--suite", choices=["all"], default="all")
    p.add_argument("--indices")
    p.add_argument("--deployment", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    try:
        check_parent_environment(os.environ)
        choice = RuntimeChoice(
            args.compiler, args.order, commit_policy=args.commit_policy, confidence=args.confidence
        )
        deployment = read_deployment(args.deployment) if args.deployment else None
        plan = make_plan(choice, args.name, args.suite, args.indices, deployment)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        if deployment is None:
            raise ConfigurationError("--deployment is required for model execution")
        plan["dependency_sha256"] = validate_deployment(deployment, choice)
        run = ROOT / "runs" / args.name
        run.mkdir(parents=True, exist_ok=False)
        manifest = run / "RUN.json"
        manifest.write_text(json.dumps(plan, indent=2) + "\n")
        env = dict(
            os.environ,
            **plan["environment"],
            DCONSTRAIN_RUN_MANIFEST=str(manifest),
            DCONSTRAIN_RUN_DIR=str(run),
        )
        env.update(
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
            PYTHONUNBUFFERED="1",
            PYTHONFAULTHANDLER="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        return subprocess.run(
            [sys.executable, "-m", "integration.run_queue"], cwd=ROOT, env=env, check=False
        ).returncode
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
