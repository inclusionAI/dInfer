#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from datetime import datetime
import csv

import yaml
from filelock import FileLock

try:
    import zoneinfo  # Python 3.9+
except ImportError:
    from backports import zoneinfo


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a single GPU integration pipeline from YAML"
    )
    parser.add_argument(
        "--yaml",
        required=True,
        help="Path to the YAML config file describing the pipeline",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print commands, do not actually execute",
    )
    return parser.parse_args()


def get_default_week_id() -> str:
    tz = zoneinfo.ZoneInfo("Asia/Singapore")
    now = datetime.now(tz)
    year, week_num, _ = now.isocalendar()
    return f"{year}w{week_num:02d}"


def load_config(yaml_path: str) -> dict:
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"YAML config must be a mapping, got {type(cfg)}")
    return cfg


def dict_to_cli_args(args_dict: dict) -> list:
    cli = []
    if not args_dict:
        return cli
    for k, v in args_dict.items():
        if v is None:
            continue
        cli.append(f"--{k}")
        cli.append(str(v))
    return cli

def list_to_flag_args(flags: list[str] | None) -> list[str]:
    """
    ['use_tp'] -> ['--use_tp']
    """
    if not flags:
        return []
    return [f"--{name}" for name in flags]


def run_command(cmd: list, env_extra: dict | None = None, dry_run: bool = False):
    cmd_str = " ".join(cmd)
    print(f"[pipeline] Running: {cmd_str}")


    if dry_run:
        print("[pipeline] DRY RUN, skip execution")
        return

    result = subprocess.run(cmd, env=env_extra)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with code {result.returncode}: {cmd_str}")


def get_latest_file(dir_path: str, suffix: str | None = None) -> Path:
    if suffix is None:
        files = list(Path(dir_path).glob("*"))
    else:
        files = list(Path(dir_path).glob(f"*.{suffix}"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {dir_path}")
    return max(files, key=lambda f: f.stat().st_mtime)


def append_dict_to_csv(csv_path: Path, data: dict):
    lock_path = csv_path.with_suffix(csv_path.suffix + ".lock")

    # 所有进程对同一个 lock 文件加锁
    with FileLock(lock_path, timeout=100):
        file_exists = csv_path.exists()

        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(data)

def run_internal_benchmarking(
        cfg: dict,
        yaml_path: str,
        week_id: str,
        dest_root: Path,
        week_summary_path: Path,
        dry_run: bool = False, 
        dinfer_path: str = '/root/dInfer'):

    # 1) benchmark
    bench_cfg = cfg.get("benchmark")
    if not bench_cfg:
        raise ValueError("internal_benchmarking pipeline requires 'benchmark' section")

    dinfer_output = dest_root / 'dInfer_output'
    dinfer_root = Path(dinfer_path)
    bench_path = Path(dinfer_root) / bench_cfg["script"]
    bench_args = dict_to_cli_args(bench_cfg.get("args", {}))
    bench_flags = list_to_flag_args(bench_cfg.get("flags", []))
    bench_cmd = ["python", str(bench_path)] + bench_args + bench_flags + ['--output_dir', str(dinfer_output)]
    run_command(bench_cmd, dry_run=dry_run)

    # load results from dinfer logs
    with open("results.txt", "r", encoding="utf-8") as f:
        fileds = f.readlines()[-1].strip().split()

    dinfer_save_mapping = ['total_forwad', 'total_time', 'avg_genlen', 'FPS', 'TPS', 'TPF', 'TPF_w_eos', 'FPS_per_sample', 'TPS_per_sample', 'TPF_per_sample']
    metrics = {dinfer_save_mapping[i]: fileds[i+8] for i in range(len(dinfer_save_mapping))}

    print('[pipeline] finished dinfer generation')

    # 2) eval
    antoc_root = '/root/antoc/eval_with_predictions/'

    eval_cfg = cfg.get("eval")
    if not eval_cfg:
        raise ValueError("internal_benchmarking pipeline requires 'eval' section")

    bench_name = eval_cfg["benchmark_name"]
    dinfer_save_path = next(dinfer_output.glob('*')).resolve()
    print(f'[pipeline] dinfer_save_path: [{dinfer_save_path}]')
    os.chdir(antoc_root)
    eval_cmd = ["python", 'eval_id.py', "-i", str(dinfer_save_path), "-d", bench_name, "-f", "results"]
    run_command(eval_cmd, dry_run=dry_run)

    print("[pipeline] finished antoc evaluation")

    # 3) mv results
    antoc_summary_root = '/root/antoc/eval_with_predictions/results_id/summary'
    antoc_summary_csv = get_latest_file(antoc_summary_root, suffix='csv').resolve()
    antoc_summary_txt = get_latest_file(antoc_summary_root, suffix='txt').resolve()
    with open(antoc_summary_csv, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)
        # reading the last field of the second row
        score = rows[1][-1]

    metrics['score'] = score
    metrics['pipeline'] = 'Internal Benchmarking'
    metrics['config'] = str(Path(yaml_path).stem)

    antoc_output = dest_root / 'antoc_summary'
    os.makedirs(antoc_output, exist_ok=True)
    shutil.move(antoc_summary_csv, str(antoc_output))
    shutil.move(antoc_summary_txt, str(antoc_output))

    append_dict_to_csv(week_summary_path, metrics)

    print("[pipeline] finished save results")

    

def run_pipeline_from_yaml(yaml_path: str, week_id: str, dry_run: bool):
    cfg = load_config(yaml_path)
    pipeline = cfg.get("pipeline")
    if not pipeline:
        raise ValueError(f"YAML {yaml_path} must contain 'pipeline' field")

    print(f"[pipeline] YAML={yaml_path}, pipeline={pipeline}, week_id={week_id}")

    
    dest_root = Path(cfg.get("dest_root", "/mnt/infra/dulun.dl/integration_test")) / week_id / pipeline / Path(yaml_path).stem
    week_summary_path = Path(cfg.get("dest_root", "/mnt/infra/dulun.dl/integration_test")) / week_id / 'week_summary.csv'
    os.makedirs(dest_root, exist_ok=True)
    print(f"[pipeline] Dest_root = {dest_root}")

    if pipeline == "internal_benchmarking":
        run_internal_benchmarking(cfg, yaml_path, week_id, dest_root, week_summary_path, dry_run)
    else:
        raise ValueError(f"Unknown pipeline type: {pipeline}")


def main():
    args = parse_args()
    week_id = get_default_week_id()

    try:
        run_pipeline_from_yaml(args.yaml, week_id, args.dry_run)
    except Exception as e:
        print(f"[pipeline] ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
