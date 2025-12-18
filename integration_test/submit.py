from aistudio_common.openapi import DataStore
from pypai.conf import ExecConf, KMConf, CodeRepoConf
from pypai.job import PythonJobBuilder
import os
import yaml
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def load_config(yaml_path: str) -> dict:
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"YAML config must be a mapping, got {type(cfg)}")
    return cfg

CURRENT_DIR = Path(__file__).resolve().parent


def submit_single_job(yaml_file, mnt_cmd, app_name, gpu_num, branch, job_name="dinfer_integration_test"):
    """
    提交单个模型的评测任务
    """
    # 获取模型名
    # model_name = os.path.basename(os.path.normpath(model_path))

    # 默认配置提取
    gpu_type = 'h20-3e'
    priority = 'high'
    pod_num = 1
    image = "reg.docker.alibaba-inc.com/aii/aistudio:aistudio-207998960-3883146495-1761129273291"
    repo_url = "https://code.alipay.com/dulun.dl/Fast-dllm"
    repo_conf = CodeRepoConf(repo_url=repo_url, branch='master')

    if gpu_type == 'h20-3e':
      memory = 196008 * gpu_num #192GB per GPU
    else: 
      memory = 102400 * gpu_num # 100GB per GPU

    homedir = r"/workspace/bin"

    base_user_command = [
      f"{mnt_cmd} && ",
      r"cd /root && rm -rf dInfer && rm -rf antoc && ",
      f"cd /root && git clone -b {branch} --single-branch https://git:yZouOkPj01Hv5M2AoHJw@code.alipay.com/LLMInfra/dInfer.git && ",
      r"cd /root && git clone -b llada2 --single-branch https://git:yZouOkPj01Hv5M2AoHJw@code.alipay.com/ai-dls/antoc.git && ", 
      r"cd /root/dInfer && pip install -e . --no-deps && ",
      r"cp -r /mnt/infra/weilanning/eval_with_predictions /root/antoc/ && "
    ]

    base_user_command.extend([f"cd {homedir} && ", f"python pipeline_runner.py  --yaml {yaml_file}"])
    # current dir: /workspace/bin
    full_user_command = "".join(base_user_command)
    print(full_user_command)
    data_store = DataStore(
                mount_point="/mnt/ais-m/dataset",
                store_name="ais-pcache-m-dataset",
                sub_path="/mnt/ais-m/dataset"
                )
    print(f"[submission] Submitting job {job_name}")
    job = PythonJobBuilder(
        name=job_name,
        code_repo_configs=[],
        source_root=str(CURRENT_DIR),
        main_file="",
        km_conf=KMConf(image=image),
        command=full_user_command,
        k8s_app_name=app_name,
        k8s_priority=priority,
        worker=ExecConf(
            cpu=16 * gpu_num,
            memory=memory,
            gpu_num=gpu_num,
            num=pod_num,
            gpu_type=gpu_type
        ),
        data_stores=[data_store],
        tag="",
        host_network=True,
        rdma=True,
        enable_pcache_fuse=True,
    )
    print(f"[submission] Job {job_name} build finished.")
    dima_id = "2025121000112608528"
    try:
      record_id = job.run(dima=dima_id)
    except Exception as e:
      print (f"Failed to sumbit job: {e}")

def submit_multiple_jobs(yaml_path: str, branch: str, app: str):
  cfg = load_config(yaml_path)
  jobs = cfg.get('jobs')
  if not jobs:
    raise ValueError(f"YAML config must contain a 'jobs' key, got {cfg.keys()}")
  mnt_cmd = cfg.get('mnt_cmd')
  if not mnt_cmd:
    raise ValueError(f"YAML config must contain a 'mnt_cmd' key, got {cfg.keys()}")

  max_jobs = min(cfg.get("max_jobs", 4), len(jobs))

  with ThreadPoolExecutor(max_workers=max_jobs) as executor:
    future_to_job = {
        executor.submit(submit_single_job, job_conf['yaml'],  mnt_cmd, app, job_conf['gpu_num'], branch, job_conf['name']): job_conf['name']
        for job_conf in jobs
    }
    for future in as_completed(future_to_job):
      job_name = future_to_job[future]
      print(f"[submission] Job {job_name} finished.")
    




if __name__ == "__main__":
  parser = argparse.ArgumentParser()

  parser.add_argument('--yaml', type=str, help='Which yaml you want to use?')
  parser.add_argument('--branch', type=str, default='dev-master')
  parser.add_argument('--app', type=str, default="graphhuanan")  # option: graphhuanan | xboxtrain | dllab


  args = parser.parse_args()

  submit_multiple_jobs(args.yaml, branch = args.branch, app = args.app)
  #submit_single_job (args.yaml, branch = args.branch, app_name = args.app)