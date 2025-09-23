# Copyright (c) Meta Platforms, Inc. and affiliates.

import atexit
import gc
import logging
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import tempfile
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import subprocess
import time
import fcntl

import torch
import yaml

logger = logging.getLogger()


def get_gpus_per_task() -> int:
    # Get number of GPUs per task
    gpus_per_task = os.getenv("SLURM_GPUS_PER_TASK")

    # Fallback to total GPUs on the node if SLURM_GPUS_PER_TASK is not set
    if gpus_per_task is None:
        gpus_per_task = os.getenv("SLURM_GPUS_ON_NODE")

    # Convert to integer if available
    gpus_per_task = int(gpus_per_task) if gpus_per_task else 1
    return gpus_per_task


@lru_cache
def get_is_torch_run() -> bool:
    return os.environ.get("LOCAL_RANK") is not None


@lru_cache
def get_is_slurm_job() -> bool:
    return "SLURM_JOB_ID" in os.environ and not get_is_torch_run()


@lru_cache
def get_slurm_job_id() -> int:
    return int(os.environ.get("SLURM_JOB_ID", 0))


@lru_cache
def get_slurm_job_name() -> str:
    return os.environ.get("SLURM_JOB_NAME", "")


@lru_cache
def get_global_rank() -> int:
    if get_is_torch_run():
        return int(os.environ["RANK"])
    if get_is_slurm_job():
        return int(os.environ["SLURM_PROCID"])
    return 0


@lru_cache
def get_local_rank() -> int:
    if get_is_torch_run():
        return int(os.environ["LOCAL_RANK"])
    if get_is_slurm_job():
        return int(os.environ["SLURM_LOCALID"])
    return 0


@lru_cache
def get_world_size() -> int:
    if get_is_torch_run():
        return int(os.environ["WORLD_SIZE"])
    if get_is_slurm_job():
        return int(os.environ["SLURM_NTASKS"])
    return 1


@lru_cache
def get_is_rank_zero() -> bool:
    return get_global_rank() == 0


@lru_cache
def get_master_port() -> int:
    if get_is_torch_run():
        return int(os.environ["MASTER_PORT"])
    MIN_MASTER_PORT, MAX_MASTER_PORT = (20000, 60000)
    rng = random.Random(int(os.environ.get("SLURM_JOB_ID", -1)))
    return rng.randint(MIN_MASTER_PORT, MAX_MASTER_PORT)


@lru_cache
def get_master_addr() -> str:
    if get_is_torch_run():
        return os.environ["MASTER_ADDR"]
    if get_is_slurm_job():
        hostnames = subprocess.check_output(
            ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
        )
        return hostnames.split()[0].decode("utf-8")
    return "127.0.0.1"

def get_slurm_task_id():
    return os.environ.get('SLURM_PROCID')

def get_slurm_log_dir():
    # Get the Slurm job ID
    job_id = os.environ.get('SLURM_JOB_ID')
    # Use the 'scontrol' command to get the log file path
    log_file_path_cmd = f"scontrol show job {job_id} | grep 'StdOut=' | cut -d '=' -f 2-"
    log_file_path = subprocess.check_output(log_file_path_cmd, shell=True).decode().strip()
    log_dir_path = os.path.dirname(log_file_path)
    return log_dir_path

def slurm_barrier(identifier):
    if not get_is_slurm_job():
        return
    if get_world_size() == 1:
        return
    shared_file = get_slurm_log_dir() + f"/slurm_barrier_{identifier}.txt"
    num_tasks = int(os.environ.get('SLURM_NTASKS', 1))
    task_id = get_slurm_task_id()
    print(f"Task {task_id} waiting barrier {identifier} : {shared_file}")
    with open(shared_file, 'a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(f"Task {task_id} done\n")
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    while True:
        with open(shared_file, 'r') as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            try:
                completed_tasks = f.readlines()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        if len(completed_tasks) == num_tasks:
            break
        time.sleep(1)
    print(f"Task {task_id} proceeding after barrier {identifier}")

# used to avoid stragglers in garbage collection
class GarbageCollection:
    def __init__(self, gc_freq: int = 1000) -> None:
        assert gc_freq > 0, "gc_freq must be a positive integer"
        self.gc_freq = gc_freq
        gc.disable()
        gc.collect(1)

    def run(self, step_count: int) -> None:
        if step_count > 1 and step_count % self.gc_freq == 0:
            logger.debug("garbage collection")
            gc.collect(1)


def setup_env(
    env_vars: dict | None = None, *, mp_spawn_method: str | None = None
) -> None:
    env_vars = env_vars or {}

    expected_env_vars_path = Path(__file__).parent / "env_vars.yaml"
    expected_env_vars = yaml.safe_load(expected_env_vars_path.open("rt"))
    for name, value in expected_env_vars.items():
        if (actual_value := os.environ.get(name, None)) != str(value):
            logger.warning(
                f"Expected env variable {name} to be set to {repr(str(value))}, "
                f"found {'unset' if actual_value is None else repr(actual_value)}, "
                f"consider running scripts/set_env_vars_in_conda.py"
            )

    # When using Triton, it attempts to locate prebuilt kernels in a cache
    # located at ~/.triton/cache, but when that's backed by NFS this can fail
    # with a "OSError: [Errno 116] Stale file handle" error. If we were to set
    # it to a local directory it would belong to the first user who created it
    # and it would fail for the job of any other successive user assigned to
    # that machine. To avoid all this mess we use a temporary per-process cache.
    triton_cache_dir = tempfile.mkdtemp()
    atexit.register(shutil.rmtree, triton_cache_dir, ignore_errors=True)
    env_vars["TRITON_CACHE_DIR"] = triton_cache_dir

    # We change the tmp dir to /scratch in case it's slurm job
    # This avoids filling up the host's usually limited tmpfs
    # A full tmpfs leads to very slow creation of processes and weird bugs
    if get_is_slurm_job():
        new_tmp = Path(f"/scratch/slurm_tmpdir/{os.environ['SLURM_JOB_ID']}")
        if new_tmp.exists():
            env_vars["TMP_DIR"] = str(new_tmp)

    for name, value in env_vars.items():
        if os.environ.get(name) != str(value):
            os.environ[name] = str(value)
            logger.warning(f"Setting env variable {name} to {value}")

    mp.set_start_method(mp_spawn_method)
    with mp.Manager():
        pass


def init_torch_distributed(
    backend: str = "cuda:nccl", *, timeout: int | None = None
) -> None:
    local_rank = get_local_rank()

    if get_is_torch_run():
        logger.info(f"Run launched with torchrun, local rank: {local_rank}")
    elif get_is_slurm_job():
        logger.info(f"Run launched with slurm, local rank: {local_rank}")
    else:
        logger.info("Single GPU job")

    logger.info(f"ENV: {os.environ}")

    # To efficiently utilize a GPU, the compute kernels should provide enough
    # work to completely fill the GPU. The comms kernels, on the other hand, are
    # bottlenecked on some external resource (e.g., network bandwidth) thus they
    # don't benefit from more GPU resources and only require a fraction of it.
    # If compute goes first, comms can only start once the compute is finished,
    # and at that point it will leave most of the GPU idle. However, if comms
    # goes first, compute can overlap with it.
    # To ensure this happens we must tell CUDA to prioritize comms kernels.
    nccl_options = torch.distributed.ProcessGroupNCCL.Options(
        is_high_priority_stream=True
    )

    # set GPU device
    assert 0 <= local_rank < torch.cuda.device_count()
    if torch.cuda.device_count() > 1:
        torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(
        backend=backend,
        rank=get_global_rank(),
        world_size=get_world_size(),
        init_method=f"tcp://{get_master_addr()}:{get_master_port()}",
        timeout=timedelta(seconds=timeout) if timeout else None,
        pg_options=nccl_options,
        # Enables eager background init and allows other PGs (DP, TP, ...)
        # to be "split" from the global PG, thus accelerating job start-up.
        device_id=torch.device("cuda", local_rank),
    )


# TODO: Rethink how to pass all torch-specific args
def setup_torch_flags(
    *,
    cuda_matmul_allow_tf32: bool = True,
    cuda_allow_bf16_reduced_precision_reduction: bool = True,
    autograd_detect_anomaly: bool = False,
    **kwargs,
) -> None:
    """Handle single and multi-GPU / multi-node / SLURM jobs.
    Initialize the following variables:
    - global_rank
    - world_size
    """
    if cuda_matmul_allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        logger.warning(
            "WARNING: Setting torch.backends.matmul.allow_tf32 to True. This is faster but less accurate.",
        )
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
        cuda_allow_bf16_reduced_precision_reduction
    )
    torch.autograd.set_detect_anomaly(autograd_detect_anomaly)
