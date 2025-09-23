# Copyright (c) Meta Platforms, Inc. and affiliates.

import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from omegaconf import MISSING, OmegaConf

from typing import TypeVar, cast

T = TypeVar("T")


def not_none(val: T | None) -> T:
    return cast(T, val)


def dataclass_from_dict(cls: type[T], data: dict) -> T:
    """Converts a dictionary to a dataclass instance, recursively for nested structures."""
    base = OmegaConf.structured(cls)
    override = OmegaConf.create(data)
    return OmegaConf.to_object(OmegaConf.merge(base, override))


class StoolCommand(Enum):
    RUN: str = "run"
    RELAUNCH: str = "relaunch"
    CANCEL: str = "cancel"


JOB_ID_REGEX = re.compile(r"Submitted batch job (\d+)", flags=re.IGNORECASE)


@dataclass
class StoolCancelArgs:
    pattern: str = ""  # pattern on SLURM job name
    substr: bool = False  # allow substring


@dataclass
class StoolRelaunchArgs:
    job_dir: str | Path = ""
    # If specified, fills defaults for slurm qos, account and partition.
    # Overrides AMAIA_GROUP environment variable for the launched job.
    # The provided qos, account and partition still have precedence over this parameter.
    group: str = ""
    anaconda: str = (
        ""  # Not set by default, will resume with the one used in the original job
    )
    dependency: str = ""  # Dependency on which the job is relaunched
    use_new_code: bool = False  # Whether to use new code when relaunching a job
    launch_restart_dependencies: int = -1  # Restart dependencies for the job
    exclude: str = ""  # The list of nodes to exclude
    account: str = ""
    partition: str = "learn"
    qos: str = ""


@dataclass
class StoolLaunchArgs:
    name: str = MISSING
    # If specified, fills defaults for slurm qos, account and partition.
    # Overrides AMAIA_GROUP environment variable for the launched job.
    # The provided qos, account and partition still have precedence over this parameter.
    group: str = ""
    root_dump_dir: str = ""
    launcher: str = "sbatch"  # Can be sbatch or bash if already in salloc
    script: str = "veriscore.veriscore"  # The script to run
    dirs_exists_ok: bool = (
        False  # Whether to copy new code and config and run regardless that dir exists
    )
    override: bool = False  # Whether to delete dump dir and restart
    anaconda: str = "default"  # The path to the anaconda environment
    launch_restart_dependencies: int = -1  # Restart dependencies for the job
    no_requeue: bool = False  # If false, no automatic requeue
    nodes: int = -1  # The number of nodes to run the job on
    tasks: int = 1  # The number of tasks.
    ngpu: int = 8  # The number of GPUs required per node
    ncpu: int = 16  # The number of CPUs allocated per GPU
    mem: str = ""  # The amount of memory to allocate
    exclude: str = ""  # The list of nodes to exclude
    exclude_path: str = ""  # Path to a file containing exclude nodes list
    constraint: str = ""  # The constraint on the nodes
    dependency: str = ""  # Job id on which this run will depend
    reservation: str = ""
    time: int = -1  # The time limit of the job (in minutes)
    account: str = ""
    qos: str = ""
    partition: str = ""
    stdout: bool = False
    preview: bool = (
        False  # Display the SLURM command to run the job (useful for debugging)
    )
    args: str = ""
    # These are automatically initialized by stool
    # and not meant to be specified by the user
    _dump_dir: Path | None = None
    _sbatch_dir: Path | None = None
    _run_dir: Path | None = None

    @property
    def dump_dir(self) -> Path | None:
        return self._dump_dir

    @property
    def sbatch_dir(self) -> Path | None:
        return self._sbatch_dir

    @property
    def run_dir(self) -> Path | None:
        return self._run_dir

    def init_dump_dir(self) -> None:
        self.root_dump_dir = self.root_dump_dir
        assert self.name != MISSING
        self._dump_dir = Path(self.root_dump_dir) / self.name

    def init_run_dir(self, launch_date_str: str) -> None:
        self._run_dir = self._dump_dir / "code" / launch_date_str

    def init_sbatch_dir(self, launch_date_str: str) -> None:
        self._sbatch_dir = self._dump_dir / ".stool" / launch_date_str

    def validate_cli_args(self) -> None:
        # Used to make sure these args are not provided by the user
        # Note: Using OmegaConf.structured(cls()) does not work well with field(init=False)
        assert (
            self._dump_dir is None
        ), "_dump_dir must not be specified by the user and is instantiated by stool instead."
        assert (
            self._sbatch_dir is None
        ), "_sbatch_dir must not be specified by the user and is instantiated by stool instead."
        assert (
            self._run_dir is None
        ), "_run_dir must not be specified by the user and is instantiated by stool instead."


SBATCH_COMMAND = """#!/bin/bash

{constraint}
{dependency}
{reservation}
{no_requeue}
{exclude}
{qos}
{account}
#SBATCH --job-name={name}
#SBATCH --nodes={nodes}
#SBATCH --gres=gpu:{ngpus}
#SBATCH --cpus-per-gpu={ncpu}
#SBATCH --time={time}
#SBATCH --partition={partition}
#SBATCH --mem={mem}

#SBATCH --output={dump_dir}/%j/%j.stdout
#SBATCH --error={dump_dir}/%j/%j.stderr

#SBATCH --open-mode=append
#SBATCH --signal=USR2@120
#SBATCH --distribution=block

{group_env}
{cluster_specific_envs}

# Mimic the effect of "conda init", which doesn't work for scripts
eval "$({conda_bash_hook_cmd})"
{conda_activate_cmd}

cd {run_dir}

export LAUNCH_WITH="SBATCH"
export DUMP_DIR={dump_dir}
srun {log_output} --label -n {tasks} -N {nodes_per_run} python -u -m {script} {args}
"""


def get_launch_date_str() -> str:
    return f"{datetime.now():%Y_%m_%d_%H_%M_%S}"


def get_conda_python_bin(anaconda: str) -> Path:
    return Path(anaconda) / "bin/python"


def get_conda_env_prefix(conda_python_bin: str) -> Path:
    return Path(conda_python_bin).parent.parent


def copy_dir(input_dir: str, output_dir: str) -> None:
    print(f"Copying : {input_dir}\n" f"to      : {output_dir}...")
    assert Path(input_dir).is_dir(), f"{input_dir} is not a directory"
    assert Path(output_dir).is_dir(), f"{output_dir} is not a directory"
    rsync_cmd = (
        f"rsync -ar --copy-links "
        f"--exclude='.git/' "
        f"--exclude='.vscode' "
        f"--exclude checkpoints "
        f"--exclude __pycache__ "
        f"--exclude .pytest_cache "
        f"--exclude notebooks "
        f"--exclude '*notebooks' "
        f"--exclude '*.ipynb' "
        f"--exclude '*.stderr' "
        f"--exclude '*.stdout' "
        f"--exclude '*.out' "
        f"--exclude '*.log' "
        f"--exclude '*.pth' "
        f"--exclude '*.pyc' "
        f"--exclude '.mypy_cache/' "
        f"--exclude '.make_cache/' "
        f"{input_dir}/ {output_dir}"
    )
    print(f"Copying command: {rsync_cmd}")
    subprocess.call([rsync_cmd], shell=True)
    print("Copy done.")


def wrap_sbatch_str(name: str, value: Any) -> str:
    if isinstance(value, str) and value.startswith("#SBATCH"):
        return value
    return f"#SBATCH --{name}={value!s}"


def check_already_in_slurm_job() -> bool:
    return "SLURM_JOBID" in os.environ


def get_slurm_job_names(user: str, *, return_job_id: bool = False) -> list[str]:
    """Return SLURM job names for a given user."""
    assert len(user) > 0
    squeue_cmd = ["squeue", "-a", "--noheader", "-u", user]
    if return_job_id:
        squeue_cmd += ["-o", "%j %i"]
    else:
        squeue_cmd += ["-o", "%j"]
    job_names = subprocess.check_output(squeue_cmd, text=True).strip()
    return [x for x in job_names.split("\n") if x != ""]


def read_exclude_from_path(exclude_path: str) -> str:
    """Read exclude nodes from a list of comma-separated paths."""
    excludes = []
    for exclude_file in exclude_path.split(","):
        exclude_file_path = Path(exclude_file)
        assert exclude_file_path.exists(), (exclude_file, Path.cwd())
        with Path.open(exclude_file_path) as fp:
            excludes.append(fp.readlines()[0].strip())
    host_prefix = None
    nodes = []
    for exclude in excludes:
        assert exclude.endswith("]")
        exclude = exclude[:-1]
        this_host_prefix, these_nodes = exclude.split("[")
        host_prefix = this_host_prefix or host_prefix
        assert this_host_prefix == host_prefix, (this_host_prefix, host_prefix)
        nodes.append(these_nodes)
    merged_nodes = ",".join(nodes)
    return f"{host_prefix}[{merged_nodes}]"


def retrieve_max_time_per_partition() -> dict[str, int]:
    # retrieve partition max times (a bit slow)
    sinfo = json.loads(subprocess.check_output(["sinfo", "--json"]))["sinfo"]
    max_times: dict[str, int] = {}

    for info in sinfo:
        if info["partition"]["maximums"]["time"]["infinite"]:
            max_times[info["partition"]["name"]] = 14 * 24 * 60  # 14 days
        else:
            max_times[info["partition"]["name"]] = info["partition"]["maximums"][
                "time"
            ]["number"]  # in minutes

    return max_times


def build_sbatch_command(args: StoolLaunchArgs) -> str:
    # Set maximum time limit if not specified
    if args.time == -1:
        max_times = retrieve_max_time_per_partition()
        args.time = max_times.get(
            args.partition, 3 * 24 * 60
        )  # Default to 3 days if not found
        print(
            f"No time limit specified, using max time for partitions: {args.time} minutes"
        )

    if args.constraint:
        args.constraint = wrap_sbatch_str("constraint", args.constraint)

    if args.account:
        args.account = wrap_sbatch_str("account", args.account)

    if args.qos:
        args.qos = wrap_sbatch_str("qos", args.qos)

    if getattr(args, "exclude_path", ""):
        assert (
            args.exclude == ""
        ), "Exclude node should be specified either with 'exclude' or 'exclude_path' but not both"
        args.exclude = read_exclude_from_path(args.exclude_path)

    if getattr(args, "exclude", ""):
        args.exclude = wrap_sbatch_str("exclude", args.exclude)

    if getattr(args, "dependency", ""):
        args.dependency = wrap_sbatch_str("dependency", args.dependency)

    if getattr(args, "reservation", ""):
        args.reservation = wrap_sbatch_str("reservation", args.reservation)

    assert hasattr(args, "anaconda")
    assert args.anaconda is not None
    conda_python_bin = get_conda_python_bin(args.anaconda)
    assert conda_python_bin.is_file(), f"Invalid conda python bin: {conda_python_bin}"

    if args.mem == "":
        args.mem = f"0G"

    # if not args.partition:
    #     args.partition = "learn"

    assert args.ngpu > 0
    assert args.ncpu > 0
    assert args.nodes > 0
    assert args.time > 0
    assert args.partition

    if args.no_requeue:
        print("This job will not be requeued. Are you sure? [yN]")
        if input().lower() != "y":
            sys.exit(0)
        no_requeue = "#SBATCH --no-requeue"
    else:
        no_requeue = ""

    # cluster specific flags and environment variables
    # => https://fb.workplace.com/groups/aws.fair.discuss/permalink/1462900264628320/
    cluster_specific_env_vars: tuple[str, ...] = ()
    cluster_specific_envs = "\n".join(cluster_specific_env_vars)

    conda_env_path = str(get_conda_env_prefix(conda_python_bin))
    if mamba_exe := os.environ.get("MAMBA_EXE"):
        conda_bash_hook_cmd = f"{mamba_exe} shell hook -s bash"
        conda_activate_cmd = f"micromamba activate {conda_env_path}"
    else:
        conda_exe = os.environ.get("CONDA_EXE", "conda")
        conda_bash_hook_cmd = f"{conda_exe} shell.bash hook"
        conda_activate_cmd = f"source activate {conda_env_path}"

    log_output = (
        "-o $DUMP_DIR/%j/%j_%t_log.out -e $DUMP_DIR/%j/%j_%t_log.err"
        if not args.stdout
        else ""
    )
    return SBATCH_COMMAND.format(
        name=args.name,
        script=args.script,
        dump_dir=str(args.dump_dir),
        run_dir=str(args.run_dir),
        nodes=args.nodes,
        tasks=args.tasks,
        nodes_per_run=args.nodes,
        ngpus=args.ngpu,
        ncpu=args.ncpu,
        mem=args.mem,
        qos=args.qos,
        account=args.account,
        constraint=args.constraint,
        exclude=args.exclude,
        dependency=args.dependency,
        reservation=args.reservation,
        time=args.time,
        partition=args.partition,
        conda_bash_hook_cmd=conda_bash_hook_cmd,
        conda_activate_cmd=conda_activate_cmd,
        group_env="",
        cluster_specific_envs=cluster_specific_envs,
        no_requeue=no_requeue,
        log_output=log_output,
        args=args.args,
    )


def submit_slurm_job(args: StoolLaunchArgs) -> str | None:
    """Submit a SLURM job with stool, saving the stool launch args along with the job."""
    assert args.name != MISSING, "A name must be provided using stool [cmd] name=<name>"
    assert args.dump_dir is not None
    assert args.run_dir is not None
    assert args.sbatch_dir is not None
    assert args.dump_dir.exists()
    assert args.run_dir.exists()
    # check that the command is not run from within another SLURM job
    # (in which case the `srun` commands would be run on the allocation,
    # and their resource requests would likely conflict)
    if args.launcher == "sbatch" and check_already_in_slurm_job():
        print("Already within a SLURM job (salloc shell?), terminating!")
        return None

    # define experiment ID / bash filepath to run the experiment
    run_uuid = str(uuid.uuid4())
    # tmp folder that will be copied with good submission id after
    tmp_stool_dir_for_run = args.sbatch_dir / run_uuid

    sbatch = build_sbatch_command(args)
    if args.preview:
        print("Preview of sbatch command")
        print(sbatch)
        return None
    print("Writing sbatch command...")
    args.sbatch_dir.mkdir(parents=True, exist_ok=True)
    tmp_stool_dir_for_run.mkdir()
    tmp_stool_submit_script = tmp_stool_dir_for_run / "submit.slurm"
    tmp_stool_args_file = tmp_stool_dir_for_run / "stool_args.yaml"
    tmp_stool_submit_script.write_text(sbatch)
    with Path.open(tmp_stool_args_file, "w") as f:
        OmegaConf.save(config=args, f=f)

    print("Submitting job...")
    submit_cmd = f"{args.launcher} {tmp_stool_submit_script!s}"
    output = subprocess.check_output(submit_cmd, shell=True, encoding="utf-8")
    print(output.strip())
    job_id_match = JOB_ID_REGEX.search(output)
    assert job_id_match is not None, output
    job_id = job_id_match.groups()[0]
    assert job_id.isdigit()
    print(f"Job {job_id} submitted.")

    stool_dir_for_run = str(args.dump_dir / job_id)
    shutil.copytree(tmp_stool_dir_for_run, stool_dir_for_run)
    print(f"Job infos in {stool_dir_for_run}")

    print("Done.")
    return job_id


def submit_restart_dependent_jobs(
    job_id: str, restart_dependencies: int, dump_dir: Path | str
) -> list[str] | None:
    """Submit restart dependencies jobs."""
    if not job_id or restart_dependencies <= 0:
        return None

    dependent_jobs = []
    for restart in range(restart_dependencies):
        print()
        time.sleep(1)
        print(f"======= DEPENDENCY {restart} =======")
        relaunch_args = StoolRelaunchArgs(
            job_dir=Path(dump_dir) / job_id,
            dependency=str(job_id),
            use_new_code=False,
            anaconda="",  # it will keep the same exclude that job to relaunch
            launch_restart_dependencies=-1,
            exclude="",  # it will keep the same exclude that job to relaunch
            qos="",  # it will keep the same exclude that job to relaunch
        )
        relaunched_job_id = run_relaunch_job(relaunch_args)
        assert relaunched_job_id is not None
        job_id = relaunched_job_id
        dependent_jobs.append(relaunched_job_id)
    return dependent_jobs


def run_launch_job(args: StoolLaunchArgs) -> str | None:
    """Launch a SLURM job."""
    # Set up args default and validate them depending on the cluster or partition requested
    print("Creating directories...")
    launch_date_str = get_launch_date_str()
    args.init_dump_dir()
    args.init_run_dir(launch_date_str)
    args.init_sbatch_dir(launch_date_str)

    if args.dump_dir.exists() and args.override:
        # TODO: Ensure we don't have a running job
        confirm = input(
            f"Are you sure you want to delete the directory '{args.dump_dir!s}'? "
            "Make sure that no job remaining is running. Use at your own risks. "
            "This action cannot be undone. (yes/no): "
        )
        if confirm.lower() == "yes":
            shutil.rmtree(str(args.dump_dir))
            print(f"Directory '{args.dump_dir}' has been deleted.")
        else:
            print("Operation cancelled.")
            return None

    print(f"Creating dump_dir: {args.dump_dir}")
    args.dump_dir.mkdir(parents=True, exist_ok=args.dirs_exists_ok)

    assert args.run_dir is not None
    args.run_dir.mkdir(parents=True, exist_ok=args.dirs_exists_ok)
    print("Copying code...")
    copy_dir(str(Path.cwd()), f"{args.run_dir!s}")

    if args.anaconda == "default":
        args.anaconda = str(get_conda_env_prefix(not_none(shutil.which("python"))))
    assert Path(args.anaconda).is_dir()
    assert get_conda_python_bin(args.anaconda).is_file()

    job_id = submit_slurm_job(args)
    if job_id:
        submit_restart_dependent_jobs(
            job_id, args.launch_restart_dependencies, args.dump_dir
        )
    return job_id


def run_relaunch_job(relaunch_args: StoolRelaunchArgs) -> str | None:
    """Relaunch SLURM jobs."""
    dump_dir = Path(relaunch_args.job_dir).parent
    job_id = Path(relaunch_args.job_dir).name
    print(f"Relaunching job: {job_id} from {dump_dir}")

    # Initiate default values for relaunch from the provided group
    relaunch_args.init_group()

    assert Path(relaunch_args.job_dir).exists(), relaunch_args.job_dir
    assert dump_dir.exists(), dump_dir

    reloaded_args = dataclass_from_dict(
        StoolLaunchArgs, OmegaConf.load(Path(relaunch_args.job_dir) / "stool_args.yaml")
    )

    # update arguments from relaunch args
    run_args = replace(reloaded_args)
    assert run_args.dump_dir == dump_dir, (
        run_args.dump_dir,
        dump_dir,
    )
    relaunch_date = get_launch_date_str()

    if relaunch_args.dependency != "":
        print(f"Setting relaunch dependency to {relaunch_args.dependency!r}")
        run_args.dependency = relaunch_args.dependency

    if relaunch_args.use_new_code:
        run_args.init_run_dir(relaunch_date)
        print("Copying code...")
        run_args.run_dir.mkdir(parents=True, exist_ok=run_args.dirs_exists_ok)
        copy_dir(str(Path.cwd()), f"{run_args.run_dir!s}")
    else:
        print(f"Continuing with previously copied code: {run_args.run_dir}")

    run_args.init_sbatch_dir(relaunch_date)

    if relaunch_args.anaconda not in {"", run_args.anaconda}:
        run_args.anaconda = relaunch_args.anaconda
    elif relaunch_args.anaconda == "default":
        run_args.anaconda = str(get_conda_env_prefix(not_none(shutil.which("python"))))
    assert Path(run_args.anaconda).is_dir()
    assert get_conda_python_bin(run_args.anaconda).is_file()

    # if job to relaunch already had 'exclude' and new args have exclude = "", we keep old exclude
    if relaunch_args.exclude not in {"", run_args.exclude}:
        run_args.exclude = relaunch_args.exclude

    # if job to relaunch already had 'qos' and new args have qos = "", we keep old qos
    if relaunch_args.qos not in {"", run_args.qos}:
        run_args.qos = relaunch_args.qos

    # if job to relaunch already had 'qos' and new args have qos = "", we keep old qos
    if relaunch_args.partition not in {"", run_args.partition}:
        run_args.partition = relaunch_args.partition

    # if job to relaunch already had 'qos' and new args have qos = "", we keep old qos
    if relaunch_args.account not in {"", run_args.account}:
        run_args.account = relaunch_args.account

    # use provided group if specified, otherwise keep old one
    if relaunch_args.group not in {"", run_args.group}:
        run_args.group = relaunch_args.group

    job_id = submit_slurm_job(run_args)
    if job_id:
        submit_restart_dependent_jobs(
            job_id, relaunch_args.launch_restart_dependencies, dump_dir
        )
    return job_id


def run_cancel_job(args: StoolCancelArgs) -> None:
    """Cancel SLURM jobs from a pattern on their names, possibly matching only a substring."""
    # retrieve list of jobs with their names and IDs
    job_names: list[tuple[str, int]] = []
    for s in get_slurm_job_names(user=getpass.getuser(), return_job_id=True):
        x = s.split()
        assert len(x) == 2
        job_name = x[0]
        job_id_str = re.sub(r"_\[[0-9%-]+]$", "", x[1])  # remove job array element IDs
        job_id_str = re.sub(r"_[0-9]+$", "", job_id_str)
        assert job_id_str.isdigit(), (x[1], job_id_str)
        job_id = int(job_id_str)
        job_names.append((job_name, job_id))

    # select jobs to kill
    match_: dict[str, int] = defaultdict(int)
    kill_ids: set[int] = set()
    for job_name, job_id in job_names:
        if job_name == args.pattern or args.substr and args.pattern in job_name:
            match_[job_name] += 1
            kill_ids.add(job_id)
    match = sorted(match_.items(), key=lambda nc: (nc[1], nc[0]), reverse=True)

    # nothing to do
    if len(match) == 0:
        hint = (
            ""
            if args.substr
            else " Try with the flag substring to match job name substrings."
        )
        print(f"Did not find any job with this name. Aborting.{hint}")
        sys.exit(0)

    # preview jobs to kill
    if args.substr:
        to_show = 50
        for name, count in match[:to_show]:
            print(f"\t{count:>3}: {name}")
        if len(match) > to_show:
            print(f"+ {len(match) - to_show} others")
    else:
        assert len(match) == 1
    print(
        f"About to kill {sum(match_.values())} jobs "
        f"({len(match)} different job names)."
    )

    # confirm & kill
    confirm = input('Enter "yes" to confirm kill: ')
    if confirm == "yes":
        ids = " ".join(str(job_id) for job_id in kill_ids)
        subprocess.call(f"scancel {ids}", shell=True)
    else:
        print("Aborting.")


# TODO: Provide helper usage
if __name__ == "__main__":
    argv = sys.argv
    available_commands = [e.value for e in StoolCommand]
    if len(argv) <= 1:
        print(
            f"Usage: python -m launchers.stool [{'|'.join(available_commands)}] arg1=value1 arg2=value2"
        )
        sys.exit(1)
    command = StoolCommand(argv[1])
    command_argv = argv[2:]
    args = OmegaConf.from_cli(command_argv)
    if command == StoolCommand.RUN:
        stool_launch_args = dataclass_from_dict(StoolLaunchArgs, args)
        stool_launch_args.validate_cli_args()
        run_launch_job(stool_launch_args)
    elif command == StoolCommand.RELAUNCH:
        stool_relaunch_args = dataclass_from_dict(StoolRelaunchArgs, args)
        run_relaunch_job(stool_relaunch_args)
    elif command == StoolCommand.CANCEL:
        stool_cancel_args = dataclass_from_dict(StoolCancelArgs, args)
        run_cancel_job(stool_cancel_args)
    else:
        # TODO: Better help message
        raise ValueError(f"Unrecognized stool command: {command}")
