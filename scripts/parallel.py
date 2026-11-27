"""Tiny helper: run a list of commands, a few at a time, each with its own log file."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_jobs(jobs, workers, log_dir, label="job"):
    """jobs: list of (name, argv). Returns the names of jobs that failed."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    procs, failed, t0 = {}, [], time.time()
    total = len(jobs)
    done = [0]

    def run(job):
        name, argv = job
        with open(log_dir / f"{name}.log", "w") as log:
            proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            procs[name] = proc
            code = proc.wait()
        done[0] += 1
        status = "ok" if code == 0 else f"FAILED (exit {code}, see {log_dir / (name + '.log')})"
        print(f"[{done[0]}/{total}] {label} {name}: {status}  ({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
        if code != 0:
            failed.append(name)

    print(f"{total} {label}s, {workers} at a time; logs in {log_dir}", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(pool.map(run, jobs))
    except KeyboardInterrupt:
        print("\ninterrupted, stopping workers", flush=True)
        for proc in procs.values():
            if proc.poll() is None:
                proc.terminate()
        sys.exit(130)
    return failed
