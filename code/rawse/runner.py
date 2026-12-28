"""Parallel driver for the forecast step (one task per district x horizon)."""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import config
from rawse import data as D
from rawse.utils import get_logger

log = get_logger()


def _task(args):
    district, H, force = args
    import torch
    torch.set_num_threads(1)          # deep nets: unchanged from the published run
    from rawse.forecast import run_district_horizon
    raw = D.load_raw(); b = D.split_boundaries(raw[config.DATE_COL])
    run_district_horizon(raw, district, H, b, force=force)
    return district, H


THREAD_VARS = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "ML_THREADS"]


def limit_threads(workers):
    """Give every spawned worker an equal share of the CPU cores. Spawned processes read these
    variables when numpy / torch / xgboost start, so RF, ExtraTrees, XGBoost, BLAS and OpenMP
    in 4 parallel workers no longer fight over the same cores (that oversubscription made
    step 2 crawl and then stall)."""
    n = str(max(1, (os.cpu_count() or 1) // max(1, workers)))
    for v in THREAD_VARS:
        os.environ[v] = os.environ.get(f"USER_{v}", n)


def run_forecasts(workers=None, force=False):
    raw = D.load_raw()
    tasks = [(d, H, force) for H in config.HORIZONS for d in D.districts(raw)]
    tasks.sort(key=lambda t: t[1] not in config.SEED_HORIZONS)      # slowest (multi-seed) first
    if not workers:
        # nvidia-smi presence is checked WITHOUT touching torch.cuda in the parent process
        import shutil
        has_gpu = shutil.which("nvidia-smi") is not None and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != ""
        default = min(4, os.cpu_count() or 2) if has_gpu else (os.cpu_count() or 2)
        workers = int(os.environ.get("WORKERS", default))
    limit_threads(workers)
    log.info(f"[forecast] {len(tasks)} district x horizon tasks on {workers} worker(s), "
             f"{os.environ['ML_THREADS']} CPU thread(s) each")
    if workers == 1:
        for t in tasks:
            _task(t)
        return
    # "spawn" (not fork): CUDA cannot be re-initialised in forked child processes
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(_task, t) for t in tasks]
        for f in as_completed(futs):
            d, H = f.result()
            log.info(f"[forecast] finished {d} H{H}")
