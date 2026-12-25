"""Work on many files at once, in fresh processes (HDF5 does not survive a fork of a process that has used it)."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

WORKERS = 5


def in_parallel(function, jobs, workers=WORKERS, chunksize=1):
    """Results of FUNCTION for every job, in the order of the jobs."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        return list(pool.map(function, jobs, chunksize=chunksize))
