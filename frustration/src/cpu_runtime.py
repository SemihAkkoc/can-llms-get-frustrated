"""Bound probe parallelism without copying all activation caches to workers."""
import os

from joblib import Parallel
from threadpoolctl import threadpool_limits


def positive_env(name, default):
    try:
        value = int(os.environ.get(name, default))
    except ValueError as error:
        raise ValueError(name + " must be a positive integer") from error
    if value < 1:
        raise ValueError(name + " must be a positive integer")
    return value


# Keep the controller alive for the process. Sharing the arrays between bounded
# threads avoids joblib process serialization/memmapping of multi-GB caches.
N_JOBS = positive_env("FRUSTRATION_N_JOBS", 2)
BLAS_THREADS = positive_env("FRUSTRATION_BLAS_THREADS", 1)
_BLAS_LIMIT = threadpool_limits(limits=BLAS_THREADS)


def parallel():
    return Parallel(n_jobs=N_JOBS, prefer="threads", require="sharedmem")
