"""Bounded, ordered CPU work for reproducible dataset builds."""

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from os import process_cpu_count

DEFAULT_WORKERS = min(4, process_cpu_count() or 1)


def ordered_map[T, R](
    task: Callable[[T], R], values: Iterable[T], workers: int
) -> Iterator[R]:
    if workers < 1:
        raise ValueError("Workers must be positive")
    if workers == 1:
        yield from map(task, values)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        inputs = iter(values)
        # Python 3.13 eagerly submits map inputs. Limit in-flight records explicitly.
        while batch := list(islice(inputs, workers * 64)):
            yield from pool.map(task, batch, chunksize=16)
