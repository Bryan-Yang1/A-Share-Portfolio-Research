"""Bounded working-memory helpers for full-precision daily market matrices.

Arrays remain ordinary NumPy arrays at the public boundary. The default backing
is a day-major NPY memory map, keeping portfolio rows contiguous. Stock-block
calculations remain bounded; their intermediate-only arrays may request order F.
Releasing mapped pages never deletes or closes the underlying array.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np


def iter_stock_blocks(n_codes, block_size=32):
    """Yield deterministic bounded security slices, including the final block."""
    if int(block_size) != block_size or block_size < 1:
        raise ValueError("stock_block_size must be a positive integer")
    for start in range(0, int(n_codes), int(block_size)):
        yield slice(start, min(int(n_codes), start + int(block_size)))


def create_array(directory, name, shape, dtype="float64", fill=np.nan,
                 disk_backed=True, overwrite=False, order="C"):
    """Create an array without allocating an equally sized in-memory temporary.

    An existing file is opened only if its shape and dtype match.  Callers use a
    content-identity cache directory, and must not reuse partial data without the
    accompanying completed checkpoint marker.
    """
    shape, dtype = tuple(int(v) for v in shape), np.dtype(dtype)
    if order not in {"C", "F"}:
        raise ValueError("Array order must be C (daily rows) or F (security columns)")
    if not disk_backed:
        return np.full(shape, fill, dtype=dtype, order=order)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.npy"
    if path.exists() and not overwrite:
        try:
            # NumPy validates the NPY header and required file extent before
            # mapping. A truncated interrupted file must never look complete.
            array = np.load(path, mmap_mode="r+", allow_pickle=False)
        except (OSError, ValueError, EOFError) as exc:
            raise RuntimeError(f"Invalid/truncated cached array: {path}. "
                               "Set runtime.force_rebuild=True.") from exc
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"Cached array shape/dtype mismatch: {path}. "
                             "Set runtime.force_rebuild=True.")
        if not (array.flags.c_contiguous if order == "C" else array.flags.f_contiguous):
            raise ValueError(f"Cached array storage-order mismatch: {path}. "
                             "Set runtime.force_rebuild=True.")
        return array
    required = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    reclaimable = path.stat().st_size if path.exists() and overwrite else 0
    if shutil.disk_usage(directory).free + reclaimable < required + 64 * 1024**2:
        raise OSError(f"Insufficient free disk space to allocate {path.name} ({required / 1024**3:.2f} GiB)")
    array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype,
                                    shape=shape, fortran_order=order == "F")
    # Initialize along the contiguous dimension so each disk page is written
    # once, without np.full(shape, ...) allocating the entire matrix in RAM.
    if len(shape) == 2:
        if order == "F":
            for block in iter_stock_blocks(shape[1], 32):
                array[:, block] = fill
                flush_array(array, release_pages=True)
        else:
            for start in range(0, shape[0], 256):
                array[start:start+256] = fill
                flush_array(array, release_pages=True)
    else:
        array[...] = fill
        flush_array(array, release_pages=True)
    return array


def open_array(path, mode="r+"):
    """Open a completed NPY array while preserving its dtype and disk backing."""
    return np.load(Path(path), mmap_mode=mode, allow_pickle=False)


def flush_array(array, release_pages=True):
    """Flush writable maps and ask the OS to discard resident file-backed pages.

    ``madvise`` is an optional performance hint. Unsupported platforms retain
    correct behavior without it; all buffers and file mappings remain valid.
    """
    current = array
    while current is not None and not isinstance(current, np.memmap):
        current = getattr(current, "base", None)
    if not isinstance(current, np.memmap):
        return
    if current.flags.writeable:
        current.flush()
    if release_pages:
        import mmap
        mapping = getattr(current, "_mmap", None)
        if mapping is not None and hasattr(mapping, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
            try:
                mapping.madvise(mmap.MADV_DONTNEED)
            except (OSError, ValueError):
                pass


def release_array_pages(arrays):
    """Release each distinct mapped backing once, without materializing aliases."""
    seen = set()
    values = arrays.values() if hasattr(arrays, "values") else arrays
    for array in values:
        current = array
        while current is not None and not isinstance(current, np.memmap):
            current = getattr(current, "base", None)
        if isinstance(current, np.memmap) and id(current) not in seen:
            seen.add(id(current))
            flush_array(current, release_pages=True)
    gc.collect()


def physical_memory_bytes():
    """Best-effort installed RAM estimate without an extra required dependency."""
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        try:
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            return None


def available_memory_bytes():
    """Estimate currently available RAM, counting reclaimable cache where known."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    if Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    try:
        import re
        output = subprocess.check_output(["vm_stat"], text=True)
        page = re.search(r"page size of (\d+) bytes", output)
        size = int(page.group(1)) if page else 4096
        counts = {}
        for name, value in re.findall(r"^([^:]+):\s+(\d+)\.", output, flags=re.MULTILINE):
            counts[name.strip()] = int(value)
        return size * sum(counts.get(name, 0) for name in
                          ["Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def guard_working_memory(cfg, estimated_temporary_bytes, stage, *, components=None,
                         include_mapped_pages=True):
    """Check the next stage's resident buffers, with a modest adaptive reserve.

    ``estimated_temporary_bytes`` is the total of the caller's simultaneous
    buffers; ``components`` documents that total rather than adding it a second
    time. Mapped *file size* is excluded, while a bounded mapped-page working set
    is included. The absolute/fractional reserve and minimum available RAM remain
    active checks; a small stock block cannot remedy exhausted system headroom.
    """
    options = cfg.get("runtime", cfg.get("execution_resources", cfg.get("resources", {})))
    available = available_memory_bytes()
    physical = physical_memory_bytes()
    estimated_temporary_bytes = int(estimated_temporary_bytes)
    if estimated_temporary_bytes < 0:
        raise ValueError("estimated_temporary_bytes must be nonnegative")
    reserve_gb = float(options.get("memory_reserve_gb", .25))
    reserve_fraction = float(options.get("reserve_fraction_of_available", .10))
    minimum_available = int(float(options.get("min_available_gb", .35)) * 1024**3)
    mapped_pages = int(float(options.get("mapped_page_working_mb", 128)) * 1024**2) if (
        include_mapped_pages and options.get("disk_backed_arrays", True)) else 0
    if reserve_gb < 0 or not 0 <= reserve_fraction < 1 or minimum_available < 0 or mapped_pages < 0:
        raise ValueError("Invalid runtime memory reserve/working-set settings")
    reserve = max(int(reserve_gb * 1024**3),
                  int(available * reserve_fraction) if available is not None else 0)
    resident_working = estimated_temporary_bytes + mapped_pages
    required = resident_working + reserve
    breakdown = {str(key): int(value) for key, value in (components or {}).items()}
    telemetry = {"stage": str(stage), "physical_memory_bytes": physical,
                 "available_memory_bytes": available,
                 "estimated_temporary_bytes": estimated_temporary_bytes,
                 "mapped_page_working_bytes": mapped_pages,
                 "resident_working_bytes": resident_working,
                 "reserve_bytes": reserve, "minimum_available_bytes": minimum_available,
                 "required_available_bytes": required, "components": breakdown}
    budget_gb = options.get("memory_budget_gb")
    if budget_gb is not None and resident_working > float(budget_gb) * 1024**3:
        raise MemoryError(f"{stage}: projected temporary working memory "
                          f"{resident_working / 1024**3:.2f} GiB exceeds "
                          f"runtime.memory_budget_gb={budget_gb}. This is a buffer-size limit: "
                          "adjust the source/stock/month batching for the named stage, "
                          "without changing history, features or formulas.")
    if available is not None and (available < minimum_available or required > available):
        headroom_dominated = available < minimum_available or resident_working <= reserve
        explanation = (
            "System headroom/reserve dominates this check. Close unused applications "
            "and restart the kernel; reducing a stock batch cannot remove a fixed reserve."
            if headroom_dominated else
            "The upcoming stage buffers dominate this check. Reduce its source/stock/month "
            "batch size or free system RAM; history and feature definitions are unchanged.")
        raise MemoryError(f"{stage}: resident buffers {resident_working / 1024**3:.2f} GiB "
                          f"(including mapped pages {mapped_pages / 1024**3:.2f} GiB) + "
                          f"reserve {reserve / 1024**3:.2f} GiB require {required / 1024**3:.2f} GiB; "
                          f"available {available / 1024**3:.2f} GiB, minimum available "
                          f"{minimum_available / 1024**3:.2f} GiB. {explanation}")
    return telemetry
