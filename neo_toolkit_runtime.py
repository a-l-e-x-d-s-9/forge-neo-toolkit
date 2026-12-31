"""Shared device policy and per-generation counters. No Forge imports at startup."""

import logging
from collections import Counter
from contextlib import contextmanager
from threading import Lock
from time import perf_counter

import torch

GIB = 1024**3
AUTO = "Automatic"
PRIMARY = "Primary"
log = logging.getLogger("forge-neo-toolkit")


def integer(opts, key, default, low, high, override=None):
    """API calls can bypass the sliders."""
    try:
        return min(high, max(low, int((override or {}).get(key, getattr(opts, key, default)))))
    except (ValueError, TypeError, OverflowError):
        return default


def device_label(index):
    try:
        props = torch.cuda.get_device_properties(index)
        return f"cuda:{index} · {props.name} · {props.total_memory / GIB:.1f} GiB"
    except (RuntimeError, AssertionError, ValueError):
        return f"cuda:{index} · unavailable"


def choices(opts, key, encoder, primary=None):
    items = [(AUTO, AUTO)]
    count = torch.cuda.device_count()
    index = primary.index if primary is not None and primary.type == "cuda" else None
    if encoder:
        label = "Primary GPU" if index is None else f"Primary GPU · {device_label(index)}"
        items.append((label, PRIMARY))
    items.extend((device_label(i), f"cuda:{i}") for i in range(count) if i != index)
    current = getattr(opts, key, AUTO)
    if isinstance(current, str) and current.startswith("cuda:") and all(current != value for _, value in items):
        items.append((f"{current} · unavailable", current))
    return {"choices": items}


def select_gpu(opts, key, excluded, required, free_memory):
    """Prefer the selected CUDA index, then apply the requested fallback."""
    preference = getattr(opts, key, AUTO)
    if preference == PRIMARY:
        return None, "Primary GPU selected"
    reserve = integer(opts, "neo_secondary_reserve_gib", 0, 0, 128)
    threshold = required + reserve * GIB
    available = []
    for i in range(torch.cuda.device_count()):
        device = torch.device("cuda", i)
        if device in excluded:
            continue
        try:
            free = free_memory(device)
        except RuntimeError as exc:
            log.warning("Cannot check %s for Toolkit placement (%s)", device, exc)
            continue
        if free >= threshold:
            if str(device) == preference:
                return device, "Selected GPU"
            available.append((free, -i, device))
    if preference != AUTO and getattr(opts, "neo_gpu_fallback", AUTO) == PRIMARY:
        return None, f"{preference} unavailable or below memory threshold, using primary"
    if not available:
        return None, f"No eligible secondary GPU with {threshold / GIB:.1f} GiB available"
    reason = "Automatic" if preference == AUTO else f"{preference} unavailable, automatic fallback"
    return max(available)[2], reason


class Statistics:
    """A single job may include many cells, plus background workers."""
    def __init__(self):
        self.lock = Lock()
        self.active = False
        self.last = None
        self.clear_decoder = None

    def begin(self):
        with self.lock:
            self.started = perf_counter()
            self.counts = Counter()
            self.details = {}
            self.active = True

    def note(self, key, value):
        with self.lock:
            if self.active:
                self.details[key] = str(value)

    def add(self, key, amount=1):
        with self.lock:
            if self.active:
                self.counts[key] += amount

    @contextmanager
    def timer(self, key):
        start = perf_counter()
        try:
            yield
        finally:
            self.add(key, perf_counter() - start)

    def end(self, interrupted=False):
        with self.lock:
            if self.active and "Model" in self.details:
                self.last = self._snapshot("Interrupted" if interrupted else "Finished")
            self.active = False

    def _snapshot(self, status):
        return status, perf_counter() - self.started, self.details.copy(), self.counts.copy()

    def snapshot(self):
        with self.lock:
            return self._snapshot("Running") if self.active else self.last


stats = Statistics()
