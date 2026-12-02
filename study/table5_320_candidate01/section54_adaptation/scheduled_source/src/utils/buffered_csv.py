"""Bounded, thread-safe CSV append handles; flush at each simulation minute."""

import csv
import os
from pathlib import Path
from threading import RLock

_handles = {}
_lock = RLock()


def append_row(path, row):
    with _lock:
        if os.environ.get('DUALSYS_OPTIMIZE', '1') == '0':
            with open(path, 'a', newline='', encoding='utf-8') as stream:
                csv.writer(stream).writerow(row)
            return
        key = Path(path).resolve()
        if key not in _handles:
            stream = key.open('a', newline='', encoding='utf-8')
            _handles[key] = (stream, csv.writer(stream))
        _handles[key][1].writerow(row)


def flush():
    with _lock:
        for stream, writer in _handles.values():
            stream.flush()


def close():
    with _lock:
        for stream, writer in _handles.values():
            stream.close()
        _handles.clear()
