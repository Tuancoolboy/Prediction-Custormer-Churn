"""Small Prometheus text exporter for environments without prometheus_client."""
from collections import defaultdict
from threading import Lock

CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"
_LOCK = Lock()
_COUNTERS = defaultdict(float)
_HIST = defaultdict(lambda: {"count": 0, "sum": 0.0, "values": []})
_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)


def _labels(names, values):
    def escape(value):
        return str(value).replace("\\", "\\\\").replace('"', '\\"')
    return ",".join(str(name) + '=\"' + escape(value) + '\"' for name, value in zip(names, values))


class Counter:
    def __init__(self, name, description, labelnames):
        self.name, self.description, self.labelnames = name, description, labelnames

    def labels(self, *values):
        return _CounterChild(self.name, self.labelnames, values)


class _CounterChild:
    def __init__(self, name, labelnames, values):
        self.key = (name, tuple(labelnames), tuple(values))

    def inc(self):
        with _LOCK:
            _COUNTERS[self.key] += 1


class Histogram:
    def __init__(self, name, description, labelnames):
        self.name, self.description, self.labelnames = name, description, labelnames

    def labels(self, *values):
        return _HistogramChild(self.name, self.labelnames, values)


class _HistogramChild:
    def __init__(self, name, labelnames, values):
        self.key = (name, tuple(labelnames), tuple(values))

    def observe(self, value):
        with _LOCK:
            item = _HIST[self.key]
            item["count"] += 1
            item["sum"] += value
            item["values"].append(value)


def generate_latest():
    lines = []
    with _LOCK:
        for (name, names, values), count in _COUNTERS.items():
            lines.append(f"{name}{{{_labels(names, values)}}} {count}")
        for (name, names, values), data in _HIST.items():
            base = _labels(names, values)
            for bucket in _BUCKETS:
                lines.append(f'{name}_bucket{{{base},le="{bucket}"}} {sum(v <= bucket for v in data["values"])}')
            lines.append(f'{name}_bucket{{{base},le="+Inf"}} {data["count"]}')
            lines.append(f'{name}_sum{{{base}}} {data["sum"]}')
            lines.append(f'{name}_count{{{base}}} {data["count"]}')
    return ("\n".join(lines) + "\n").encode()
