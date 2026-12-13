"""Replay the saved discretization experiment, without rerunning the PDE solves."""
from pathlib import Path
from statistics import median
from collections import defaultdict
import csv, json, hashlib, math

base = Path(__file__).resolve().parent / "work/replication/path_bench"
for manifest in ("FROZEN.sha256", "SAVED_SEED.sha256"):
    for line in (base / manifest).read_text().splitlines():
        sha, path = line.split(maxsplit=1)
        assert hashlib.sha256((base / path).read_bytes()).hexdigest() == sha, path
groups = defaultdict(list)
for f in sorted((base / "raw").glob("*.jsonl")):
    n, field = f.stem.split("_")
    ref = json.loads(f.with_name(f.stem + "ref.json").read_text())["ref"]
    for line in f.read_text().splitlines():
        r = json.loads(line)
        assert "fail" not in r
        assert abs(abs(r["value"] - ref["value"]) - r["err"]) < 1e-14
        groups[n, r["mode"], r["method"]].append(r)
assert len(groups) == 48 and sum(map(len, groups.values())) == 864
with (base / "summary.csv").open() as fh:
    for row in csv.DictReader(fh):
        n, mode, method = row["n"], row["mode"], row["method"]
        records = groups.pop((n, mode, method))
        assert len(records) == 18
        error = max(r["err"] for r in records)
        wall = median(r["wall"] for r in records if r["iteration"])
        assert math.isclose(error, float(row["err"]), rel_tol=1e-10)
        assert math.isclose(wall, float(row["wall"]), rel_tol=1e-10)
        if n == "2048" and mode == "state":
            print(method, f"maximum error {error:.3g}, median wall time {1000*wall:.2f} ms")
assert not groups
print("All 48 rows matched the 864 recorded predictions.")
