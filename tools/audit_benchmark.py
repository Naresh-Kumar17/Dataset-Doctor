"""Run offline audit benchmarks with python -m tools.audit_benchmark."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from time import perf_counter
import tracemalloc

from sklearn.datasets import load_diabetes, load_iris, load_wine

from doctor.evaluate import evaluate_split
from doctor.issues.nulls.detect import NullDetector
from doctor.loader import FileTooLargeError, load_csv
from doctor.split import split_dataset


def main():
    stream = BytesIO(b"x" * 8_000_000)
    stream.seek(1)
    tracemalloc.start()
    start = perf_counter()
    try:
        load_csv(stream, max_size=100_000)
    except FileTooLargeError:
        peak = tracemalloc.get_traced_memory()[1]
        assert stream.tell() - 1 <= 100_001
        print("oversize rejection", stream.tell() - 1, peak, perf_counter() - start)
    else:
        raise AssertionError("The loader accepted an oversized stream")
    finally:
        tracemalloc.stop()

    for rows in (100, 1000, 10000, 100000, 1000000):
        raw = b"a,b\n" + b"1,2\n" * rows
        start = perf_counter()
        frame, _ = load_csv(raw)
        assert frame.shape == (rows, 2)
        print("CSV rows, seconds", rows, perf_counter() - start)

    for width in (10, 100, 1000):
        header = ",".join(f"c{i}" for i in range(width))
        row = ",".join(["1"] * width)
        raw = (header + "\n" + (row + "\n") * 100).encode()
        start = perf_counter()
        frame, _ = load_csv(raw)
        assert frame.shape == (100, width)
        print("CSV columns, seconds", width, perf_counter() - start)

    for loader, task in ((load_iris, "classification"), (load_wine, "classification"),
                         (load_diabetes, "regression")):
        split = split_dataset(loader(as_frame=True).frame, "target", task_type=task)
        for missing in (False, True):
            train = split.train_df.copy()
            if missing:
                train.iloc[::5, 0] = float("nan")
                issues = NullDetector().detect(train)
                expected = {train.columns[0]}
                flagged = {i.column for i in issues if i.evidence.get("nan_count", 0)}
                tp = len(expected & flagged)
                fp = len(flagged - expected)
                fn = len(expected - flagged)
                tn = len(train.columns) - tp - fp - fn
                assert flagged == expected
                print(loader.__name__, "NaN column detection TP FP FN TN", tp, fp, fn, tn)
            result = evaluate_split(train, split.test_df, "target", task, fast=True)
            print(loader.__name__, "missing injected", missing, result.test_scores)


def check_concurrent_uploads():
    from fastapi.testclient import TestClient
    from app.main import app

    markers = [f"audit_column_{i}" for i in range(4)]

    def upload(marker):
        with TestClient(app) as client:
            raw = (marker + ",value\n" + "1,2\n" * 100).encode()
            start = perf_counter()
            result = client.post("/upload", files={"file": ("audit.csv", raw, "text/csv")})
            result.raise_for_status()
            assert marker in result.text
            assert all(other not in result.text for other in markers if other != marker)
            return perf_counter() - start

    with ThreadPoolExecutor(max_workers=4) as workers:
        print("Concurrent in-process upload/profile seconds", list(workers.map(upload, markers)))


if __name__ == "__main__":
    main()
    check_concurrent_uploads()
