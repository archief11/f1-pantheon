import importlib.metadata
import json
import sys
import time
import traceback

from pathlib import Path


started = time.perf_counter()

root = Path(sys.argv[1]).resolve()
result_path = Path(sys.argv[2]).resolve()

sys.path.insert(0, str(root))

counters = {
    "pymc.sample": 0,
    "nutpie.compile_pymc_model": 0,
    "nutpie.sample": 0,
}

collected = []
collection_errors = []
collection_skips = []
deselected = []
execution_attempts = []
warnings = []

versions = {}

result = {
    "phase": "5.8H.2a",
    "collection_only": True,
    "forbidden_execution_counters": counters,
}

exit_code = 1


def blocked(name):
    def reject(*args, **kwargs):
        counters[name] += 1

        raise RuntimeError(
            "Forbidden sampling or compilation call: "
            + name
        )

    return reject


try:
    import pymc as pm
    import nutpie
    import pytest

    pm.sample = blocked("pymc.sample")

    nutpie.compile_pymc_model = blocked(
        "nutpie.compile_pymc_model"
    )

    nutpie.sample = blocked("nutpie.sample")

    for package in (
        "pytest",
        "numpy",
        "pandas",
        "pymc",
        "pytensor",
        "nutpie",
        "jax",
        "arviz",
        "xarray",
        "h5netcdf",
    ):
        versions[package] = (
            importlib.metadata.version(package)
        )

    class CollectionAudit:

        def pytest_collection_finish(self, session):
            for item in session.items:
                path = Path(item.path).resolve()

                collected.append({
                    "nodeid": item.nodeid,
                    "path": path.relative_to(root).as_posix(),
                })

        def pytest_collectreport(self, report):
            if report.failed:
                collection_errors.append({
                    "nodeid": report.nodeid,
                    "longrepr": str(report.longrepr),
                })

            if report.skipped:
                collection_skips.append({
                    "nodeid": report.nodeid,
                    "longrepr": str(report.longrepr),
                })

        def pytest_deselected(self, items):
            deselected.extend(
                item.nodeid for item in items
            )

        def pytest_runtest_protocol(self, item, nextitem):
            execution_attempts.append(item.nodeid)

            raise RuntimeError(
                "Test execution attempted during collection"
            )

        def pytest_warning_recorded(
            self,
            warning_message,
            when,
            nodeid,
            location,
        ):
            warnings.append({
                "category": warning_message.category.__name__,
                "message": str(warning_message.message),
                "when": when,
                "nodeid": nodeid,
            })

    args = [
        "tests",
        "--collect-only",
        "-q",
        "--color=no",
        "-p",
        "no:cacheprovider",
    ]

    result["pytest_arguments"] = args

    print("Sampling guards installed: 3/3")
    print("Collection-only mode: ENABLED")
    print("Pytest arguments:", args)

    exit_code = int(
        pytest.main(
            args,
            plugins=[CollectionAudit()],
        )
    )

except BaseException:
    result["runner_exception"] = traceback.format_exc()
    traceback.print_exc()

finally:
    result.update({
        "pytest_exit_code": exit_code,
        "collected": collected,
        "collected_count": len(collected),
        "collection_errors": collection_errors,
        "collection_skips": collection_skips,
        "deselected": deselected,
        "execution_attempts": execution_attempts,
        "warnings": warnings,
        "package_versions": versions,
        "python_version": sys.version,
        "python_executable": sys.executable,
        "elapsed_seconds": time.perf_counter() - started,
    })

    result_path.write_bytes(
        (
            json.dumps(
                result,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
    )

sys.exit(exit_code)
