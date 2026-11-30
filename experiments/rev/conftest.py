"""Shared by the tests of every item: a test that needs files which are not part of this repository
(the raw result files, model caches and prepared inputs that scripts/fetch_raw_results.sh downloads)
is reported as skipped, naming the missing file, instead of failing."""
import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.failed and call.excinfo is not None and call.excinfo.errisinstance(FileNotFoundError):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), item.location[1] or 0,
                        f"needs a file that is not in this repository (scripts/fetch_raw_results.sh): "
                        f"{call.excinfo.value}")
