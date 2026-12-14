import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-large",
        action="store_true",
        default=False,
        help="run tests on the local-only large reference model (slow)",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "large: uses the local-only large reference model (slow)"
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-large"):
        return
    skip = pytest.mark.skip(reason="large-model test: use --run-large")
    for item in items:
        if "large" in item.keywords:
            item.add_marker(skip)
