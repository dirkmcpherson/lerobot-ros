import pytest


def pytest_addoption(parser):
    parser.addoption("--gpu", action="store_true", help="also run the checks that build the scene on the GPU")


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: builds the mjlab scene on the GPU")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--gpu"):
        skip = pytest.mark.skip(reason="needs --gpu")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip)
