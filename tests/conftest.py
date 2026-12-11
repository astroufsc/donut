import pytest
from helpers import PARAMS


@pytest.fixture
def params():
    return dict(PARAMS)
