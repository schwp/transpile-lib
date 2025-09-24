import pytest

@pytest.fixture
def good_decision_tree_features():
    return [0, 0]

@pytest.fixture
def bad_decision_tree_features():
    return [-1, 1]

@pytest.fixture
def linear_high_features():
    return ([200, 5, 1], "420991.562500")

@pytest.fixture
def linear_low_features():
    return ([20, 1, 0], "43016.425781")

@pytest.fixture
def logistic_high_features():
    return ([200, 5, 1], "1")

@pytest.fixture
def logistic_low_features():
    return ([20, 1, 0], "0")
