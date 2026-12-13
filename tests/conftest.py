import pytest

from mjbench.collect import collect_dataset
from mjbench.config import load_params
from mjbench.validation.validators import validation_cfg


@pytest.fixture(scope="session")
def params():
    return load_params()


@pytest.fixture(scope="session")
def vcfg(params):
    return validation_cfg(params)


@pytest.fixture(scope="session")
def rel(params):
    return dict(params["releases"]["v1"], name="v1")


@pytest.fixture(scope="session")
def mini(params, rel):
    """One episode for every (task, controller) pair: 9 episodes."""
    return collect_dataset(params, rel, seeds=[0], episodes_per_seed=1)


@pytest.fixture()
def clean(mini):
    traj, eps = mini
    return traj.copy(), eps.copy()
