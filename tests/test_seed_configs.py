"""Stage 10 seed runs: each config is stage 6-A with another seed and nothing else that
changes training."""
import pytest

import train
from se.config import load_config


@pytest.mark.parametrize("name, seed", [("tflocoformer_ft_6a_s2", 2), ("tflocoformer_ft_6a_s3", 3)])
def test_a_seed_config_is_6a_with_another_seed(name, seed):
    new = load_config(train.HERE / f"configs/{name}.json")
    old = load_config(train.HERE / "configs/tflocoformer_ft_6a.json")
    assert new["train"]["seed"] == seed != old["train"]["seed"]
    skip = {"seed", "watch"}                      # watch is recorded only
    assert {k: v for k, v in new["train"].items() if k not in skip} == \
           {k: v for k, v in old["train"].items() if k not in skip}
    assert {k: v for k, v in new.items() if k not in ("train", "note")} == \
           {k: v for k, v in old.items() if k not in ("train", "note")}
    assert not set(new["train"]["watch"]) & set(new["train"]["select_by"])
