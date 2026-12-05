"""Stage 11: the whole-file config is stage 6-A with 3 s segments and nothing else that
changes the training rule."""
import train
from se.config import load_config


def test_the_whole_file_config_is_6a_with_3_second_segments():
    new = load_config(train.HERE / "configs/tflocoformer_ft_c3.json")
    old = load_config(train.HERE / "configs/tflocoformer_ft_6a.json")
    assert new["data"]["segment_seconds"] == 3.0 and old["data"]["segment_seconds"] == 2.0
    assert {k: v for k, v in new["data"].items() if k != "segment_seconds"} == \
           {k: v for k, v in old["data"].items() if k != "segment_seconds"}
    skip = {"watch", "grad_checkpoint"}           # recorded only / same gradients
    assert {k: v for k, v in new["train"].items() if k not in skip} == \
           {k: v for k, v in old["train"].items() if k not in skip}
    assert {k: v for k, v in new.items() if k not in ("train", "data", "note")} == \
           {k: v for k, v in old.items() if k not in ("train", "data", "note")}
    assert not set(new["train"]["watch"]) & set(new["train"]["select_by"])
