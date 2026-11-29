from pathlib import Path

import numpy as np
import pytest

from tools.make_tau_split import SCENES, choose_zips, location, plan, scene_of


def test_scene_and_location_come_from_the_file_name():
    assert scene_of("metro_station-lyon-1-2-a.wav") == "metro_station"      # not "metro"
    assert scene_of("audio/metro-paris-3-4-a.wav") == "metro" and scene_of("meta.csv") == ""
    assert location(Path("airport-barcelona-0-7-a.wav")) == "airport-barcelona-0"


def test_fewest_zips_that_hold_every_scene():
    index = {"a.1.zip": set(SCENES[:6]), "a.2.zip": set(SCENES[4:]), "a.3.zip": set(SCENES[:2])}
    assert choose_zips(index) == ["a.1.zip", "a.2.zip"]
    with pytest.raises(ValueError):
        choose_zips({"a.1.zip": set(SCENES[:6])})


def test_plan_spreads_scenes_and_locations_and_is_reproducible():
    by_scene = {s: [Path(f"{s}-city-{loc}-{k}-a.wav") for loc in range(6) for k in range(5)]
                for s in SCENES}
    a = plan(164, by_scene, np.random.default_rng(0))
    assert a == plan(164, by_scene, np.random.default_rng(0)) and len(set(a)) == 164
    counts = np.unique([scene_of(p.name) for p in a], return_counts=True)[1]
    assert len(counts) == 10 and counts.min() == 16 and counts.max() == 17
    for s in SCENES:                                  # every location once before any twice
        per_loc = np.unique([location(p) for p in a if scene_of(p.name) == s], return_counts=True)[1]
        assert len(per_loc) == 6 and per_loc.max() - per_loc.min() <= 1
    assert a != plan(164, by_scene, np.random.default_rng(1))
    with pytest.raises(ValueError):
        plan(164, {s: by_scene[s][:3] for s in SCENES}, np.random.default_rng(0))
