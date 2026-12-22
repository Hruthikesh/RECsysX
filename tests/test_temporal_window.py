"""The training snapshot must exclude the ranker's label window and the test period."""
import numpy as np
import pytest

from scripts.run_ranking_temporal import data_as_of


def test_ranker_time_boundaries(tiny_data):
    t = tiny_data.cutoff
    events = tiny_data.interactions.iloc[:5].copy()
    events["timestamp"] = [t - 11, t - 10, t - 1, t, t + 1]
    events["user_idx"] = 0
    events["item_idx"] = range(5)
    events["positive"] = True
    events["rating"] = 5
    data = tiny_data.copy(interactions=events)
    early = data_as_of(data, t - 10, 10)
    assert early.cutoff == t - 10
    assert early.train_pos.tolist() == [[0, 0]]
    assert early.train_ratings["timestamp"].tolist() == [t - 11]
    assert early.history[0].indices.tolist() == [0]
    assert early.targets[0].indices.tolist() == [1, 2]
    np.testing.assert_array_equal(early.eval_users("val"), [0])
    with pytest.raises(ValueError, match="before"):
        data_as_of(data, t, 10)
