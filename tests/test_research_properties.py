"""Properties for structured outer partitions."""
import numpy as np
import pandas as pd
import pytest

st = pytest.importorskip("hypothesis.strategies")
from hypothesis import given, settings

from doctor.research_evaluation import ResearchConfig, split_input


@settings(max_examples=25, deadline=None, derandomize=True)
@given(seed=st.integers(min_value=0, max_value=2**32 - 1),
       rows_per_group=st.integers(min_value=4, max_value=12))
def test_structured_split_preserves_entity_and_time_boundaries(seed, rows_per_group):
    group = np.arange(12).repeat(rows_per_group)
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"feature": rng.normal(size=len(group)), "entity": group,
                          "timestamp": pd.date_range("2024", periods=12).repeat(rows_per_group),
                          "target": rng.normal(size=len(group))})
    grouped = split_input(frame.drop(columns="timestamp"), ResearchConfig("target", "regression", seed, group="entity"))
    timed = split_input(frame.drop(columns="entity"), ResearchConfig("target", "regression", seed, time="timestamp"))
    assert set(grouped.train_df.entity).isdisjoint(grouped.test_df.entity)
    assert timed.train_df.timestamp.max() < timed.test_df.timestamp.min()
