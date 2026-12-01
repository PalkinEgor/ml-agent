"""Library registry and offline semantic-memory docs."""

from __future__ import annotations

import mlz_data
import mlz_docs_extra
import mlz_tools


def test_every_tool_has_docs():
    for name in mlz_tools.TOOLS:
        docs = mlz_tools.docs_for(name)
        assert docs, f"{name} should ship offline tutorials"
        for doc in docs:
            assert doc["id"] and doc["title"] and doc["summary"] and doc["content"]


def test_default_docs_resolve_per_tool():
    for tool, ids in mlz_tools.DEFAULT_DOCS_BY_TOOL.items():
        available = {d["id"] for d in mlz_tools.docs_for(tool)}
        assert set(ids) <= available, f"{tool}: defaults {ids} missing from {available}"


def test_flaml_metric_map_covers_harness_metrics():
    missing = [m for m in mlz_data.METRICS if m not in mlz_docs_extra.FLAML_METRIC_MAP]
    assert not missing, f"FLAML_METRIC_MAP missing harness metrics: {missing}"
    for harness, ag_name, *_ in ((m, *mlz_data.METRICS[m]) for m in mlz_data.METRICS):
        assert ag_name in mlz_docs_extra.FLAML_METRIC_MAP, f"missing AG name {ag_name} for {harness}"


def test_extra_docs_mention_nullable_id():
    blob = " ".join(d["content"].lower() for d in mlz_docs_extra.FLAML_TUTORIALS + mlz_docs_extra.ML_TUTORIALS)
    assert "id_column" in blob and ("may be none" in blob or "may be null" in blob)
