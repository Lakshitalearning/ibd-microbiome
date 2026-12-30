import numpy as np
import pandas as pd
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage

import assistant
import buffers
import microbiome as mb


def make_data(folder):
    """Random made-up data, only for testing the code."""
    rng = np.random.default_rng(0)
    ids = [f"S{i}" for i in range(120)]
    dx = [["CD", "UC", "nonIBD"][(i // 4) % 3] for i in range(120)]
    x = rng.gamma(0.5, 1, (40, 120))
    x[rng.random(x.shape) < 0.3] = 0
    pd.DataFrame(x, index=[f"k__B|s__sp{i}" for i in range(40)],
                 columns=[i + "_profile" for i in ids]).to_csv(folder / "p.tsv.gz", sep="\t")
    pd.DataFrame({"External ID": ids, "Participant ID": [f"P{i // 4}" for i in range(120)],
                  "diagnosis": dx, "data_type": "metagenomics"}).to_csv(folder / "m.csv", index=False)


def test_pipeline_and_saved_results(tmp_path):
    make_data(tmp_path)
    result = mb.run(*mb.load(tmp_path / "p.tsv.gz", tmp_path / "m.csv"))
    mb.save_results(result, tmp_path / "out")
    assert mb.load_results(tmp_path / "out")["samples"] == 120


def test_buffers():
    assert buffers.grams_needed(121.14, 1, 100) == pytest.approx(12.114)
    assert buffers.stock_volume(1, 0.01, 100) == pytest.approx(1)
    with pytest.raises(ValueError):
        buffers.stock_volume(1, 2, 100)


class FakeLLM:
    """Stands in for Groq so routing can be tested offline."""

    def __init__(self, route, request=None):
        self.route, self.request = route, request

    def with_structured_output(self, schema):
        value = assistant.Route(route=self.route) if schema is assistant.Route else self.request
        return type("Fixed", (), {"invoke": lambda _, prompt: value})()

    def invoke(self, prompt):
        return AIMessage(content="ok")


@pytest.mark.parametrize("route", ["sop", "results", "buffer"])
def test_routes(route):
    request = assistant.BufferRequest(chemical="Tris base", concentration=1000,
                                      unit="mM", volume_ml=100, molecular_weight=999)
    index = assistant.build_index(DeterministicFakeEmbedding(size=32))
    graph = assistant.build_graph(FakeLLM(route, request), index, "numbers")
    out = graph.invoke({"question": "1000 mM Tris base, 100 mL"})
    assert out["route"] == route
    if route == "buffer":
        assert "12.11 g" in out["answer"]  # invented weight 999 is ignored
