"""The model against the script's own class (differential test, ADR 0001) and its settings."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

from conftest import GOLDEN_SETS

from qm_graph_embedder.inputs import load_graphs
from qm_graph_embedder.model import MyGAT
from qm_graph_embedder.settings import GatSettings

SCRIPT = Path(__file__).parent / "reference" / "GAT_ETDAC_embeddings.py"


def script_class() -> type:
    """The class MyGAT of the frozen script, compiled on its own (the script's top level is not run)."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MyGAT")
    namespace = {"torch": torch, "nn": nn, "GATv2Conv": GATv2Conv}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SCRIPT), "exec"), namespace)  # noqa: S102
    return namespace["MyGAT"]


def golden_graph(interaction: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    golden = GOLDEN_SETS[interaction]
    graph = load_graphs(golden.folder / golden.features).graphs[1]
    return (
        torch.tensor(graph.node_features, dtype=torch.float32),
        torch.tensor(graph.edge_list, dtype=torch.long),
        torch.tensor(graph.edge_features, dtype=torch.float32),
    )


def test_same_parameters_as_the_script_after_the_seed() -> None:
    torch.manual_seed(42)
    expected = script_class()()
    torch.manual_seed(42)
    actual = MyGAT(GatSettings(), node_features=9, edge_features=6)
    exp, act = expected.state_dict(), actual.state_dict()
    assert list(act) == list(exp)
    for key in exp:
        assert torch.equal(act[key], exp[key]), key


@pytest.mark.parametrize("interaction", ["pi", "spi"])
@pytest.mark.parametrize("training", [True, False])
def test_same_output_as_the_script(interaction: str, training: bool) -> None:
    x, edge_index, edge_attr = golden_graph(interaction)
    outputs = []
    for make in (lambda: script_class()(), lambda: MyGAT(GatSettings(), node_features=9, edge_features=6)):
        torch.manual_seed(42)
        model = make()
        model.train(training)
        outputs.append((model(x, edge_index, edge_attr), model.att_weights))
    (exp, exp_att), (act, act_att) = outputs
    assert act.shape == (45, 32)
    assert torch.equal(act, exp)
    assert torch.equal(act_att, exp_att)


def test_the_settings_reach_the_model() -> None:
    settings = GatSettings(
        heads=2,
        out_channels=3,
        dropout=0.0,
        bias=False,
        feature_boosts=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0),
        attention_temp_scale=0.5,
        negative_slope=0.1,
    )
    model = MyGAT(settings, node_features=5, edge_features=7)
    assert model.conv.in_channels == 5 and model.conv.edge_dim == 7
    assert model.conv.heads == 2 and model.conv.out_channels == 3
    assert model.conv.dropout == 0.0 and model.conv.negative_slope == 0.1 and model.conv.bias is None
    assert model.feature_boosts.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    assert model.attention_temp_scale.item() == 0.5
    x = torch.ones(4, 5)
    edge_index = torch.tensor([[0, 0, 0], [1, 2, 3]])
    edge_attr = torch.zeros(3, 7)
    assert model(x, edge_index, edge_attr).shape == (4, 6)


def test_noise_only_in_training_mode() -> None:
    x, edge_index, edge_attr = golden_graph("spi")
    torch.manual_seed(42)
    model = MyGAT(GatSettings(dropout=0.0), node_features=9, edge_features=6)
    model.eval()
    first = model(x, edge_index, edge_attr)
    assert torch.equal(model(x, edge_index, edge_attr), first)
    model.train()
    assert not torch.equal(model(x, edge_index, edge_attr), first)


def test_signs_of_boosts_and_temperature_do_not_matter() -> None:
    """The script applies abs() to the boosts and the temperature: negative settings act as positive ones."""
    x, edge_index, edge_attr = golden_graph("spi")
    outputs = []
    for sign in (1.0, -1.0):
        settings = GatSettings(
            feature_boosts=tuple(sign * b for b in GatSettings().feature_boosts), attention_temp_scale=sign * 1.5
        )
        torch.manual_seed(42)
        model = MyGAT(settings, node_features=9, edge_features=6)
        model.eval()
        outputs.append(model(x, edge_index, edge_attr))
    assert torch.equal(outputs[0], outputs[1])
