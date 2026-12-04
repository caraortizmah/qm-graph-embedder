"""
The `qm-graph-embedder` command: one mode per kind of embedding (D4 in docs/project-state.md).

    qm-graph-embedder gat --features F --params F --output F [--settings F] [-v]

The diagnostics are log lines on stderr: a summary by default, per batch with -v. InputError
and OutputError are expected problems: one line on stderr, exit code 1. Usage errors exit with
2 (argparse). Anything else is a program bug and keeps its traceback.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .errors import DOCS_URL, InputError, OutputError
from .inputs import InputLog, load_conditions, load_graphs
from .outputs import check_new_output, write_embeddings_h5
from .settings import load_settings

log = logging.getLogger("qm_graph_embedder")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qm-graph-embedder",
        # Raw description: the links stay on one line each, never broken by wrapping.
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Turn the graphs written by qm-graph-featurizer into one embedding per sample\n"
        "with an untrained GATv2 network (https://doi.org/10.48550/arXiv.2105.14491), in HDF5.\n"
        "Documentation:\n"
        f"  {DOCS_URL}",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    modes = parser.add_subparsers(dest="mode", required=True, metavar="MODE")
    gat = modes.add_parser(
        "gat",
        help="embeddings from one untrained GATv2Conv layer (PyTorch Geometric), max pooling by default",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Embeddings from exactly one untrained GATv2Conv layer of PyTorch Geometric\n"
        "(GATv2: https://doi.org/10.48550/arXiv.2105.14491; layer:\n"
        "https://pytorch-geometric.readthedocs.io/en/2.6.1/generated/torch_geometric.nn.conv.GATv2Conv.html).\n"
        "The defaults reproduce the reference script.",
    )
    gat.add_argument("--features", required=True, metavar="F", help="graphs (.h5 from qm-graph-featurizer)")
    gat.add_argument("--params", required=True, metavar="F", help="parameter file (key: value per line)")
    gat.add_argument("--output", required=True, metavar="F", help="new .h5 file for the embeddings (never overwritten)")
    gat.add_argument("--settings", metavar="F", help="optional JSON file changing the GAT settings (advanced)")
    gat.add_argument("-v", "--verbose", action="store_true", help="also log each batch and the variances")
    return parser


def run_gat(features: str, params_file: str, output: str, settings_file: str | None = None) -> None:
    """Embed every graph of `features` and write the embeddings to `output`."""
    from .embed import embed  # imports torch: only when a run starts, not for --help or --version

    check_new_output(Path(output))
    inputs = InputLog()
    graph_set = load_graphs(inputs.add(features))
    params = load_conditions(inputs.add(params_file))
    settings = load_settings(inputs.add(settings_file) if settings_file is not None else None)

    file_attrs = dict(params)
    typed = file_attrs.pop("group_name", None)
    if graph_set.group_name is not None:
        file_attrs["group_name"] = graph_set.group_name
        if typed is not None and typed != graph_set.group_name:
            log.warning(
                "group_name %r of %s is ignored; the input's %r is written (ADR 0002)",
                typed,
                params_file,
                graph_set.group_name,
            )
    elif typed is not None:
        file_attrs["group_name"] = typed
        log.warning("%s has no group_name; the value %r of %s is written", features, typed, params_file)

    log.info(
        "model: one GATv2Conv layer of PyTorch Geometric (GATv2, https://doi.org/10.48550/arXiv.2105.14491), "
        "untrained, seed %d; %d heads x %d channels; %s pooling",
        settings.seed,
        settings.heads,
        settings.out_channels,
        settings.pooling,
    )
    embeddings = embed(graph_set, settings, params.get("edge_feat"))
    write_embeddings_h5(Path(output), file_attrs, graph_set.graphs, embeddings, settings, inputs.records)
    log.info("written: %s (%d embeddings of %d values)", output, embeddings.shape[0], embeddings.shape[1])


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; returns the exit code (0 success, 1 input or output problem)."""
    args = _parser().parse_args(argv)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    try:
        run_gat(args.features, args.params, args.output, args.settings)
    except (InputError, OutputError) as error:
        print(f"qm-graph-embedder: error: {error}", file=sys.stderr)
        return 1
    finally:
        log.removeHandler(handler)
    return 0


def run() -> int:
    """Entry point of the `qm-graph-embedder` console script (pyproject.toml)."""
    return main()


if __name__ == "__main__":
    sys.exit(main())
