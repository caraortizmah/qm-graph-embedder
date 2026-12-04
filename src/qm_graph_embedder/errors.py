"""Errors reported to the user as one clear line: invalid inputs and unusable outputs."""

# The documentation online: an installed package (e.g. from PyPI) has no docs/ folder.
DOCS_URL = "https://github.com/caraortizmah/qm-graph-embedder/blob/main/docs/"


class InputError(ValueError):
    """
    An input file is missing or cannot be used.

    Raised on purpose, never for program bugs. The command prints the message as one line
    and exits with code 1.
    """


class OutputError(Exception):
    """
    The output file cannot be written safely, e.g. because it already exists.

    Like InputError, the command prints it as one line and exits with code 1.
    """
