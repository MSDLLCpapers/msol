"""Render completed endpoint-learning reports; never fit or infer models.

Legacy training, splice and compound-append flags are retired.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if any(
        arg.startswith("--")
        and arg.split("=")[0]
        not in {"--manifest", "--publication-manifest", "--output-dir", "--help"}
        for arg in arguments
    ):
        raise ValueError(
            "Legacy endpoint-learning flags are retired; use --manifest and "
            "--output-dir to render the completed canonical summary."
        )
    from msol.paper_workflow.few_shot.endpoint_reader import main as render

    return render(arguments)


if __name__ == "__main__":
    main()
