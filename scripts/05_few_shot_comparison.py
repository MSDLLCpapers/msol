"""Unified frozen few-shot workflow for Figure 3 and Figure 4.

Use prepare/plan/worker/assemble/render with an explicit publication manifest.
Legacy retraining, splice and compound-append flags are no longer supported.
"""

import os
import sys
from pathlib import Path


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] not in {
        "prepare",
        "plan",
        "worker",
        "assemble",
        "render",
        "--help",
        "-h",
    }:
        raise ValueError(
            "Legacy few-shot flags are retired; use prepare/plan/worker/assemble/render "
            "with an explicit publication manifest. See README.md."
        )
    if any(arg == "--stage" or arg.startswith("--stage=") for arg in arguments):
        raise ValueError("This entry point selects the unified few-shot stage")
    os.execv(
        sys.executable,
        [
            sys.executable,
            str(Path(__file__).with_name("paper.py")),
            *arguments,
            "--stage",
            "mixture_learning",
        ],
    )


if __name__ == "__main__":
    main()
