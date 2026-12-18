"""Explicit public source boundary shared by exports and new run fingerprints."""

from pathlib import Path

PUBLIC_HELPERS = {
    "paper.py",
    "predict.py",
}


def public_files(root):
    root = Path(root)
    paths = []
    for directory in ("src/msol", "paper/figures", "requirements/paper"):
        for path in (root / directory).rglob("*"):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and not any(
                    part.startswith(".") for part in path.relative_to(root).parts
                )
                and (directory != "paper/figures" or path.suffix == ".py")
            ):
                paths.append(path)
    for path in (root / "scripts").glob("*"):
        if path.is_file() and (
            path.name in PUBLIC_HELPERS
            or (
                path.suffix == ".py"
                and len(path.name) > 3
                and path.name[:2].isdigit()
                and 0 <= int(path.name[:2]) <= 10
                and path.name[2] == "_"
            )
        ):
            paths.append(path)
    for name in ("pyproject.toml",):
        path = root / name
        if path.is_file():
            paths.append(path)
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(
                f"Public source cannot be a symlink or escape root: {path}"
            )
    return sorted(set(paths))
