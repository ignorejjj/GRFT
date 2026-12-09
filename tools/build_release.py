"""Build a source ZIP from the public repository files with normalized metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT_FILES = {
    "README.md",
    "README.zh-CN.md",
    "LICENSE",
    "pyproject.toml",
    "MANIFEST.in",
    ".env.example",
    ".gitignore",
    ".gitattributes",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CHANGELOG.md",
}
SOURCE_DIRS = {"src", "docs", "examples", "tests", "tools", "assets", ".github"}


def public_files(root: Path) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if relative.parts[0] not in SOURCE_DIRS and relative.as_posix() not in ROOT_FILES:
            continue
        if any(part == "__pycache__" or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.suffix in {".pyc", ".pyo"} or path.name == ".DS_Store":
            continue
        if path.is_symlink():
            raise ValueError("Public source files must not be symbolic links")
        if path.is_file():
            files.append(path)
    missing = ROOT_FILES - {path.relative_to(root).as_posix() for path in files}
    if missing:
        raise ValueError("Required release files are missing: " + ", ".join(sorted(missing)))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", default="grft", help="Top-level archive directory")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.prefix):
        parser.error("prefix must contain only letters, digits, underscores, or hyphens")
    root = Path(__file__).resolve().parent.parent
    if args.output.exists():
        raise FileExistsError("Release archive already exists; choose a new output path")
    files = public_files(root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as archive:
        for path in files:
            # Fixed timestamps and ordinary modes omit host ownership, absolute
            # paths, Git history, and workstation-dependent file metadata.
            entry = ZipInfo(args.prefix + "/" + path.relative_to(root).as_posix())
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            entry.create_system = 3
            archive.writestr(entry, path.read_bytes())
    print(
        json.dumps(
            {"files": len(files), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}
        )
    )


if __name__ == "__main__":
    main()
