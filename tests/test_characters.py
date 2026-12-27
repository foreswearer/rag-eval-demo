"""No text file in the repository may contain typographic characters."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Written as code points so that this file does not contain them.
FORBIDDEN = {
    0x2014: "em dash",
    0x2013: "en dash",
    0x2018: "left single quote",
    0x2019: "right single quote",
    0x201C: "left double quote",
    0x201D: "right double quote",
    0x2026: "ellipsis",
    0x00A0: "no-break space",
}


def repository_files() -> list[Path]:
    """Files git tracks or would track, leaving out ignored ones."""
    output = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    paths = [ROOT / name for name in output.split("\0") if name]
    return [path for path in paths if path.is_file()]


def test_no_forbidden_characters() -> None:
    files = repository_files()
    assert files, "git listed no files, so nothing was checked"

    problems = []
    for path in files:
        data = path.read_bytes()
        if b"\0" in data:  # binary file
            continue
        for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
            for char in line:
                if ord(char) in FORBIDDEN:
                    name = FORBIDDEN[ord(char)]
                    problems.append(f"{path.relative_to(ROOT)}:{number}: {name}")

    assert not problems, "\n".join(problems)
