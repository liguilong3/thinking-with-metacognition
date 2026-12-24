"""Heuristic scan of release files; prints locations/categories, never matches.

No upload, external service, or network access. Review staged files manually
as well. Data files are opt-in through --allow-data after a separate review.
"""

import argparse
import hashlib
import os
import re
import subprocess
from pathlib import Path

IGNORED = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "outputs",
    "build",
    "dist",
}
# Only the reviewed README video may bypass text scanning. Review any new export first.
REVIEWED_MEDIA = {
    "docs/assets/strategy-12s.mp4": "31d21cb15baa26f2517f45501e944876b834721e097309c6ba45eb486b04b8d5",
}
PATTERNS = {
    "token-like string": re.compile(
        r"(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"
    ),
    "private-key block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "credential assignment": re.compile(
        r"""(?im)^\s*["']?(?:api_key|access_token|auth_token|password|client_secret)["']?\s*[:=]\s*["'][^"'\r\n]{8,}["']"""
    ),
    "private absolute path": re.compile(
        r"[A-Za-z]:[\\/](?:Users|research_project|OneDrive)[\\/]|/(?:Users|home)/[^/\s]+/",
        re.IGNORECASE,
    ),
    "authenticated URL": re.compile(r"https?://[^\s/:]+:[^\s/@]+@"),
    "local endpoint": re.compile(
        r"https?://(?:localhost|127\.0\.0\.1|10\.[0-9.]+|192\.168\.[0-9.]+)(?=[:/\s])"
    ),
}


def release_files(root: Path):
    """Use Git's candidate list in a checkout, or walk an unpacked source tree."""
    if (root / ".git" / "HEAD").is_file() or (root / ".git").is_file():
        try:
            names = subprocess.check_output(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                cwd=root,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass
        else:
            for name in names.split(b"\0"):
                if name:
                    yield root / os.fsdecode(name)
            return
    for parent, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if name not in IGNORED and not name.endswith(".egg-info")]
        for name in files:
            if name not in {".DS_Store", ".git"}:
                yield Path(parent) / name


def scan(root: Path, *, allow_data: bool = False) -> tuple[int, list[tuple[str, int, str]]]:
    findings = []
    count = 0
    for path in sorted(release_files(root)):
        rel = path.relative_to(root)
        if path.is_symlink():
            findings.append((rel.as_posix(), 0, "symbolic link requires manual review"))
            continue
        if not path.is_file():
            continue
        count += 1
        name = path.name.lower()
        if (
            name.startswith(".env")
            or name in {"credentials.json", "secrets.json", "local_adapter.py"}
            or path.suffix.lower() in {".pem", ".key", ".log"}
        ):
            findings.append((rel.as_posix(), 0, "private/configuration artifact"))
        if rel.parts[0] == "data" and path.name != "README.md" and not allow_data:
            findings.append((rel.as_posix(), 0, "data file requires explicit release review"))
        approved = REVIEWED_MEDIA.get(rel.as_posix())
        if approved is not None:
            if hashlib.sha256(path.read_bytes()).hexdigest() != approved:
                findings.append((rel.as_posix(), 0, "changed media requires manual review"))
            continue
        if path.suffix.lower() == ".mp4":
            findings.append((rel.as_posix(), 0, "new media requires manual review"))
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except (UnicodeError, OSError):
            findings.append((rel.as_posix(), 0, "non-text artifact requires manual review"))
            continue
        for number, line in enumerate(content.splitlines(), 1):
            for category, pattern in PATTERNS.items():
                if pattern.search(line):
                    findings.append((rel.as_posix(), number, category))
    return count, findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-data", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    count, findings = scan(root, allow_data=args.allow_data)
    for path, line, category in findings:
        print(f"REVIEW {path}:{line}: {category}")
    print(f"Scanned {count} release files; {len(findings)} finding(s). No matched content printed.")
    print("Review the final file list separately. This scan does not inspect Git history.")
    if (root / ".git").exists():
        print("Git metadata detected: audit all history separately before publishing.")
    raise SystemExit(bool(findings))


if __name__ == "__main__":
    main()
