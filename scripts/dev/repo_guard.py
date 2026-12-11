#!/usr/bin/env python3
"""Lightweight local guard against accidental public commits of sensitive files."""
from __future__ import annotations
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 20 * 1024 * 1024
BLOCKED_SEGMENTS = {
    ".git", ".venv", "venv", "env", "node_modules", "data", "datasets",
    "ml_artifacts", "checkpoints", "weights", "saved_models", "trained_models",
    "model_cache", "uploads", "recordings", "captures", "galleries", "embeddings",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "coverage",
    "dist", "build", "site-packages", "wandb", "tensorboard", "logs", "tmp", "temp",
}
BLOCKED_SUFFIXES = {
    ".env", ".pem", ".key", ".p12", ".pfx", ".sqlite", ".sqlite3", ".db",
    ".pt", ".pth", ".ckpt", ".onnx", ".engine", ".safetensors", ".h5", ".keras", ".pb", ".bin", ".tflite", ".weights",
    ".pkl", ".pickle", ".joblib", ".npz", ".npy", ".flv", ".wav", ".mp3",
    ".mp4", ".mov", ".avi", ".mkv", ".zip", ".7z", ".rar",
}
SECRET_PATTERNS = [
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(rb"\bgh[pousr]_[A-Za-z0-9_]{25,}\b"),
    re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(rb"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    re.compile(rb"\bsk-[A-Za-z0-9_-]{24,}\b"),
]
TEXT_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".json", ".toml", ".ini", ".md", ".txt", ".sh", ".ps1", ".yml", ".yaml", ".html", ".css", ".scss", ".sql", ".xml", ".svg", ".cff", ".cfg"}


def run_git(*args: str, check: bool = True) -> bytes:
    p = subprocess.run(["git", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check and p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", "replace").strip() or f"git {' '.join(args)} failed")
    return p.stdout


def unsafe_path(path: str) -> str | None:
    p = Path(path.replace("\\", "/"))
    parts = [x.lower() for x in p.parts]
    if any(x in BLOCKED_SEGMENTS for x in parts):
        return "blocked directory"
    if p.name.lower().startswith(".env"):
        return "environment/secret file"
    if p.suffix.lower() in BLOCKED_SUFFIXES:
        return f"blocked file type {p.suffix}"
    if p.name.lower() in {"id_rsa", "id_ed25519", "credentials", "secrets.json", "token.txt"}:
        return "sensitive filename"
    return None


def check_size_and_content(path: str, data: bytes) -> list[str]:
    problems: list[str] = []
    if len(data) > MAX_BYTES:
        problems.append(f"larger than 20 MiB ({len(data)} bytes)")
    if Path(path).suffix.lower() in TEXT_SUFFIXES:
        for pattern in SECRET_PATTERNS:
            if pattern.search(data):
                problems.append("possible secret/private key detected")
                break
    return problems


def staged_paths() -> list[str]:
    raw = run_git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    return [x.decode("utf-8", "surrogateescape") for x in raw.split(b"\0") if x]


def mode_pre_commit() -> int:
    failures = []
    paths = staged_paths()
    for path in paths:
        reason = unsafe_path(path)
        if reason:
            failures.append(f"{path}: {reason}")
            continue
        try:
            data = run_git("show", f":{path}")
        except RuntimeError as exc:
            failures.append(f"{path}: cannot inspect staged content ({exc})")
            continue
        for issue in check_size_and_content(path, data):
            failures.append(f"{path}: {issue}")
    try:
        run_git("diff", "--cached", "--check")
    except RuntimeError as exc:
        failures.append(str(exc))
    if failures:
        print("\nVERISENSE COMMIT BLOCKED — review these staged files:\n", file=sys.stderr)
        for x in failures:
            print(f"  - {x}", file=sys.stderr)
        print("\nRemove sensitive/local files from the index, then try again. See SECURITY.md.\n", file=sys.stderr)
        return 1
    print(f"Repository guard passed ({len(paths)} staged file(s)).")
    return 0


def mode_pre_push() -> int:
    failures = []
    try:
        entries = run_git("ls-tree", "-rl", "--full-tree", "HEAD").decode("utf-8", "replace").splitlines()
    except RuntimeError as exc:
        print(f"Pre-push check skipped: {exc}")
        return 0
    for line in entries:
        fields = line.split("\t", 1)
        if len(fields) != 2:
            continue
        meta, path = fields
        chunks = meta.split()
        if len(chunks) < 3:
            continue
        try:
            size = int(chunks[2])
        except ValueError:
            continue
        reason = unsafe_path(path)
        if reason:
            failures.append(f"{path}: {reason}")
        elif size > MAX_BYTES:
            failures.append(f"{path}: committed blob is larger than 20 MiB ({size} bytes)")
        elif Path(path).suffix.lower() in TEXT_SUFFIXES:
            try:
                blob = run_git("show", f"HEAD:{path}")
                for issue in check_size_and_content(path, blob):
                    failures.append(f"{path}: {issue}")
            except RuntimeError as exc:
                failures.append(f"{path}: could not inspect committed content ({exc})")
    if failures:
        print("\nVERISENSE PUSH BLOCKED:\n" + "\n".join(f"  - {x}" for x in failures), file=sys.stderr)
        return 1
    print("Repository pre-push check passed.")
    return 0


def mode_ci() -> int:
    failures = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        # Git metadata is created locally and is never part of the repository tree.
        if ".git" in Path(rel).parts:
            continue
        if unsafe_path(rel):
            failures.append(f"{rel}: {unsafe_path(rel)}")
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > MAX_BYTES:
            failures.append(f"{rel}: larger than 20 MiB ({size} bytes)")
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            try:
                data = path.read_bytes()
            except OSError:
                continue
            for issue in check_size_and_content(rel, data):
                failures.append(f"{rel}: {issue}")
    if failures:
        print("Repository safety check failed:\n" + "\n".join(f" - {x}" for x in failures), file=sys.stderr)
        return 1
    readme = ROOT / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8", errors="replace")
        refs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)|<img[^>]+src=[\"']([^\"']+)", text)
        for a, b in refs:
            ref = a or b
            if ref.startswith(("http://", "https://", "data:")):
                continue
            target = (ROOT / ref).resolve()
            if not target.exists() or ROOT.resolve() not in target.parents:
                failures.append(f"README references missing/unsafe local image: {ref}")
    if failures:
        print("Repository checks failed:\n" + "\n".join(f" - {x}" for x in failures), file=sys.stderr)
        return 1
    print("Repository safety check passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ci", "pre-commit", "pre-push"], default="ci")
    args = parser.parse_args()
    try:
        if args.mode == "pre-commit":
            return mode_pre_commit()
        if args.mode == "pre-push":
            return mode_pre_push()
        return mode_ci()
    except RuntimeError as exc:
        print(f"Repository guard error: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
