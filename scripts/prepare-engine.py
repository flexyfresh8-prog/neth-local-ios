"""Prepare the pinned llama.cpp tree and platform patch."""

import argparse

from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import tarfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "8af68d486a9473820d24d00af8f33334ca80124d"
ARCHIVE_HASH = "ee8cc472474089e2f97aa400ed913b24a10ac27802b9375f360d94e9618705ff"
BUILD = ROOT / ".build"
IOS_COMMIT = "d3178706c44cca43ac5f4c37b60715f9aa254938"
IOS_ARCHIVE_HASH = "71aacc605742967d4c5049b789db69b80fe8dff49ac4d7dc448b58ddcc7cf636"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(ios=False):
    commit, archive_hash = (IOS_COMMIT, IOS_ARCHIVE_HASH) if ios else (COMMIT, ARCHIVE_HASH)
    patch_file = "llama-ios-stream.patch" if ios else "llama-qwen-split.patch"
    patch_path = ROOT / "ThirdParty" / patch_file
    archive_path = BUILD / f"llama-{commit}.tar.gz"
    source = BUILD / f"llama.cpp-{commit}"
    stamp = source / ".neth-patch"
    version = digest(patch_path)
    if stamp.is_file() and stamp.read_text() == version:
        return source
    BUILD.mkdir(exist_ok=True)
    if not archive_path.is_file() or digest(archive_path) != archive_hash:
        pending = archive_path.with_suffix(".partial")
        with urlopen(f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{commit}", timeout=60) as data:
            with pending.open("wb") as output:
                shutil.copyfileobj(data, output)
        if digest(pending) != archive_hash:
            raise ValueError("The downloaded llama.cpp archive SHA-256 did not match.")
        pending.replace(archive_path)
    if source.exists():
        shutil.rmtree(source)
    with tarfile.open(archive_path, "r:gz") as archive:
        archive.extractall(BUILD, filter="data")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    patch = patch_path.read_bytes().replace(b"\r\n", b"\n")
    subprocess.run(["git", "-C", str(source), "-c", "core.autocrlf=false",
                    "apply", "--unidiff-zero", "--whitespace=error", "-"], input=patch, check=True)
    stamp.write_text(version)
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ios", action="store_true")
    print(prepare(ios=parser.parse_args().ios))
