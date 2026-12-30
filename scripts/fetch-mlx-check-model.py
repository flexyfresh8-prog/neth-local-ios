"""Fetch a small MLX model for the engine check on Apple Silicon.

The fixture is a test input like tests/fixtures: it is never shipped and is
only downloaded on the CI runner. huggingface_hub handles retries and
revision pinning.
"""

from pathlib import Path
import argparse

from huggingface_hub import snapshot_download

# Ordered by preference; each is a few hundred MB of 4-bit MLX weights with
# config.json, tokenizer files and safetensors shards.
CANDIDATES = [
    ("mlx-community/Qwen3-0.6B-4bit", "main"),
    ("mlx-community/Qwen2.5-0.5B-Instruct-4bit", "main"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("repository", nargs="?", help="optional repository to fetch instead of the candidates")
    args = parser.parse_args()

    candidates = [(args.repository, "main")] if args.repository else CANDIDATES
    last_error: Exception | None = None
    for repository, revision in candidates:
        try:
            snapshot_download(
                repo_id=repository,
                revision=revision,
                local_dir=args.destination,
                allow_patterns=[
                    "*.json",
                    "*.md",
                    "*.txt",
                    "model.safetensors*",
                    "chat_template*",
                    "*.jinja",
                ],
            )
            if (args.destination / "config.json").is_file():
                print(f"fetched {repository} to {args.destination}")
                return
        except Exception as error:  # noqa: BLE001 - fall through to the next candidate
            last_error = error
            print(f"{repository} failed: {error}")
    raise SystemExit(f"No MLX check model could be downloaded: {last_error}")


if __name__ == "__main__":
    main()
