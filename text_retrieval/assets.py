"""Download the fine-tuned paragraph model (Sentence-BERT), or package it for a new release.

It goes to text_retrieval/model/paragraph_revised_v1. The saved paragraph vectors (5 GB) are not
in the release: on the lab server they are in /mnt/netstore1_home/aubin.mugisha/text_retrieval/embedding_cache
(the router's settings.json names the folder); elsewhere full_ranking.py builds them in about an hour.

    python -m text_retrieval.assets download
"""

import argparse
from pathlib import Path

from shared.downloads import download_release, pack_release

HERE = Path(__file__).resolve().parent
SOURCE = "/mnt/netstore1_home/aubin.mugisha/text_retrieval/full_ranking/paragraph_revised_v1/best_sbert_model"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="Download the fine-tuned model")
    get.add_argument(
        "--from-dir", type=Path, help="Use release files already downloaded by hand"
    )
    pack = commands.add_parser(
        "prepare", help="Package a model folder for a new GitHub release"
    )
    pack.add_argument("--source", type=Path, default=SOURCE)
    pack.add_argument(
        "--output", type=Path, required=True, help="New folder for the release files"
    )
    pack.add_argument("--tag", default="text-retrieval-v1")
    args = parser.parse_args(argv)
    if args.command == "download":
        download_release(HERE / "release.json", HERE, source_dir=args.from_dir)
    else:
        pack_release(
            {"model": (args.source, "model/paragraph_revised_v1", "text-model")},
            args.output,
            "usm-aiir/scientific-discovery",
            args.tag,
        )


if __name__ == "__main__":
    main()
