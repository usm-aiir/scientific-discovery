"""Download the fine-tuned figure model (a LoRA adapter on top of ColQwen2.5), or package it for a new release.

It goes to figure_retrieval/model/colqwen_revised_v1; the base model downloads from Hugging Face
when the adapter is first loaded. The figure index is too big for GitHub: on the lab server it is
/mnt/netstore1_home/aubin.mugisha/figure_retrieval/colqwen_revised_v1_index_int8.

    python -m figure_retrieval.assets download
"""

import argparse
from pathlib import Path

from shared.downloads import download_release, pack_release

HERE = Path(__file__).resolve().parent
SOURCE = (
    "/mnt/netstore1_home/aubin.mugisha/figure_retrieval/colqwen_revised_v1/best_adapter"
)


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
    pack.add_argument("--tag", default="figure-retrieval-v1")
    args = parser.parse_args(argv)
    if args.command == "download":
        download_release(HERE / "release.json", HERE, source_dir=args.from_dir)
    else:
        pack_release(
            {"adapter": (args.source, "model/colqwen_revised_v1", "figure-adapter")},
            args.output,
            "usm-aiir/scientific-discovery",
            args.tag,
        )


if __name__ == "__main__":
    main()
