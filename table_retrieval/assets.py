"""Download the saved table models (the search index and the reranker), or package them for a new release.

They go to table_retrieval/model/index and model/reranker. The index is listed in release.json
(GitHub release table-retrieval-v1), the reranker in reranker_release.json (table-reranker-v1).

    python -m table_retrieval.assets download
"""

import argparse
from pathlib import Path

from shared.downloads import download_release, pack_release

HERE = Path(__file__).resolve().parent
RELEASES = {"index": HERE / "release.json", "reranker": HERE / "reranker_release.json"}
SOURCES = {
    "index": HERE / "model/index",
    "reranker": "/mnt/netstore1_home/aubin.mugisha/table_retrieval/reranker_revised_v1/epoch_1",
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="Download the index and the reranker")
    get.add_argument("--only", choices=sorted(RELEASES))
    get.add_argument(
        "--destination",
        type=Path,
        default=HERE,
        help="Folder that gets model/ (default: table_retrieval)",
    )
    get.add_argument(
        "--from-dir", type=Path, help="Use release files already downloaded by hand"
    )
    pack = commands.add_parser(
        "prepare", help="Package the index or the reranker for a new GitHub release"
    )
    pack.add_argument("part", choices=sorted(RELEASES))
    pack.add_argument(
        "--source", type=Path, help="Folder to package (default: the one in use)"
    )
    pack.add_argument(
        "--output", type=Path, required=True, help="New folder for the release files"
    )
    pack.add_argument(
        "--tag", required=True, help="New release tag, for example table-index-v2"
    )
    args = parser.parse_args(argv)
    if args.command == "download":
        for part, release in RELEASES.items():
            if args.only in (None, part):
                download_release(release, args.destination, source_dir=args.from_dir)
    else:
        name = {"index": "table-index", "reranker": "table-reranker"}[args.part]
        pack_release(
            {
                args.part: (
                    args.source or SOURCES[args.part],
                    f"model/{args.part}",
                    name,
                )
            },
            args.output,
            "usm-aiir/scientific-discovery",
            args.tag,
        )


if __name__ == "__main__":
    main()
