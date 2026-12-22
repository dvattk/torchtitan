# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Write FineWeb-Edu (SmolLM-Corpus ``fineweb-edu-dedup`` parquet files) as raw
UTF-8 bytes: ``bytes.bin`` (uint8), the pages back to back, each followed by a
0 byte, plus ``manifest.json``.

Files are read in name order; use the same file ranges as the token stores
(train from file 0 on, val from file 233):

    python -m torchtitan.experiments.byte_chunk.prepare_bytes \\
        --first-file 0 --num-bytes 2_000_000_000 \\
        --save-dir /mnt/erl/data/tokenized/fineweb_edu_bytes_2B
"""

import argparse
import glob
import json
import os

import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--data-dir", default="/mnt/erl/data/raw/smollm-corpus/fineweb-edu-dedup"
    )
    parser.add_argument("--first-file", type=int, required=True)
    parser.add_argument("--num-bytes", type=int, required=True)
    parser.add_argument("--save-dir", required=True)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.parquet")))[
        args.first_file :
    ]
    os.makedirs(args.save_dir, exist_ok=True)
    num_bytes = num_pages = 0
    used = []
    with open(os.path.join(args.save_dir, "bytes.bin"), "wb") as out:
        for path in files:
            used.append(path)
            parquet = pq.ParquetFile(path)
            for group in range(parquet.num_row_groups):
                texts = parquet.read_row_group(group, columns=["text"]).column("text")
                for text in texts.to_pylist():
                    page = text.encode("utf-8").replace(b"\x00", b"") + b"\x00"
                    out.write(page)
                    num_bytes += len(page)
                    num_pages += 1
                if num_bytes >= args.num_bytes:
                    break
            if num_bytes >= args.num_bytes:
                break
    if num_bytes < args.num_bytes:
        raise ValueError(f"only {num_bytes} bytes in the files, need {args.num_bytes}")
    manifest = {
        "source": "HuggingFaceTB/smollm-corpus fineweb-edu-dedup",
        "num_bytes": num_bytes,
        "num_pages": num_pages,
        "files": used,
    }
    with open(os.path.join(args.save_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"{num_pages} pages, {num_bytes} bytes -> {args.save_dir}")


if __name__ == "__main__":
    main()
