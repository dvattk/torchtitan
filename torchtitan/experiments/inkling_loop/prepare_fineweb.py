# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tokenize FineWeb-Edu (SmolLM-Corpus ``fineweb-edu-dedup`` parquet files)
into a document store read by ``data.py``.

Each web page becomes ``[EOT] + tokens + [EOT]`` (SmolLM's tokenizer uses
``<|endoftext|>`` as both BOS and EOS). Pages longer than the context are cut
into pieces of at most ``context + 1`` tokens that overlap by one token, so
every token is a label exactly once and no piece is longer than the model's
context; each piece is its own document (attention never crosses pieces).

Files are read in name order. Pass disjoint file ranges for train and val,
e.g. train from files 0-232 and val from file 233:

    python -m torchtitan.experiments.inkling_loop.prepare_fineweb \\
        --first-file 0 --last-file 232 --num-tokens 20_000_000_000 \\
        --save-dir /mnt/erl/data/tokenized/fineweb_edu_smollm_20B
    python -m torchtitan.experiments.inkling_loop.prepare_fineweb \\
        --first-file 233 --last-file 233 --num-tokens 10_000_000 \\
        --save-dir /mnt/erl/data/tokenized/fineweb_edu_smollm_val_10M
"""

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

EOT = "<|endoftext|>"
_tokenizer: Tokenizer | None = None


def _init_worker(tokenizer_file: str) -> None:
    global _tokenizer
    # One thread per worker process: the pool is the parallelism.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _tokenizer = Tokenizer.from_file(tokenizer_file)


def _tokenize(task: tuple[str, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Tokens and piece lengths of one parquet row group, in row order."""
    path, row_group, max_piece = task
    assert _tokenizer is not None
    eot = _tokenizer.token_to_id(EOT)
    texts = (
        pq.ParquetFile(path)
        .read_row_group(row_group, columns=["text"])
        .column("text")
        .to_pylist()
    )
    pieces = []
    for encoding in _tokenizer.encode_batch(texts, add_special_tokens=False):
        page = [eot, *encoding.ids, eot]
        # Pieces [0, m), [m - 1, 2m - 1), ...: each starts at the previous
        # piece's last token, so that token is also the next piece's input.
        start = 0
        while True:
            pieces.append(np.array(page[start : start + max_piece], dtype=np.uint16))
            if start + max_piece >= len(page):
                break
            start += max_piece - 1
    return np.concatenate(pieces), np.array([len(p) for p in pieces], dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--data-dir", default="/mnt/erl/data/raw/smollm-corpus/fineweb-edu-dedup"
    )
    parser.add_argument("--tokenizer-dir", default="/mnt/erl/data/tokenizers/smollm")
    parser.add_argument("--first-file", type=int, required=True)
    parser.add_argument("--last-file", type=int, required=True, help="inclusive")
    parser.add_argument(
        "--num-tokens", type=int, required=True, help="stop after this many tokens"
    )
    parser.add_argument(
        "--context", type=int, default=2048, help="model context; pieces are <= +1"
    )
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.parquet")))
    files = files[args.first_file : args.last_file + 1]
    if not files:
        raise ValueError("no parquet files in the given range")
    tokenizer_file = os.path.join(args.tokenizer_dir, "tokenizer.json")
    if Tokenizer.from_file(tokenizer_file).get_vocab_size() > 2**16:
        raise ValueError("token ids must fit in uint16")
    tasks = [
        (path, group, args.context + 1)
        for path in files
        for group in range(pq.ParquetFile(path).num_row_groups)
    ]

    os.makedirs(args.save_dir, exist_ok=True)
    lengths = []
    num_tokens = 0
    num_tasks_used = 0
    with (
        open(os.path.join(args.save_dir, "tokens.bin"), "wb") as out,
        mp.Pool(args.workers, _init_worker, (tokenizer_file,)) as pool,
    ):
        # imap keeps file and row order; the pool is terminated on exit, so
        # stopping at the quota does not wait for the remaining row groups.
        for tokens, piece_lengths in pool.imap(_tokenize, tasks):
            out.write(tokens.tobytes())
            lengths.append(piece_lengths)
            num_tokens += len(tokens)
            num_tasks_used += 1
            if num_tasks_used % 500 == 0:
                print(
                    f"{num_tasks_used}/{len(tasks)} row groups, {num_tokens:,} tokens",
                    flush=True,
                )
            if num_tokens >= args.num_tokens:
                break
    if num_tokens < args.num_tokens:
        raise ValueError(
            f"only {num_tokens} tokens in the files, need {args.num_tokens}"
        )

    lengths = np.concatenate(lengths)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    np.save(os.path.join(args.save_dir, "doc_offsets.npy"), offsets)
    with open(tokenizer_file, "rb") as f:
        tokenizer_sha256 = hashlib.sha256(f.read()).hexdigest()
    last_path, last_group, _ = tasks[num_tasks_used - 1]
    manifest = {
        "source": "HuggingFaceTB/smollm-corpus fineweb-edu-dedup",
        "num_documents": len(lengths),
        "num_tokens": int(offsets[-1]),
        "context": args.context,
        "files": files,
        "last_file_used": last_path,
        "last_row_group_used": last_group,
        "tokenizer_dir": args.tokenizer_dir,
        "tokenizer_json_sha256": tokenizer_sha256,
    }
    with open(os.path.join(args.save_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"{len(lengths)} pieces, {offsets[-1]} tokens -> {args.save_dir}")


if __name__ == "__main__":
    main()
