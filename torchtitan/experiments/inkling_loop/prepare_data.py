# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tokenize Interplay examples once into a document store (see data.py).

Train split: a fixed op mix, by tokens. Each op gets ``weight * num_tokens``
tokens of whole examples, read in order from its train shards (first shard
first, as the Interplay loader takes them; never the shard reserved for RL),
leaving out problems that are also in val, test or heldout. Training
shuffles the documents, so a run that trains on fewer tokens than the store
holds still sees the mix.

    python -m torchtitan.experiments.inkling_loop.prepare_data \\
        --split train --num-tokens 6_000_000_000 \\
        --op-weights 2=0.06,3=0.06,4=0.08,5=0.1,6=0.1,7=0.1,8=0.16,9=0.16,10=0.18 \\
        --save-dir /mnt/erl/data/tokenized/interplay_op2-10_20e30m50h_6B

Those weights are the paper's "0.2 easy / 0.3 medium / 0.5 hard" mix (easy =
op2-4, medium = op5-7, hard = op8-10). Its PRESET.json has 0.86 for op3, a
typo for 0.06 (the weights then sum to 1.8), so weights here must sum to 1.

Other splits (val, test, heldout): every example of the listed ops.

    python -m torchtitan.experiments.inkling_loop.prepare_data \\
        --split val --ops 2-10 \\
        --save-dir /mnt/erl/data/tokenized/interplay_val_op2-10
"""

import argparse
import collections
import hashlib
import itertools
import json
import math
import multiprocessing
import os

import numpy as np
from tokenizers import Tokenizer

from torchtitan.experiments.inkling_loop.build_tokenizer import (
    _train_files,
    BOS,
    EOS,
    format_example,
)

_LINES_PER_TASK = 500
_EVAL_FILE_SUFFIX = {"val": "200", "test": "1k", "heldout": "50k"}

_tokenizer: Tokenizer | None = None
_excluded: frozenset[bytes] = frozenset()


def _problem_key(example: dict) -> bytes:
    """Identity of a problem: its statement and question."""
    text = f"{example['problem'].strip()}||{example['question'].strip()}"
    return hashlib.md5(text.encode()).digest()


def _eval_problem_keys(data_dir: str) -> frozenset[bytes]:
    """Keys of every val, test and heldout problem (all ops)."""
    keys = set()
    for split in _EVAL_FILE_SUFFIX:
        split_dir = os.path.join(data_dir, "composition", split)
        for name in os.listdir(split_dir):
            if name.endswith(".jsonl"):
                with open(os.path.join(split_dir, name)) as f:
                    keys.update(_problem_key(json.loads(line)) for line in f)
    return frozenset(keys)


def _init_worker(tokenizer_file: str, excluded: frozenset[bytes]) -> None:
    global _tokenizer, _excluded
    # One thread per worker process: the pool is the parallelism.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _tokenizer = Tokenizer.from_file(tokenizer_file)
    _excluded = excluded


def _tokenize(lines: list[bytes]) -> list[np.ndarray | None]:
    """[BOS] + tokens + [EOS] of each JSONL line, as uint16; None for an
    excluded problem."""
    assert _tokenizer is not None
    bos, eos = _tokenizer.token_to_id(BOS), _tokenizer.token_to_id(EOS)
    examples = [json.loads(line) for line in lines]
    kept = [e for e in examples if _problem_key(e) not in _excluded]
    encodings = iter(
        _tokenizer.encode_batch(
            [format_example(e) for e in kept], add_special_tokens=False
        )
    )
    return [
        None
        if _problem_key(e) in _excluded
        else np.array([bos, *next(encodings).ids, eos], dtype=np.uint16)
        for e in examples
    ]


def _documents(pool, files: list[str], max_in_flight: int):
    """Tokenized documents of ``files``, in file and line order.

    At most ``max_in_flight`` tasks are queued, so stopping early reads little
    more than what was used.
    """
    in_flight = collections.deque()
    try:
        for path in files:
            with open(path, "rb") as f:
                while chunk := list(itertools.islice(f, _LINES_PER_TASK)):
                    in_flight.append(pool.apply_async(_tokenize, (chunk,)))
                    if len(in_flight) >= max_in_flight:
                        yield from in_flight.popleft().get()
        while in_flight:
            yield from in_flight.popleft().get()
    finally:
        # When the caller stops early: finish the queued tasks, else closing
        # the pool with results still in flight can hang.
        for result in in_flight:
            result.wait()


def _parse_op_weights(text: str) -> dict[int, float]:
    weights = {int(op): float(w) for op, w in (p.split("=") for p in text.split(","))}
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-6):
        raise ValueError(f"op weights sum to {sum(weights.values())}, not 1")
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", default="/mnt/erl/data/raw/interplay")
    parser.add_argument(
        "--tokenizer-dir", default="/mnt/erl/data/tokenizers/interplay_bpe_op2-20"
    )
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--split", required=True, choices=["train", *_EVAL_FILE_SUFFIX])
    parser.add_argument("--op-weights", help="Train: op=weight,... summing to 1.")
    parser.add_argument("--num-tokens", type=int, help="Train: tokens in the store.")
    parser.add_argument("--ops", help="Other splits: inclusive range, e.g. 2-10.")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    if args.split == "train":
        if args.op_weights is None or args.num_tokens is None or args.ops:
            raise ValueError("train needs --op-weights and --num-tokens, not --ops")
        quotas = {
            op: round(w * args.num_tokens)
            for op, w in _parse_op_weights(args.op_weights).items()
        }
        files = {op: _train_files(args.data_dir, op) for op in quotas}
    else:
        if args.ops is None or args.op_weights or args.num_tokens:
            raise ValueError(f"{args.split} needs --ops only")
        first, last = (int(x) for x in args.ops.split("-"))
        quotas = {op: None for op in range(first, last + 1)}
        suffix = _EVAL_FILE_SUFFIX[args.split]
        files = {
            op: [
                os.path.join(
                    args.data_dir, "composition", args.split, f"op{op}-{suffix}.jsonl"
                )
            ]
            for op in quotas
        }

    tokenizer_file = os.path.join(args.tokenizer_dir, "tokenizer.json")
    if Tokenizer.from_file(tokenizer_file).get_vocab_size() > 2**16:
        raise ValueError("token ids must fit in uint16")
    # Train: leave out problems that are also eval problems (the generator
    # repeats some small problems; ~0.05% of op2-10 train lines).
    excluded = (
        _eval_problem_keys(args.data_dir) if args.split == "train" else frozenset()
    )
    # Fails if the directory exists, before the slow part.
    os.makedirs(args.save_dir)

    lengths = []
    per_op = {}
    with (
        multiprocessing.Pool(
            args.workers, _init_worker, (tokenizer_file, excluded)
        ) as pool,
        open(os.path.join(args.save_dir, "tokens.bin"), "wb") as out,
    ):
        for op, quota in quotas.items():
            num_tokens = num_documents = num_excluded = 0
            for document in _documents(pool, files[op], 2 * args.workers):
                if document is None:
                    num_excluded += 1
                    continue
                out.write(document.tobytes())
                lengths.append(len(document))
                num_tokens += len(document)
                num_documents += 1
                if quota is not None and num_tokens >= quota:
                    break
            if quota is not None and num_tokens < quota:
                raise ValueError(f"op {op}: only {num_tokens} tokens, need {quota}")
            per_op[op] = {
                "documents": num_documents,
                "tokens": num_tokens,
                "excluded_eval_problems": num_excluded,
            }
            print(
                f"op {op}: {num_documents} documents, {num_tokens} tokens, "
                f"{num_excluded} eval problems left out",
                flush=True,
            )

    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    np.save(os.path.join(args.save_dir, "doc_offsets.npy"), offsets)
    with open(tokenizer_file, "rb") as f:
        tokenizer_sha256 = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "split": args.split,
        "num_documents": len(lengths),
        "num_tokens": int(offsets[-1]),
        "per_op": per_op,
        "op_weights": _parse_op_weights(args.op_weights) if args.op_weights else None,
        "files": files,
        "data_dir": args.data_dir,
        "tokenizer_dir": args.tokenizer_dir,
        "tokenizer_json_sha256": tokenizer_sha256,
    }
    with open(os.path.join(args.save_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"{len(lengths)} documents, {offsets[-1]} tokens -> {args.save_dir}")


if __name__ == "__main__":
    main()
