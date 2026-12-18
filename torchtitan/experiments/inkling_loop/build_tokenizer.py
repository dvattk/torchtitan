# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Train the byte-level BPE tokenizer for the Interplay data.

Same design as the Interplay paper's tokenizer (byte-level BPE, the same
section tags, vocab cap 4096, min frequency 2), with its pre-split regex
fixed: theirs is a raw string with doubled backslashes (``r"\\\\p{L}"``), so
the letter and number rules never match and words are cut at every
``s``/``p``/``L``/``N``.

Examples are sampled evenly over the requested ops from the composition
train shards (never val/test/heldout, never the shard reserved for RL) and
formatted exactly as for pretraining. Section tags are added as special
tokens, so BPE trains only on the text between them.

    python -m torchtitan.experiments.inkling_loop.build_tokenizer \\
        --data-dir /mnt/erl/data/raw/interplay \\
        --save-dir /mnt/erl/data/tokenizers/interplay_bpe_op2-20 \\
        --ops 2-20 --examples-per-op 10000
"""

import argparse
import hashlib
import json
import os
import random
import re

from tokenizers import decoders, models, pre_tokenizers, Regex, Tokenizer, trainers

BOS, EOS, PAD = "[BOS]", "[EOS]", "[PAD]"
SECTION_TAGS = [
    "<question>",
    "</question>",
    "<solution>",
    "</solution>",
    "<answer>",
    "</answer>",
]
SPECIAL_TOKENS = [PAD, BOS, EOS, *SECTION_TAGS]

# Numbers in chunks of 1-3 digits; words and punctuation runs keep one
# optional leading space; whitespace runs before a word leave that word its
# space (GPT-4 style, without the contraction rules).
PRE_SPLIT_PATTERN = r"\p{N}{1,3}| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

_SPECIAL_SPLIT = re.compile("|".join(re.escape(t) for t in SPECIAL_TOKENS))


def format_example(example: dict) -> str:
    """Pretraining text of one example (the Interplay format, without BOS/EOS)."""
    problem = f"{example['problem'].strip()} {example['question'].strip()}".strip()
    solution = example["solution"].strip()
    body, has_answer, answer = solution.rpartition("Answer:")
    if not has_answer:
        return f"<question> {problem} </question> <solution> {solution} </solution>"
    answer = re.sub(r"[\s.]*$", "", answer.strip().splitlines()[0])
    text = f"<question> {problem} </question> <solution> {body.rstrip()} </solution>"
    return f"{text} <answer> {answer} </answer>" if answer else text


def _train_files(data_dir: str, op: int) -> list[str]:
    op_dir = os.path.join(data_dir, "composition", "train", str(op))
    return sorted(
        os.path.join(op_dir, name)
        for name in os.listdir(op_dir)
        if name.endswith(".jsonl") and "used_in_RL" not in name
    )


def sample_examples(
    data_dir: str, ops: list[int], examples_per_op: int, seed: int
) -> list[str]:
    """Random lines from each op's train shards (random byte offset, next full line)."""
    rng = random.Random(seed)
    texts = []
    for op in ops:
        files = _train_files(data_dir, op)
        sizes = [os.path.getsize(path) for path in files]
        handles = [open(path, "rb") for path in files]
        try:
            for _ in range(examples_per_op):
                i = rng.choices(range(len(files)), weights=sizes)[0]
                handle = handles[i]
                handle.seek(rng.randrange(sizes[i]))
                handle.readline()  # skip the partial line
                line = handle.readline()
                if not line:  # the offset was in the last line: wrap around
                    handle.seek(0)
                    line = handle.readline()
                texts.append(format_example(json.loads(line)))
        finally:
            for handle in handles:
                handle.close()
    return texts


def build_tokenizer(texts: list[str], vocab_size: int, min_frequency: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRE_SPLIT_PATTERN), behavior="isolated"),
            # use_regex=False: our pattern above is the only split.
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    # Train on the text between special tokens, which is what encoding sees.
    pieces = (piece for text in texts for piece in _SPECIAL_SPLIT.split(text) if piece)
    tokenizer.train_from_iterator(pieces, trainer=trainer)
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--ops", required=True, help="Inclusive range, e.g. 2-20.")
    parser.add_argument("--examples-per-op", type=int, required=True)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    first, last = (int(x) for x in args.ops.split("-"))
    ops = list(range(first, last + 1))
    # Fails if the directory exists, before the slow sampling.
    os.makedirs(args.save_dir)

    texts = sample_examples(args.data_dir, ops, args.examples_per_op, args.seed)
    tokenizer = build_tokenizer(texts, args.vocab_size, args.min_frequency)

    tokenizer_path = os.path.join(args.save_dir, "tokenizer.json")
    tokenizer.save(tokenizer_path)
    # Read by torchtitan's HuggingFaceTokenizer, which adds BOS/EOS itself.
    with open(os.path.join(args.save_dir, "tokenizer_config.json"), "w") as f:
        json.dump(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": BOS,
                "eos_token": EOS,
                "pad_token": PAD,
                "additional_special_tokens": SECTION_TAGS,
            },
            f,
            indent=2,
        )
    with open(tokenizer_path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(args.save_dir, "manifest.json"), "w") as f:
        json.dump(
            {
                "vocab_size": tokenizer.get_vocab_size(),
                "vocab_size_cap": args.vocab_size,
                "min_frequency": args.min_frequency,
                "pre_split_pattern": PRE_SPLIT_PATTERN,
                "special_tokens": SPECIAL_TOKENS,
                "data_dir": args.data_dir,
                "ops": ops,
                "examples_per_op": args.examples_per_op,
                "seed": args.seed,
                "tokenizer_json_sha256": sha256,
            },
            f,
            indent=2,
        )
    print(f"vocab size {tokenizer.get_vocab_size()}, saved to {args.save_dir}")


if __name__ == "__main__":
    main()
