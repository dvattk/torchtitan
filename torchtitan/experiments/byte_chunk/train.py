# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Training loop for the byte-chunk model: one GPU, or one per rank under torchrun
(DDP: every rank reads its own random windows; gradients are averaged).

    torchrun --nproc_per_node 8 -m torchtitan.experiments.byte_chunk.train \\
        --train /mnt/erl/data/tokenized/fineweb_edu_bytes_20B \\
        --val /mnt/erl/data/tokenized/fineweb_edu_bytes_val_10M \\
        --steps 38146 --save-dir /mnt/erl/runs/byte_chunk/<run>

A run restarted with the same ``--save-dir`` resumes from its last checkpoint.
With ``WANDB_PROJECT`` set, rank 0 logs to wandb.
"""

import argparse
import glob
import math
import os
import resource
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from torchtitan.experiments.byte_chunk import ByteChunkConfig, ByteChunkModel

_LOGGED = (
    "bits_per_byte",
    "byte_bits",
    "count_bits",
    "bytes_per_small_chunk",
    "small_chunks_per_big_chunk",
    "bytes_per_big_chunk",
    "max_bytes_per_big_chunk",
)


def _batch(data: np.ndarray, starts: np.ndarray, length: int, device) -> torch.Tensor:
    rows = np.stack([data[s : s + length] for s in starts]).astype(np.int64)
    return torch.from_numpy(rows).to(device)


@torch.no_grad()
def _validate(
    model, data, batch_size: int, length: int, num_batches: int, device
) -> dict:
    model.eval()
    # Fixed, evenly spaced windows: the same bytes every time.
    starts = np.linspace(0, len(data) - length - 1, batch_size * num_batches).astype(
        np.int64
    )
    totals: dict[str, float] = {}
    for i in range(num_batches):
        batch = _batch(
            data, starts[i * batch_size : (i + 1) * batch_size], length, device
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)
        for key in ("bits_per_byte", "byte_bits", "count_bits", "bytes_per_big_chunk"):
            totals[key] = totals.get(key, 0.0) + float(out[key]) / num_batches
    model.train()
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8, help="sequences per GPU")
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ratio-loss-weight", type=float, default=0.03)
    parser.add_argument("--cutter1", default="cosine", choices=["sigmoid", "cosine"])
    parser.add_argument("--cutter2", default="cosine", choices=["sigmoid", "cosine"])
    parser.add_argument("--sample-bytes", type=int, default=300)
    parser.add_argument(
        "--bytes-per-token",
        type=float,
        default=4.489,
        help="for val ppl per token = 2^(bits per byte * this); 4.489: the SmolLM "
        "tokenizer on fineweb_edu_bytes_val_10M",
    )
    parser.add_argument("--save-dir", default=None, help="checkpoints go here")
    parser.add_argument("--save-every", type=int, default=1000)
    args = parser.parse_args()

    distributed = "RANK" in os.environ
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    if distributed:
        dist.init_process_group("nccl")
    # Chunk counts change every step; cuDNN's attention re-plans for every new
    # shape, which costs more than the attention itself.
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(args.seed)  # same initial weights on every rank
    train = np.memmap(os.path.join(args.train, "bytes.bin"), dtype=np.uint8, mode="r")
    val = np.memmap(os.path.join(args.val, "bytes.bin"), dtype=np.uint8, mode="r")

    raw_model = ByteChunkModel(
        ByteChunkConfig(
            ratio_loss_weight=args.ratio_loss_weight,
            cutter1=args.cutter1,
            cutter2=args.cutter2,
        )
    ).to(device)
    decay = [p for p in raw_model.parameters() if p.ndim >= 2]
    no_decay = [p for p in raw_model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.1},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    first_step = 1
    if args.save_dir:
        checkpoints = glob.glob(os.path.join(args.save_dir, "step-*.pt"))
        if checkpoints:
            latest = max(checkpoints, key=lambda p: int(p.rsplit("-", 1)[1][:-3]))
            state = torch.load(latest, map_location=device, weights_only=True)
            raw_model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            first_step = state["step"] + 1
            if rank == 0:
                print(f"resumed from {latest}", flush=True)
    model = (
        DistributedDataParallel(raw_model, device_ids=[device.index])
        if distributed
        else raw_model
    )

    wandb_run = None
    if rank == 0:
        num_params = sum(p.numel() for p in raw_model.parameters())
        print(f"parameters: {num_params:,}  ranks: {world}", flush=True)
        if os.environ.get("WANDB_PROJECT"):
            import wandb

            wandb_run = wandb.init(
                config={**vars(args), "num_params": num_params, "ranks": world}
            )

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return args.lr * (0.3 + 0.7 * 0.5 * (1 + math.cos(math.pi * progress)))

    last, last_step = time.perf_counter(), first_step - 1
    for step in range(first_step, args.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1)
        # The windows of a step depend only on (seed, step, rank), so a resumed
        # run continues the same data order.
        rng = np.random.default_rng([args.seed, step, rank])
        starts = rng.integers(0, len(train) - args.seq_len - 1, args.batch_size)
        batch = _batch(train, starts, args.seq_len, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)
        optimizer.zero_grad(set_to_none=True)
        out["loss"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()
        if rank != 0:
            continue
        if step % args.log_every == 0 or step == first_step:
            torch.cuda.synchronize()
            now = time.perf_counter()
            bytes_per_s = (
                (step - last_step)
                * world
                * args.batch_size
                * args.seq_len
                / (now - last)
            )
            last, last_step = now, step
            metrics = {key: float(out[key]) for key in _LOGGED}
            metrics |= {
                "loss": float(out["loss"]),
                "grad_norm": float(grad_norm),
                "lr": lr_at(step - 1),
                "bytes_per_s": bytes_per_s,
                "gpu_GiB": torch.cuda.max_memory_allocated() / 2**30,
                "host_GiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / 2**20,
            }
            print(
                f"step {step:5d}  loss {metrics['loss']:.4f}  "
                f"bits/byte {metrics['bits_per_byte']:.4f} "
                f"(bytes {metrics['byte_bits']:.4f} + count {metrics['count_bits']:.4f})  "
                f"grad_norm {metrics['grad_norm']:.3f}  "
                f"bytes/small {metrics['bytes_per_small_chunk']:.2f}  "
                f"small/big {metrics['small_chunks_per_big_chunk']:.2f}  "
                f"bytes/big {metrics['bytes_per_big_chunk']:.2f}  "
                f"max bytes/big {int(metrics['max_bytes_per_big_chunk'])}  "
                f"bytes/s {bytes_per_s:,.0f}  "
                f"gpu {metrics['gpu_GiB']:.2f}GiB  host {metrics['host_GiB']:.2f}GiB",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log({f"train/{k}": v for k, v in metrics.items()}, step=step)
        if step % args.val_every == 0 or step == args.steps:
            v = _validate(
                raw_model, val, args.batch_size, args.seq_len, args.val_batches, device
            )
            v["ppl_per_token"] = 2 ** (v["bits_per_byte"] * args.bytes_per_token)
            print(
                f"validate step {step:5d}  ppl/token {v['ppl_per_token']:,.0f}  "
                f"bits/byte {v['bits_per_byte']:.4f} "
                f"(bytes {v['byte_bits']:.4f} + count {v['count_bits']:.4f})  "
                f"bytes/big {v['bytes_per_big_chunk']:.2f}",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log({f"val/{k}": x for k, x in v.items()}, step=step)
            last, last_step = time.perf_counter(), step
        if args.save_dir and (step % args.save_every == 0 or step == args.steps):
            os.makedirs(args.save_dir, exist_ok=True)
            path = os.path.join(args.save_dir, f"step-{step}.pt")
            torch.save(
                {
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "args": vars(args),
                },
                path + ".tmp",
            )
            os.replace(path + ".tmp", path)
            for old in glob.glob(os.path.join(args.save_dir, "step-*.pt")):
                if old != path:
                    os.remove(old)

    if rank == 0:
        raw_model.eval()
        prompt = torch.from_numpy(val[:200].astype(np.int64)).to(device)
        generated = raw_model.generate(
            prompt, max_new_bytes=args.sample_bytes, temperature=0.0
        )
        print("PROMPT:", bytes(prompt.tolist()).decode("utf-8", errors="replace"))
        print(
            "GENERATED:",
            bytes(generated[200:].tolist()).decode("utf-8", errors="replace"),
        )
        if wandb_run is not None:
            wandb_run.finish()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
