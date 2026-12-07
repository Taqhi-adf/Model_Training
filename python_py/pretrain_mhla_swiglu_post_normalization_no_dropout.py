import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Ensure project root / parent directory is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from minbpe import RegexTokenizer
from transformer.model_multi_head_latent_attention_swiglu_post_normalization_no_dropout import (
    GPTLanguageModel,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pre-train GPTLanguageModel with Multi-Head Latent Attention "
            "(SwiGLU + Post-Normalization + No Dropout)."
        )
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["non-overlapping", "overlapping"],
        default="non-overlapping",
        help="Batch sampling mode: 'non-overlapping' or 'overlapping'.",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default="../output/tokenizer/darija_tokenizer.model",
        help="Path to the trained RegexTokenizer model file.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="../output/encoded_data/encoded_atlaset.npy",
        help="Path to the memory-mapped encoded token array (.npy).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="../output/pre_training/multi_head_latent_attention_swiglu_post_normalization_no_dropout",
        help="Directory to save model checkpoints.",
    )
    parser.add_argument(
        "--loss-dir",
        type=str,
        default="../loss_values/multi_head_latent_attention_swiglu_post_normalization_no_dropout",
        help="Directory to save train/val loss pickles and plots.",
    )
    parser.add_argument("--seed", type=int, default=3647, help="Random seed.")
    parser.add_argument("--block-size", type=int, default=1024, help="Context length.")
    parser.add_argument("--n-embd", type=int, default=256, help="Embedding dimension.")
    parser.add_argument("--n-head", type=int, default=16, help="Number of attention heads.")
    parser.add_argument("--n-layer", type=int, default=4, help="Number of transformer layers.")
    parser.add_argument("--batch-size", type=int, default=4, help="Micro-batch size.")
    parser.add_argument("--num-lats", type=int, default=64, help="Number of latent vectors.")
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=8,
        help="Number of micro-batches per optimizer step.",
    )
    parser.add_argument("--num-epochs", type=int, default=1, help="Number of training epochs.")
    parser.add_argument(
        "--max-lr",
        type=float,
        default=3e-4,
        help="Peak learning rate after warmup.",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=3e-5,
        help="Minimum learning rate at end of cosine decay.",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Fraction of optimizer steps spent in linear warmup.",
    )
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=1000,
        help="Number of random blocks used during periodic loss estimation.",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=None,
        help="Evaluate every N optimizer steps (default: 5000 // grad_accum_steps).",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=None,
        help="Save checkpoint every N optimizer steps (default: 10000 // grad_accum_steps).",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient norm clipping threshold (<= 0 disables clipping).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable displaying/saving loss curve plot.",
    )
    return parser.parse_args()


def get_vocab_size(tokenizer: RegexTokenizer) -> int:
    vocab = tokenizer.vocab
    special_tokens = tokenizer.special_tokens
    return len(vocab) + len(special_tokens)


def get_evaluation_indices(
    split: str,
    eval_batches: int,
    split_index: int,
    data_len: int,
    block_size: int,
) -> torch.Tensor:
    if split == "train":
        start, end = 0, split_index
    elif split == "val":
        start, end = split_index, data_len
    else:
        raise ValueError(f"Unknown split: {split}")

    num_blocks = (end - start - 1) // block_size
    if num_blocks <= 0:
        raise ValueError(
            f"Not enough tokens in '{split}' split ({end - start}) for block_size={block_size}."
        )
    return torch.randint(0, num_blocks, (eval_batches,))


def get_batch_for_loss_estimation(
    split: str,
    block_indices: list[int],
    data: np.ndarray,
    split_index: int,
    block_size: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    start = 0 if split == "train" else split_index
    x_batch, y_batch = [], []
    for i in block_indices:
        block_start = start + (i * block_size)
        x = data[block_start : block_start + block_size]
        y = data[block_start + 1 : block_start + block_size + 1]
        x_batch.append(x)
        y_batch.append(y)

    x_tensor = torch.tensor(np.array(x_batch), dtype=torch.long, device=device)
    y_tensor = torch.tensor(np.array(y_batch), dtype=torch.long, device=device)
    return x_tensor, y_tensor


@torch.no_grad()
def estimate_loss(
    model: GPTLanguageModel,
    eval_indices: Dict[str, torch.Tensor],
    data: np.ndarray,
    split_index: int,
    block_size: int,
    device: str,
) -> Dict[str, float]:
    model.eval()
    output: Dict[str, float] = {}
    for split in ["train", "val"]:
        losses = []
        indices = eval_indices[split]
        for idx in indices:
            x, y = get_batch_for_loss_estimation(
                split=split,
                block_indices=[int(idx.item())],
                data=data,
                split_index=split_index,
                block_size=block_size,
                device=device,
            )
            _, loss = model(x, y)
            losses.append(float(loss.item()))
        output[split] = sum(losses) / max(len(losses), 1)
    model.train()
    return output


def save_checkpoint(
    model: GPTLanguageModel,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineAnnealingLR | None,
    epoch: int,
    step: int,
    loss: float,
    file_path: str | Path,
) -> None:
    out_path = Path(file_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "loss": loss,
    }
    torch.save(checkpoint, out_path)


def update_learning_rate(
    optimizer: torch.optim.Optimizer,
    optimizer_steps: int,
    warmup_iters: int,
    max_lr: float,
) -> float:
    if warmup_iters > 0 and optimizer_steps < warmup_iters:
        lr = max_lr * optimizer_steps / warmup_iters
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
    elif warmup_iters > 0 and optimizer_steps == warmup_iters:
        for param_group in optimizer.param_groups:
            param_group["lr"] = max_lr
    return float(optimizer.param_groups[0]["lr"])


def train_non_overlapping(
    args: argparse.Namespace,
    model: GPTLanguageModel,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineAnnealingLR,
    data: np.ndarray,
    split_index: int,
    eval_indices: Dict[str, torch.Tensor],
    device: str,
    eval_interval: int,
    save_interval: int,
) -> Tuple[list[float], list[float], int]:
    non_overlapping_blocks = (split_index - 1) // args.block_size
    total_batches_per_epoch = non_overlapping_blocks // args.batch_size
    max_iters = total_batches_per_epoch * args.num_epochs
    optimizer_steps_total = max(1, max_iters // args.gradient_accumulation_steps)
    warmup_iters = int(args.warmup_ratio * optimizer_steps_total)

    batches_processed_total = 0
    optimizer_steps = 0
    last_loss_val = float("nan")
    train_losses: list[float] = []
    val_losses: list[float] = []

    optimizer.zero_grad(set_to_none=True)

    print("Mode: non-overlapping")
    print(f"Total non-overlapping blocks: {non_overlapping_blocks}")
    print(f"Batches per epoch: {total_batches_per_epoch}")
    print(f"Total optimizer steps (max_iters): {max_iters}")
    print(f"Warmup iterations: {warmup_iters}")

    for epoch in range(args.num_epochs):
        print(f"Starting epoch {epoch + 1}/{args.num_epochs}")
        model.train()

        pbar = tqdm(
            iterable=range(0, non_overlapping_blocks, args.batch_size),
            desc=f"Epoch {epoch + 1}/{args.num_epochs}",
            total=total_batches_per_epoch,
        )

        for i in pbar:
            x_batch, y_batch = [], []
            batch_end_index = min(i + args.batch_size, non_overlapping_blocks)

            for block_idx in range(i, batch_end_index):
                block_start = block_idx * args.block_size
                x = data[block_start : block_start + args.block_size]
                y = data[block_start + 1 : block_start + args.block_size + 1]
                x_batch.append(x)
                y_batch.append(y)

            if not x_batch:
                continue

            x_tensor = torch.tensor(np.array(x_batch), dtype=torch.long, device=device)
            y_tensor = torch.tensor(np.array(y_batch), dtype=torch.long, device=device)

            _, loss = model(x_tensor, y_tensor)
            loss_val = float(loss.item())
            last_loss_val = loss_val
            scaled_loss = loss / args.gradient_accumulation_steps
            scaled_loss.backward()

            batches_processed_total += 1

            if batches_processed_total % args.gradient_accumulation_steps == 0:
                optimizer_steps += 1
                update_learning_rate(optimizer, optimizer_steps, warmup_iters, args.max_lr)

                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if optimizer_steps >= warmup_iters:
                    scheduler.step()

                current_lr = float(optimizer.param_groups[0]["lr"])
                pbar.set_postfix(
                    loss=f"{loss_val:.4f}",
                    lr=f"{current_lr:.6f}",
                    step=f"{optimizer_steps}/{optimizer_steps_total}",
                )

                if eval_interval > 0 and optimizer_steps % eval_interval == 0:
                    eval_losses = estimate_loss(
                        model=model,
                        eval_indices=eval_indices,
                        data=data,
                        split_index=split_index,
                        block_size=args.block_size,
                        device=device,
                    )
                    print(
                        f"\nStep {optimizer_steps}: "
                        f"train loss {eval_losses['train']:.4f}, "
                        f"val loss {eval_losses['val']:.4f}, "
                        f"lr {current_lr:.6f}"
                    )
                    train_losses.append(eval_losses["train"])
                    val_losses.append(eval_losses["val"])
                    model.train()

                if save_interval > 0 and optimizer_steps % save_interval == 0:
                    ckpt_path = (
                        Path(args.checkpoint_dir) / f"checkpoint_step_{optimizer_steps}.pth"
                    )
                    print(f"\nSaving checkpoint at step {optimizer_steps} to {ckpt_path}...")
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch + 1,
                        step=optimizer_steps,
                        loss=loss_val,
                        file_path=ckpt_path,
                    )

    if batches_processed_total % args.gradient_accumulation_steps != 0:
        optimizer_steps += 1
        update_learning_rate(optimizer, optimizer_steps, warmup_iters, args.max_lr)
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        print(f"\nPerformed final optimizer step ({optimizer_steps}).")
        if optimizer_steps >= warmup_iters:
            scheduler.step()

    final_val_loss = estimate_loss(
        model=model,
        eval_indices=eval_indices,
        data=data,
        split_index=split_index,
        block_size=args.block_size,
        device=device,
    )["val"]
    final_ckpt_path = (
        Path(args.checkpoint_dir) / f"checkpoint_final_step_{optimizer_steps}.pth"
    )
    print(f"\nSaving final checkpoint to {final_ckpt_path}...")
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=args.num_epochs,
        step=optimizer_steps,
        loss=final_val_loss if not np.isnan(final_val_loss) else last_loss_val,
        file_path=final_ckpt_path,
    )

    return train_losses, val_losses, optimizer_steps


def train_overlapping(
    args: argparse.Namespace,
    model: GPTLanguageModel,
    optimizer: torch.optim.Optimizer,
    data: np.ndarray,
    split_index: int,
    eval_indices: Dict[str, torch.Tensor],
    device: str,
    eval_interval: int,
    save_interval: int,
) -> Tuple[list[float], list[float], int]:
    total_data_to_process = split_index - args.block_size
    total_batches = total_data_to_process // args.batch_size
    batches_processed = 0
    optimizer_steps = 0
    last_loss_val = float("nan")
    train_losses: list[float] = []
    val_losses: list[float] = []

    optimizer.zero_grad(set_to_none=True)

    print("Mode: overlapping")
    print(f"Total tokens to process: {total_data_to_process}")
    print(f"Total micro-batches: {total_batches}")

    for epoch in range(args.num_epochs):
        print(f"Starting epoch {epoch + 1}/{args.num_epochs}")
        model.train()

        pbar = tqdm(
            iterable=range(0, total_data_to_process, args.batch_size),
            desc=f"Epoch {epoch + 1}/{args.num_epochs} (overlapping)",
            total=total_batches,
        )

        for i in pbar:
            x_batch, y_batch = [], []
            batch_end = min(i + args.batch_size, total_data_to_process)
            for j in range(i, batch_end):
                x_batch.append(data[j : j + args.block_size])
                y_batch.append(data[j + 1 : j + args.block_size + 1])

            if not x_batch:
                continue

            x_tensor = torch.tensor(np.array(x_batch), dtype=torch.long, device=device)
            y_tensor = torch.tensor(np.array(y_batch), dtype=torch.long, device=device)

            _, loss = model(x_tensor, y_tensor)
            loss_val = float(loss.item())
            last_loss_val = loss_val
            scaled_loss = loss / args.gradient_accumulation_steps
            scaled_loss.backward()

            batches_processed += 1

            if batches_processed % args.gradient_accumulation_steps == 0:
                optimizer_steps += 1
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                pbar.set_postfix(loss=f"{loss_val:.4f}", step=optimizer_steps)

            if eval_interval > 0 and batches_processed % eval_interval == 0:
                eval_losses = estimate_loss(
                    model=model,
                    eval_indices=eval_indices,
                    data=data,
                    split_index=split_index,
                    block_size=args.block_size,
                    device=device,
                )
                print(
                    f"\nBatch {batches_processed} (Step {optimizer_steps}): "
                    f"train loss {eval_losses['train']:.4f}, "
                    f"val loss {eval_losses['val']:.4f}"
                )
                train_losses.append(eval_losses["train"])
                val_losses.append(eval_losses["val"])
                model.train()

            if save_interval > 0 and batches_processed % save_interval == 0:
                ckpt_path = (
                    Path(args.checkpoint_dir) / f"checkpoint_batch_{batches_processed}.pth"
                )
                print(f"\nSaving checkpoint at batch {batches_processed} to {ckpt_path}...")
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=None,
                    epoch=epoch + 1,
                    step=batches_processed,
                    loss=loss_val,
                    file_path=ckpt_path,
                )

    if batches_processed % args.gradient_accumulation_steps != 0:
        optimizer_steps += 1
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    final_ckpt_path = Path(args.checkpoint_dir) / f"checkpoint_final_batch_{batches_processed}.pth"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=args.num_epochs,
        step=batches_processed,
        loss=last_loss_val,
        file_path=final_ckpt_path,
    )

    return train_losses, val_losses, optimizer_steps


def save_losses_and_plot(
    train_losses: list[float],
    val_losses: list[float],
    loss_dir: str | Path,
    no_plot: bool,
) -> None:
    out_dir = Path(loss_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_pkl = out_dir / "train_losses.pkl"
    val_pkl = out_dir / "val_losses.pkl"

    with open(train_pkl, "wb") as f:
        pickle.dump(train_losses, f)
    with open(val_pkl, "wb") as f:
        pickle.dump(val_losses, f)

    print(f"Saved loss histories to {train_pkl} and {val_pkl}")

    if no_plot:
        return

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Evaluation Step")
    plt.ylim(bottom=0)
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Over Time")
    plt.legend()
    plt.grid(True)

    plot_path = out_dir / "loss_curve.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Saved loss curve plot to {plot_path}")

    # Display if running in an interactive/notebook backend
    if os.environ.get("DISPLAY") or "ipykernel" in sys.modules:
        plt.show()
    plt.close()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. Load tokenizer
    tokenizer = RegexTokenizer()
    tokenizer.load(model_file=args.tokenizer_path)
    vocab_size = get_vocab_size(tokenizer)
    print(f"Vocab size: {vocab_size}")

    # 2. Initialize model (no dropout argument in this variant)
    q_comp_dim = args.n_embd // 2
    head_dim = args.n_embd // args.n_head
    kv_comp_dim = 4 * head_dim

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        block_size=args.block_size,
        n_layer=args.n_layer,
        device=device,
        q_compression_dim=q_comp_dim,
        kv_compression_dim=kv_comp_dim,
    ).to(device)

    param_count_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{param_count_m:.2f}M parameters")

    # 3. Load memory-mapped dataset & split 90/10
    data = np.load(args.data_path, mmap_mode="r")
    print("Data shape:", data.shape)
    split_index = int(0.9 * len(data))
    print(f"Split index (90% train): {split_index}")

    # 4. Precompute evaluation block indices
    eval_indices = {
        "train": get_evaluation_indices(
            "train", args.eval_batches, split_index, len(data), args.block_size
        ),
        "val": get_evaluation_indices(
            "val", args.eval_batches, split_index, len(data), args.block_size
        ),
    }

    eval_interval = (
        args.eval_interval
        if args.eval_interval is not None
        else (5000 // args.gradient_accumulation_steps)
    )
    save_interval = (
        args.save_interval
        if args.save_interval is not None
        else (10000 // args.gradient_accumulation_steps)
    )

    if args.mode == "non-overlapping":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr)
        non_overlapping_blocks = (split_index - 1) // args.block_size
        total_batches_per_epoch = non_overlapping_blocks // args.batch_size
        max_iters = total_batches_per_epoch * args.num_epochs
        optimizer_steps_total = max(1, max_iters // args.gradient_accumulation_steps)
        warmup_iters = int(args.warmup_ratio * optimizer_steps_total)
        scheduler = CosineAnnealingLR(
            optimizer=optimizer,
            T_max=max(1, optimizer_steps_total - warmup_iters),
            eta_min=args.min_lr,
        )
        train_losses, val_losses, _ = train_non_overlapping(
            args=args,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            data=data,
            split_index=split_index,
            eval_indices=eval_indices,
            device=device,
            eval_interval=eval_interval,
            save_interval=save_interval,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr)
        train_losses, val_losses, _ = train_overlapping(
            args=args,
            model=model,
            optimizer=optimizer,
            data=data,
            split_index=split_index,
            eval_indices=eval_indices,
            device=device,
            eval_interval=eval_interval,
            save_interval=save_interval,
        )

    # 5. Save loss curves and plot
    save_losses_and_plot(
        train_losses=train_losses,
        val_losses=val_losses,
        loss_dir=args.loss_dir,
        no_plot=args.no_plot,
    )
    print("Training finished.")


if __name__ == "__main__":
    main()
