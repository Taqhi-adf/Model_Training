from pathlib import Path
import pickle
import sys
from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Ensure repository root is on sys.path so `minbpe` and `transformer` can be imported.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minbpe import RegexTokenizer

try:
    from transformer.model_big_bird import GPTLanguageModel
except ImportError:

    class BigBirdAttentionHead(nn.Module):
        """Causal BigBird attention head combining sliding window, global, and random keys."""

        def __init__(
            self,
            head_size: int,
            n_embd: int,
            block_size: int,
            window_size: int,
            num_global_tokens: int,
            num_random_tokens: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.block_size = block_size
            self.window_size = window_size
            self.num_global_tokens = num_global_tokens
            self.num_random_tokens = num_random_tokens

            self.key = nn.Linear(n_embd, head_size, bias=False)
            self.query = nn.Linear(n_embd, head_size, bias=False)
            self.value = nn.Linear(n_embd, head_size, bias=False)

            causal_mask = torch.tril(
                torch.ones(block_size, block_size, dtype=torch.bool)
            )
            row_idx = torch.arange(block_size).unsqueeze(1)
            col_idx = torch.arange(block_size).unsqueeze(0)

            window_mask = (row_idx - col_idx) < window_size
            global_mask = (col_idx < num_global_tokens) | (row_idx < num_global_tokens)

            rng = torch.Generator().manual_seed(3647)
            random_mask = torch.zeros((block_size, block_size), dtype=torch.bool)
            if num_random_tokens > 0:
                for r in range(block_size):
                    choices = torch.randint(
                        0, max(1, r + 1), (num_random_tokens,), generator=rng
                    )
                    random_mask[r, choices] = True

            sparse_mask = causal_mask & (window_mask | global_mask | random_mask)
            self.register_buffer("sparse_mask", sparse_mask)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, seq_len, _ = x.shape
            k = self.key(x)
            q = self.query(x)
            weights = (q @ k.transpose(-2, -1)) * (k.shape[-1] ** -0.5)
            allowed = self.sparse_mask[:seq_len, :seq_len]
            weights = weights.masked_fill(~allowed, float("-inf"))
            probs = self.dropout(F.softmax(weights, dim=-1))
            v = self.value(x)
            return probs @ v

    class MultiHeadBigBirdAttention(nn.Module):
        """Multiple BigBird sparse attention heads in parallel."""

        def __init__(
            self,
            num_heads: int,
            head_size: int,
            n_embd: int,
            block_size: int,
            window_size: int,
            num_global_tokens: int,
            num_random_tokens: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.heads = nn.ModuleList(
                [
                    BigBirdAttentionHead(
                        head_size=head_size,
                        n_embd=n_embd,
                        block_size=block_size,
                        window_size=window_size,
                        num_global_tokens=num_global_tokens,
                        num_random_tokens=num_random_tokens,
                        dropout=dropout,
                    )
                    for _ in range(num_heads)
                ]
            )
            self.projection = nn.Linear(head_size * num_heads, n_embd)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.cat([head(x) for head in self.heads], dim=-1)
            return self.dropout(self.projection(out))

    class FeedForward(nn.Module):
        """Position-wise linear layer with ReLU activation."""

        def __init__(self, n_embd: int, dropout: float) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd),
                nn.ReLU(),
                nn.Linear(4 * n_embd, n_embd),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class BigBirdBlock(nn.Module):
        """Transformer block with BigBird attention and MLP."""

        def __init__(
            self,
            n_embd: int,
            n_head: int,
            block_size: int,
            window_size: int,
            num_global_tokens: int,
            num_random_tokens: int,
            dropout: float,
        ) -> None:
            super().__init__()
            head_size = n_embd // n_head
            self.self_attention = MultiHeadBigBirdAttention(
                num_heads=n_head,
                head_size=head_size,
                n_embd=n_embd,
                block_size=block_size,
                window_size=window_size,
                num_global_tokens=num_global_tokens,
                num_random_tokens=num_random_tokens,
                dropout=dropout,
            )
            self.feed_forward = FeedForward(n_embd=n_embd, dropout=dropout)
            self.layer_norm_1 = nn.LayerNorm(n_embd)
            self.layer_norm_2 = nn.LayerNorm(n_embd)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attention(self.layer_norm_1(x))
            x = x + self.feed_forward(self.layer_norm_2(x))
            return x

    class GPTLanguageModel(nn.Module):
        """Decoder-only Transformer language model with BigBird sparse attention."""

        def __init__(
            self,
            vocab_size: int,
            block_size: int = 1024,
            n_embd: int = 256,
            n_head: int = 16,
            n_layer: int = 4,
            dropout: float = 0.2,
            device: str | torch.device = "cpu",
            window_size: int = 128,
            num_global_tokens: int = 4,
            num_random_tokens: int = 4,
        ) -> None:
            super().__init__()
            self.block_size = block_size
            self.window_size = window_size
            self.num_global_tokens = num_global_tokens
            self.num_random_tokens = num_random_tokens
            self.device = torch.device(device)
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
            self.blocks = nn.Sequential(
                *[
                    BigBirdBlock(
                        n_embd=n_embd,
                        n_head=n_head,
                        block_size=block_size,
                        window_size=window_size,
                        num_global_tokens=num_global_tokens,
                        num_random_tokens=num_random_tokens,
                        dropout=dropout,
                    )
                    for _ in range(n_layer)
                ]
            )
            self.final_layer_norm = nn.LayerNorm(n_embd)
            self.final_linear_layer = nn.Linear(n_embd, vocab_size)
            self.apply(self._init_weights)

        def _init_weights(self, module: nn.Module) -> None:
            if isinstance(module, (nn.Linear, nn.Embedding)):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

        def forward(
            self,
            input_tokens: torch.Tensor,
            targets: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            batch_size, seq_len = input_tokens.shape
            if seq_len > self.block_size:
                raise ValueError(
                    f"Sequence length ({seq_len}) exceeds block_size ({self.block_size})."
                )
            token_embedding = self.token_embedding_table(input_tokens)
            positional_embedding = self.position_embedding_table(
                torch.arange(seq_len, device=input_tokens.device)
            )
            x = token_embedding + positional_embedding
            x = self.blocks(x)
            x = self.final_layer_norm(x)
            logits = self.final_linear_layer(x)

            loss: Optional[torch.Tensor] = None
            if targets is not None:
                _, _, channels = logits.shape
                loss = F.cross_entropy(
                    logits.view(batch_size * seq_len, channels),
                    targets.view(batch_size * seq_len),
                )
            return logits, loss

        @torch.no_grad()
        def generate(
            self, input_tokens: torch.Tensor, max_new_tokens: int
        ) -> torch.Tensor:
            for _ in range(max_new_tokens):
                cropped_input = input_tokens[:, -self.block_size :]
                logits, _ = self(cropped_input)
                probs = F.softmax(logits[:, -1, :], dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                input_tokens = torch.cat((input_tokens, idx_next), dim=1)
            return input_tokens


BLOCK_SIZE = 1024
N_EMBD = 256
N_HEAD = 16
NUM_KV_HEADS = 4
N_LAYER = 4
DROPOUT = 0.2
BATCH_SIZE = 4
WINDOW_SIZE = 128
NUM_GLOBAL_TOKENS = 4
NUM_RANDOM_TOKENS = 4
NUM_EPOCHS = 1
GRADIENT_ACCUMULATION_STEPS = 8
EVAL_INTERVAL = 5000 // GRADIENT_ACCUMULATION_STEPS
SAVE_INTERVAL = 10000 // GRADIENT_ACCUMULATION_STEPS
EVAL_BATCHES = 1000
MAX_LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 3e-5
WARMUP_RATIO = 0.1
TRAIN_SPLIT_RATIO = 0.9
SAVE_CHECKPOINTS = False
SEED = 3647


def load_tokenizer(model_file: Path) -> RegexTokenizer:
    """Load trained RegexTokenizer from disk."""
    if not model_file.exists() or not model_file.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {model_file}")
    tokenizer = RegexTokenizer()
    tokenizer.load(model_file=str(model_file))
    return tokenizer


def get_vocab_size(tokenizer: RegexTokenizer) -> int:
    """Return total vocabulary size including special tokens."""
    return len(tokenizer.vocab) + len(tokenizer.special_tokens)


def load_memmap_data(npy_path: Path) -> np.memmap:
    """Load encoded token array as a read-only memory-mapped array."""
    if not npy_path.exists() or not npy_path.is_file():
        raise FileNotFoundError(f"Encoded dataset not found: {npy_path}")
    return np.load(npy_path, mmap_mode="r")


def get_evaluation_indices(
    split: str,
    data_len: int,
    split_index: int,
    block_size: int,
    eval_batches: int,
) -> torch.Tensor:
    """Sample fixed block indices for repeatable periodic loss estimation."""
    start, end = (0, split_index) if split == "train" else (split_index, data_len)
    num_blocks = (end - start - 1) // block_size
    if num_blocks <= 0:
        raise ValueError(
            f"Not enough blocks in '{split}' split for block_size={block_size}."
        )
    return torch.randint(0, num_blocks, (eval_batches,))


def get_batch_for_loss_estimation(
    split: str,
    block_indices: list[int],
    data: np.memmap,
    split_index: int,
    block_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load a batch of sequence pairs from specified block indices."""
    start = 0 if split == "train" else split_index
    x_list = []
    y_list = []
    for idx in block_indices:
        block_start = start + (idx * block_size)
        x_list.append(data[block_start : block_start + block_size])
        y_list.append(data[block_start + 1 : block_start + block_size + 1])

    x_batch = torch.from_numpy(np.asarray(x_list, dtype=np.int64)).to(device)
    y_batch = torch.from_numpy(np.asarray(y_list, dtype=np.int64)).to(device)
    return x_batch, y_batch


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    eval_indices: Dict[str, torch.Tensor],
    data: np.memmap,
    split_index: int,
    block_size: int,
    device: torch.device,
) -> Dict[str, float]:
    """Estimate mean cross-entropy loss across pre-sampled evaluation block indices."""
    model.eval()
    output: Dict[str, float] = {}
    for split in ("train", "val"):
        losses: list[float] = []
        for idx in eval_indices[split].tolist():
            x_batch, y_batch = get_batch_for_loss_estimation(
                split=split,
                block_indices=[idx],
                data=data,
                split_index=split_index,
                block_size=block_size,
                device=device,
            )
            _, loss = model(x_batch, y_batch)
            losses.append(loss.item())
        output[split] = sum(losses) / len(losses)
    model.train()
    return output


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    file_path: Path,
) -> None:
    """Save model state, optimizer state, epoch, and loss to disk."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    torch.save(checkpoint, file_path)


def plot_losses(
    train_losses: list[float],
    val_losses: list[float],
    save_path: Optional[Path] = None,
) -> None:
    """Plot training and validation loss curves over evaluation steps."""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Evaluation Step")
    plt.ylim(bottom=0)
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Over Time")
    plt.legend()
    plt.grid(True)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def save_loss_histories(
    train_losses: list[float],
    val_losses: list[float],
    loss_dir: Path,
) -> None:
    """Persist train and validation loss lists as pickle files."""
    loss_dir.mkdir(parents=True, exist_ok=True)
    with (loss_dir / "train_losses.pkl").open("wb") as f:
        pickle.dump(train_losses, f)
    with (loss_dir / "val_losses.pkl").open("wb") as f:
        pickle.dump(val_losses, f)


def main() -> None:
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    script_dir = Path(__file__).resolve().parent
    tokenizer_path = (
        script_dir / "../output/tokenizer/darija_tokenizer.model"
    ).resolve()
    encoded_data_path = (
        script_dir / "../output/encoded_data/encoded_atlaset.npy"
    ).resolve()
    checkpoint_dir = (script_dir / "../output/pre_training/big_bird").resolve()
    loss_dir = (script_dir / "../loss_values/pre_training/big_bird").resolve()
    loss_plot_path = loss_dir / "loss_curve.png"

    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = get_vocab_size(tokenizer)

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        dropout=DROPOUT,
        device=device,
        window_size=WINDOW_SIZE,
        num_global_tokens=NUM_GLOBAL_TOKENS,
        num_random_tokens=NUM_RANDOM_TOKENS,
    ).to(device)

    param_millions = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Device: {device} | Vocab size: {vocab_size} | Parameters: {param_millions:.2f}M"
    )

    data = load_memmap_data(encoded_data_path)
    print(f"Data shape: {data.shape}")

    split_index = int(TRAIN_SPLIT_RATIO * len(data))
    print(f"Split index: {split_index}")

    eval_indices = {
        "train": get_evaluation_indices(
            "train", len(data), split_index, BLOCK_SIZE, EVAL_BATCHES
        ),
        "val": get_evaluation_indices(
            "val", len(data), split_index, BLOCK_SIZE, EVAL_BATCHES
        ),
    }

    non_overlapping_blocks = (split_index - 1) // BLOCK_SIZE
    total_batches_per_epoch = non_overlapping_blocks // BATCH_SIZE
    max_iters = total_batches_per_epoch * NUM_EPOCHS
    optimizer_steps_total = max_iters // GRADIENT_ACCUMULATION_STEPS
    warmup_iters = int(WARMUP_RATIO * optimizer_steps_total)
    cosine_steps = max(1, optimizer_steps_total - warmup_iters)

    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LEARNING_RATE)
    scheduler = CosineAnnealingLR(
        optimizer=optimizer,
        T_max=cosine_steps,
        eta_min=MIN_LEARNING_RATE,
    )

    batches_processed_total = 0
    optimizer_steps = 0
    train_losses: list[float] = []
    val_losses: list[float] = []
    last_loss_val = float("nan")

    print(f"Total non-overlapping blocks: {non_overlapping_blocks}")
    print(f"Batches per epoch: {total_batches_per_epoch}")
    print(f"Total optimizer steps (max_iters): {max_iters}")
    print(f"Warmup iterations: {warmup_iters}")

    for epoch in range(NUM_EPOCHS):
        print(f"Starting epoch {epoch + 1}/{NUM_EPOCHS}")
        model.train()
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(
            range(0, non_overlapping_blocks, BATCH_SIZE),
            desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}",
            total=total_batches_per_epoch,
        )

        for i in pbar:
            x_list = []
            y_list = []
            batch_end_index = min(i + BATCH_SIZE, non_overlapping_blocks)

            for block_idx in range(i, batch_end_index):
                block_start = block_idx * block_size
                x_list.append(data[block_start : block_start + block_size])
                y_list.append(data[block_start + 1 : block_start + block_size + 1])

            if not x_list:
                continue

            x_batch = torch.from_numpy(np.asarray(x_list, dtype=np.int64)).to(device)
            y_batch = torch.from_numpy(np.asarray(y_list, dtype=np.int64)).to(device)

            _, loss = model(x_batch, y_batch)
            last_loss_val = loss.item()
            scaled_loss = loss / GRADIENT_ACCUMULATION_STEPS
            scaled_loss.backward()

            batches_processed_total += 1

            if batches_processed_total % GRADIENT_ACCUMULATION_STEPS == 0:
                optimizer_steps += 1

                if warmup_iters > 0 and optimizer_steps < warmup_iters:
                    lr_now = MAX_LEARNING_RATE * optimizer_steps / warmup_iters
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = lr_now
                elif warmup_iters > 0 and optimizer_steps == warmup_iters:
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = MAX_LEARNING_RATE

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if optimizer_steps >= warmup_iters:
                    scheduler.step()

                current_lr = optimizer.param_groups[0]["lr"]
                pbar.set_postfix(
                    loss=f"{last_loss_val:.4f}",
                    lr=f"{current_lr:.6f}",
                    step=f"{optimizer_steps}/{optimizer_steps_total}",
                )

                if EVAL_INTERVAL > 0 and optimizer_steps % EVAL_INTERVAL == 0:
                    eval_losses = estimate_loss(
                        model=model,
                        eval_indices=eval_indices,
                        data=data,
                        split_index=split_index,
                        block_size=BLOCK_SIZE,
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

                if SAVE_INTERVAL > 0 and optimizer_steps % SAVE_INTERVAL == 0:
                    print(f"\nCheckpoint interval reached at step {optimizer_steps}.")
                    if SAVE_CHECKPOINTS:
                        save_checkpoint(
                            model=model,
                            optimizer=optimizer,
                            epoch=epoch + 1,
                            loss=last_loss_val,
                            file_path=checkpoint_dir
                            / f"checkpoint_step_{optimizer_steps}.pth",
                        )

    if batches_processed_total % GRADIENT_ACCUMULATION_STEPS != 0:
        optimizer_steps += 1
        if warmup_iters > 0 and optimizer_steps < warmup_iters:
            lr_now = MAX_LEARNING_RATE * optimizer_steps / warmup_iters
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_now

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        print(f"\nPerformed final optimizer step ({optimizer_steps}).")
        if optimizer_steps >= warmup_iters:
            scheduler.step()

    print("\nEvaluating final loss...")
    final_eval = estimate_loss(
        model=model,
        eval_indices=eval_indices,
        data=data,
        split_index=split_index,
        block_size=BLOCK_SIZE,
        device=device,
    )
    if SAVE_CHECKPOINTS:
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=NUM_EPOCHS,
            loss=final_eval["val"],
            file_path=checkpoint_dir / f"checkpoint_final_step_{optimizer_steps}.pth",
        )

    save_loss_histories(train_losses, val_losses, loss_dir=loss_dir)
    print(f"Saved loss histories to: {loss_dir}")
    print("Training finished.")

    plot_losses(train_losses, val_losses, save_path=loss_plot_path)


if __name__ == "__main__":
    main()
