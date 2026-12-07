from pathlib import Path
import sys
from typing import Optional
import pandas as pd
import torch
import torch.nn as nn
from torch.nn import functional as F

# Ensure parent directory is on sys.path so `minbpe` can be imported when running as a .py script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minbpe import BasicTokenizer

# Hyperparameters
BLOCK_SIZE = 256
N_EMBD = 384
N_HEAD = 6
N_LAYER = 6
DROPOUT = 0.2
SEED = 3647


def load_tokenizer(model_file: Path | str) -> BasicTokenizer:
    """Load a trained BasicTokenizer from disk."""
    path = Path(model_file)
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer model not found: {path}")
    tokenizer = BasicTokenizer()
    tokenizer.load(model_file=str(path))
    return tokenizer


def get_vocab_size(tokenizer: BasicTokenizer) -> int:
    """Return total vocabulary size including special tokens."""
    return len(tokenizer.vocab) + len(tokenizer.special_tokens)


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(
        self,
        head_size: int,
        n_embd: int = N_EMBD,
        block_size: int = BLOCK_SIZE,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_len, _ = x.shape
        k = self.key(x)  # (B, T, hs)
        q = self.query(x)  # (B, T, hs)

        # Compute causal self-attention affinities
        weights = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)  # (B, T, T)
        weights = weights.masked_fill(self.tril[:seq_len, :seq_len] == 0, float("-inf"))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        v = self.value(x)  # (B, T, hs)
        return weights @ v  # (B, T, hs)


class MultiHeadAttention(nn.Module):
    """Multiple heads of causal self-attention in parallel."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        n_embd: int = N_EMBD,
        block_size: int = BLOCK_SIZE,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.heads = nn.ModuleList(
            [
                Head(head_size, n_embd=n_embd, block_size=block_size, dropout=dropout)
                for _ in range(num_heads)
            ]
        )
        self.projection = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.dropout(self.projection(out))


class FeedForward(nn.Module):
    """Position-wise linear transformation with ReLU activation."""

    def __init__(self, n_embd: int = N_EMBD, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Transformer block: communication (attention) followed by computation (feed-forward)."""

    def __init__(
        self,
        n_embd: int = N_EMBD,
        n_head: int = N_HEAD,
        block_size: int = BLOCK_SIZE,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(
                f"n_embd ({n_embd}) must be divisible by n_head ({n_head})."
            )
        head_size = n_embd // n_head
        self.self_attention = MultiHeadAttention(
            num_heads=n_head,
            head_size=head_size,
            n_embd=n_embd,
            block_size=block_size,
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
    """Decoder-only Transformer language model following a GPT-style architecture."""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int = N_EMBD,
        n_head: int = N_HEAD,
        n_layer: int = N_LAYER,
        block_size: int = BLOCK_SIZE,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.block_size = block_size

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[
                Block(
                    n_embd=n_embd, n_head=n_head, block_size=block_size, dropout=dropout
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
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, seq_len = input_tokens.shape
        if seq_len > self.block_size:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds block_size ({self.block_size})."
            )

        device = input_tokens.device
        token_embedding = self.token_embedding_table(input_tokens)  # (B, T, C)
        positional_embedding = self.position_embedding_table(
            torch.arange(seq_len, device=device)
        )  # (T, C)

        x = token_embedding + positional_embedding  # (B, T, C)
        x = self.blocks(x)  # (B, T, C)
        x = self.final_layer_norm(x)  # (B, T, C)
        logits = self.final_linear_layer(x)  # (B, T, vocab_size)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            _, _, channels = logits.shape
            loss = F.cross_entropy(
                logits.view(batch_size * seq_len, channels),
                targets.view(batch_size * seq_len),
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, input_tokens: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Generate new token indices autoregressively given a prompt tensor."""
        self.eval()
        for _ in range(max_new_tokens):
            cropped_input = input_tokens[:, -self.block_size :]
            logits, _ = self(cropped_input)
            next_token_logits = logits[:, -1, :]  # (B, vocab_size)
            probs = F.softmax(next_token_logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            input_tokens = torch.cat((input_tokens, idx_next), dim=1)
        return input_tokens


def print_model_structure(model: nn.Module, indent: str = "") -> None:
    """Print model hierarchy and parameter counts per submodule."""
    for name, child in model.named_children():
        params = sum(p.numel() for p in child.parameters())
        print(f"{indent}├─ {name}: {child.__class__.__name__} ({params:,} parameters)")
        print_model_structure(child, indent + "│  ")


def get_model_stats(model: nn.Module) -> pd.DataFrame:
    """Return a DataFrame containing parameter counts for each leaf module."""
    stats = []
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            params = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            stats.append(
                {
                    "Layer Name": name,
                    "Type": module.__class__.__name__,
                    "Parameters": params,
                    "Trainable": trainable,
                }
            )
    return pd.DataFrame(stats)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = Path(__file__).resolve().parent
    tokenizer_path = (script_dir / "../output/tokenizer/my_tokenizer.model").resolve()

    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = get_vocab_size(tokenizer)

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        block_size=BLOCK_SIZE,
        dropout=DROPOUT,
    ).to(device)

    total_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Device: {device} | Vocab size: {vocab_size} | Parameters: {total_params_m:.2f}M"
    )

    dummy_input = torch.randint(0, vocab_size, (1, 6), device=device)
    logits, loss = model(dummy_input)
    print(f"Logits shape: {tuple(logits.shape)} | Loss: {loss}")

    print("\nModel Structure:")
    print_model_structure(model)

    stats_df = get_model_stats(model)
    print("\nLeaf Layer Stats:")
    print(stats_df.to_string(index=False))
