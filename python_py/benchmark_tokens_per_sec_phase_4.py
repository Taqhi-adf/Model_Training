import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch

# Ensure parent / project root is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from minbpe import RegexTokenizer
from transformer.best_model_phase_4 import GPTLanguageModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark tokens/sec throughput for GPTLanguageModel (best_model_phase_4)."
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default="../output/tokenizer/darija_tokenizer.model",
        help="Path to the trained RegexTokenizer model file.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Optional path to a .pth checkpoint file to load model weights.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="salam labas",
        help="Prompt string to encode and feed into generation.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=3,
        help="Number of timed generation runs.",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Number of untimed warm-up runs before benchmarking.",
    )
    parser.add_argument(
        "--num-generated-tokens",
        type=int,
        default=1000,
        help="Number of new tokens to generate per run.",
    )
    parser.add_argument("--seed", type=int, default=3647, help="Random seed.")
    parser.add_argument("--block-size", type=int, default=1024, help="Maximum context window.")
    parser.add_argument("--n-embd", type=int, default=256, help="Embedding dimension.")
    parser.add_argument("--n-head", type=int, default=16, help="Number of attention heads.")
    parser.add_argument(
        "--num-kv-heads",
        type=int,
        default=4,
        help="Number of key/value heads (retained for configuration consistency).",
    )
    parser.add_argument("--n-layer", type=int, default=4, help="Number of transformer layers.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size reference parameter.",
    )
    parser.add_argument(
        "--decode-sample",
        action="store_true",
        help="Decode and print a preview of the last generated sequence.",
    )
    return parser.parse_args()


def get_vocab_size(tokenizer: RegexTokenizer) -> int:
    vocab = tokenizer.vocab
    special_tokens = tokenizer.special_tokens
    return len(vocab) + len(special_tokens)


def load_model_weights(
    model: GPTLanguageModel,
    checkpoint_path: Optional[str],
    device: str,
) -> None:
    if not checkpoint_path:
        return
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

    checkpoint = torch.load(ckpt_file, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    # Handle keys wrapped in _orig_mod. if torch.compile was used earlier
    cleaned_state_dict = {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned_state_dict)
    print(f"Loaded weights from {ckpt_file}")


def sync_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def run_benchmark(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")

    print(f"Using device: {device}")

    # 1. Load tokenizer
    tokenizer = RegexTokenizer()
    tokenizer.load(model_file=args.tokenizer_path)
    vocab_size = get_vocab_size(tokenizer)
    print(f"Vocab size: {vocab_size}")

    # 2. Build GPTLanguageModel (best_model_phase_4)
    q_compression_dim = args.n_embd // 2
    head_dim = args.n_embd // args.n_head
    kv_compression_dim = 4 * head_dim

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        device=device,
        q_compression_dim=q_compression_dim,
        kv_compression_dim=kv_compression_dim,
    ).to(device)

    load_model_weights(model=model, checkpoint_path=args.checkpoint_path, device=device)
    model.eval()

    total_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{total_params_m:.2f}M parameters")

    # 3. Encode prompt
    encoded_ids = tokenizer.encode(args.query, allowed_special="all")
    tokens_input = torch.tensor(encoded_ids, dtype=torch.long, device=device).unsqueeze(0)

    throughputs: List[float] = []
    last_generated: Optional[torch.Tensor] = None

    # 4. Warm-up runs
    print(f"Performing {args.warmup_runs} warm-up run(s)...")
    with torch.inference_mode():
        for _ in range(args.warmup_runs):
            _ = model.advanced_generation(
                input_tokens=tokens_input.clone(),
                max_new_tokens=args.num_generated_tokens,
            )
            sync_device(device)

    # 5. Timed throughput runs
    print(f"\nStarting {args.num_runs} timed runs to measure throughput...\n")
    with torch.inference_mode():
        for i in range(args.num_runs):
            sync_device(device)
            start_time = time.perf_counter()
            generated_sequence = model.advanced_generation(
                input_tokens=tokens_input.clone(),
                max_new_tokens=args.num_generated_tokens,
            )
            sync_device(device)
            end_time = time.perf_counter()

            last_generated = generated_sequence
            duration = end_time - start_time
            if duration > 0:
                run_throughput = args.num_generated_tokens / duration
                throughputs.append(run_throughput)
                print(
                    f"Run {i + 1}/{args.num_runs} - "
                    f"Time taken: {duration:.2f}s, "
                    f"Throughput: {run_throughput:.2f} tokens/sec"
                )
            else:
                print(f"Run {i + 1}/{args.num_runs} - Time taken: 0.00s, Throughput: N/A")

    if throughputs:
        avg_throughput = sum(throughputs) / len(throughputs)
        print(f"\nAverage throughput: {avg_throughput:.2f} tokens/sec")

    if args.decode_sample and last_generated is not None:
        gen_ids = last_generated[0].detach().cpu().tolist()
        decoded_text = tokenizer.decode(gen_ids)
        print("\nDecoded sample output:")
        print(decoded_text)


def main() -> None:
    args = parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
