"""
inference.py
============
Inference module for the trained GPT-style Transformer language model.

Given an input text prompt, the model predicts the top-5 most likely
next words along with their probabilities.

Usage (CLI):
    python inference.py --prompt "To be or not to" --top_k 5

Usage (Python API):
    from inference import Predictor
    predictor = Predictor("best_model.pt")
    results = predictor.predict("To be or not to", top_k=5)
    for word, prob in results:
        print(f"  {word:20s}  {prob:.4f}")
"""

import argparse
import math
import os
from typing import List, Tuple

import torch
import torch.nn.functional as F

from data_pipeline import (
    build_pipeline, tokenise, SEQ_LENGTH, BATCH_SIZE,
    PAD_TOKEN, UNK_TOKEN
)
from transformer_model import GPTLanguageModel


# ---------------------------------------------------------------------------
# Predictor class
# ---------------------------------------------------------------------------
class Predictor:
    """
    Wraps a trained GPTLanguageModel for next-word prediction.

    The model is loaded from a checkpoint produced by train.py.
    All processing (tokenisation, encoding, decoding) is self-contained.
    """

    def __init__(
        self,
        checkpoint_path: str  = "best_model.pt",
        device         : str  = "auto",
    ) -> None:
        """
        Args:
            checkpoint_path : path to the .pt checkpoint saved by train.py
            device          : 'auto' (use GPU if available), 'cpu', or 'cuda'
        """
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"[inference] Device: {self.device}")

        # ── Rebuild vocabulary (must match training) ──────────────────────
        # We rebuild the pipeline solely to get the same Vocabulary object.
        # DataLoaders are discarded immediately.
        print("[inference] Rebuilding vocabulary from dataset …")
        _, _, _, self.vocab = build_pipeline(
            seq_length = SEQ_LENGTH,
            batch_size = BATCH_SIZE,
        )
        self.vocab_size    = len(self.vocab)
        self.seq_length    = SEQ_LENGTH
        self.pad_id        = self.vocab.token2id[PAD_TOKEN]

        # ── Load checkpoint ───────────────────────────────────────────────
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}\n"
                "Run train.py first to produce a trained model."
            )

        ckpt   = torch.load(checkpoint_path, map_location=self.device)
        config = ckpt["config"]

        # ── Instantiate model with the same config used during training ───
        self.model = GPTLanguageModel(
            vocab_size     = self.vocab_size,
            d_model        = config["d_model"],
            num_heads      = config["num_heads"],
            num_layers     = config["num_layers"],
            d_ff           = config["d_ff"],
            max_seq_length = config["max_seq_length"],
            dropout        = 0.0,          # disable dropout at inference time
            pad_idx        = self.pad_id,
        ).to(self.device)

        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        print(f"[inference] Loaded checkpoint (epoch {ckpt['epoch']}, "
              f"val_loss={ckpt['val_loss']:.4f})")

    # ------------------------------------------------------------------
    # Text → token-id sequence
    # ------------------------------------------------------------------
    def _encode_prompt(self, text: str) -> torch.Tensor:
        """
        Tokenise raw text and convert to a padded/truncated token-id tensor.

        Strategy:
          • Tokenise into words (same function used at training time).
          • Encode to ids (OOV → UNK).
          • If longer than seq_length, take the last seq_length tokens
            so the most recent context is preserved.
          • If shorter,  left-pad with PAD so position 0 is always the
            oldest context—model sees actual tokens at the right end.

        Returns:
            Tensor of shape (1, seq_length)
        """
        tokens = tokenise(text)
        ids    = self.vocab.encode(tokens)

        # Truncate to the last seq_length tokens (most recent context)
        if len(ids) >= self.seq_length:
            ids = ids[-self.seq_length:]
        else:
            # Left-pad with PAD
            padding = [self.pad_id] * (self.seq_length - len(ids))
            ids     = padding + ids

        return torch.tensor([ids], dtype=torch.long, device=self.device)  # (1, T)

    # ------------------------------------------------------------------
    # Core prediction
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(
        self,
        prompt: str,
        top_k : int   = 5,
        temperature: float = 1.0,
    ) -> List[Tuple[str, float]]:
        """
        Predict the top-k next words after the given prompt.

        Args:
            prompt      : raw input text (e.g. "To be or not to")
            top_k       : number of top candidates to return (default 5)
            temperature : softmax temperature (< 1 → sharper, > 1 → flatter)

        Returns:
            List of (word, probability) tuples sorted by descending probability.
        """
        if temperature <= 0:
            raise ValueError("temperature must be > 0")

        # Encode the prompt
        input_ids = self._encode_prompt(prompt)   # (1, T)

        # Forward pass – we only care about the prediction at the LAST position
        logits = self.model(input_ids)             # (1, T, V)
        last_logits = logits[0, -1, :]             # (V,) – prediction for next token

        # Apply temperature scaling
        last_logits = last_logits / temperature

        # Convert to probabilities
        probs = F.softmax(last_logits, dim=-1)     # (V,)

        # Get top-k token ids and their probabilities
        top_probs, top_ids = torch.topk(probs, k=top_k)

        # Decode ids back to words
        results: List[Tuple[str, float]] = [
            (self.vocab.decode([idx.item()])[0], prob.item())
            for idx, prob in zip(top_ids, top_probs)
        ]

        return results

    # ------------------------------------------------------------------
    # Pretty-print helper
    # ------------------------------------------------------------------
    def predict_and_print(self, prompt: str, top_k: int = 5, temperature: float = 1.0) -> None:
        """Run prediction and print a formatted table."""
        print(f"\n{'─'*50}")
        print(f"  Prompt      : \"{prompt}\"")
        print(f"  Temperature : {temperature}")
        print(f"{'─'*50}")
        print(f"  {'Rank':<6}{'Word':<20}{'Probability':>12}")
        print(f"{'─'*50}")

        predictions = self.predict(prompt, top_k=top_k, temperature=temperature)
        for rank, (word, prob) in enumerate(predictions, start=1):
            bar  = "█" * int(prob * 40)
            print(f"  {rank:<6}{word:<20}{prob:>11.4f}  {bar}")

        print(f"{'─'*50}\n")

    # ------------------------------------------------------------------
    # Greedy text generation (bonus)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        prompt      : str,
        max_new_tokens: int   = 20,
        temperature : float   = 0.8,
        top_k       : int     = 40,
    ) -> str:
        """
        Greedily generate up to max_new_tokens new words after the prompt.

        At each step:
          1. Encode current context (up to seq_length tokens).
          2. Get logits at the last position.
          3. Sample from the top-k distribution (temperature-scaled).
          4. Append the sampled token and repeat.

        Args:
            prompt         : seed text
            max_new_tokens : how many new tokens to generate
            temperature    : sampling temperature
            top_k          : restrict sampling to top-k tokens

        Returns:
            The full generated text (prompt + new words).
        """
        # Start with the prompt tokens
        tokens = tokenise(prompt)
        ids    = self.vocab.encode(tokens)

        for _ in range(max_new_tokens):
            # Build context window (last seq_length tokens)
            context = ids[-self.seq_length:] if len(ids) >= self.seq_length else ids
            if len(context) < self.seq_length:
                padding = [self.pad_id] * (self.seq_length - len(context))
                context = padding + context

            input_tensor = torch.tensor([context], dtype=torch.long, device=self.device)

            # Forward pass
            logits = self.model(input_tensor)[0, -1, :] / temperature  # (V,)

            # Top-k filtering: zero out all but top-k logits
            values, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
            threshold = values[-1]
            logits    = logits.masked_fill(logits < threshold, float("-inf"))

            # Sample from filtered distribution
            probs    = F.softmax(logits, dim=-1)
            next_id  = torch.multinomial(probs, num_samples=1).item()
            ids.append(next_id)

        # Decode full sequence
        generated_tokens = self.vocab.decode(ids)
        return " ".join(generated_tokens)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPT Inference – next-word prediction")
    parser.add_argument("--checkpoint", type=str, default="best_model.pt",
                        help="Path to trained model checkpoint")
    parser.add_argument("--prompt", type=str, default="to be or not to",
                        help="Input text prompt")
    parser.add_argument("--top_k", type=int, default=5,
                        help="Number of top-k predictions to show")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Softmax temperature for prediction")
    parser.add_argument("--generate", action="store_true",
                        help="Also run greedy generation after top-k prediction")
    parser.add_argument("--max_new_tokens", type=int, default=20,
                        help="Number of tokens to generate (--generate mode)")
    return parser.parse_args()


if __name__ == "__main__":
    args      = parse_args()
    predictor = Predictor(checkpoint_path=args.checkpoint)

    # Top-k next-word prediction
    predictor.predict_and_print(
        prompt      = args.prompt,
        top_k       = args.top_k,
        temperature = args.temperature,
    )

    # Optional: free-form text generation
    if args.generate:
        print("[generate] Generating continuation …")
        continuation = predictor.generate(
            prompt         = args.prompt,
            max_new_tokens = args.max_new_tokens,
            temperature    = args.temperature,
        )
        print(f"  → {continuation}\n")
