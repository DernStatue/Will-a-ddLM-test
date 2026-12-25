#!/usr/bin/env python3
"""Train and sample a masked/absorbing-state discrete diffusion model."""

import argparse
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class AbsorbingDiffusion(nn.Module):
    """Cosine-scheduled categorical diffusion with an absorbing MASK state."""

    def __init__(self, vocab_size: int = 128, timesteps: int = 100,
                 mask_id: Optional[int] = None, cosine_offset: float = 0.008):
        super().__init__()
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if timesteps < 1:
            raise ValueError("timesteps must be positive")
        if cosine_offset < 0:
            raise ValueError("cosine_offset must be non-negative")

        self.vocab_size = vocab_size
        self.timesteps = timesteps
        self.mask_id = vocab_size - 1 if mask_id is None else mask_id
        if not 0 <= self.mask_id < vocab_size:
            raise ValueError("mask_id must be inside the vocabulary")

        # alpha_bar[0] = 1 and alpha_bar[T] = 0, so x_T is exactly all MASK.
        steps = torch.arange(timesteps + 1, dtype=torch.float64)
        angle = ((steps / timesteps + cosine_offset) /
                 (1.0 + cosine_offset)) * (math.pi / 2.0)
        alpha_bar = torch.cos(angle).square()
        alpha_bar = alpha_bar / alpha_bar[0]
        alpha_bar[0] = 1.0
        alpha_bar[-1] = 0.0

        betas = torch.zeros_like(alpha_bar)
        betas[1:] = 1.0 - alpha_bar[1:] / alpha_bar[:-1]
        self.register_buffer("alpha_bar", alpha_bar.float())
        self.register_buffer("betas", betas.float())

    def transition_matrix(self, t: int) -> torch.Tensor:
        """Return Q_t with rows as source states and columns as destination states."""
        if not 1 <= t <= self.timesteps:
            raise ValueError("t must be in [1, timesteps]")
        beta = self.betas[t]
        matrix = torch.zeros(
            self.vocab_size, self.vocab_size,
            device=self.betas.device, dtype=self.betas.dtype,
        )
        clean_ids = torch.arange(self.vocab_size, device=self.betas.device)
        clean_ids = clean_ids[clean_ids != self.mask_id]
        matrix[clean_ids, clean_ids] = 1.0 - beta
        matrix[clean_ids, self.mask_id] = beta
        matrix[self.mask_id, self.mask_id] = 1.0
        return matrix

    def diffuse(self, x0: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Draw x_t ~ q(x_t | x_0); t is one-based and may be scalar or [batch]."""
        if x0.ndim < 2:
            raise ValueError("x0 must have a batch dimension and a sequence dimension")
        if torch.any((x0 < 0) | (x0 >= self.vocab_size) | (x0 == self.mask_id)):
            raise ValueError("x0 must contain clean vocabulary IDs, not MASK")

        t = torch.as_tensor(t, device=x0.device, dtype=torch.long)
        if t.ndim == 0:
            t = t.expand(x0.shape[0])
        if t.shape != (x0.shape[0],):
            raise ValueError("t must be a scalar or have shape [batch]")
        if torch.any((t < 1) | (t > self.timesteps)):
            raise ValueError("t must be in [1, timesteps]")

        keep_probability = self.alpha_bar.to(x0.device)[t]
        while keep_probability.ndim < x0.ndim:
            keep_probability = keep_probability.unsqueeze(-1)
        masked = torch.rand(x0.shape, device=x0.device) >= keep_probability
        xt = torch.where(masked, torch.full_like(x0, self.mask_id), x0)
        return xt, masked

    def q_probabilities(self, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Return the exact categorical q(x_t | x_0), with vocabulary as the last axis."""
        if x0.ndim < 2:
            raise ValueError("x0 must have a batch dimension and a sequence dimension")
        if torch.any((x0 < 0) | (x0 >= self.vocab_size) | (x0 == self.mask_id)):
            raise ValueError("x0 must contain clean vocabulary IDs, not MASK")

        t = torch.as_tensor(t, device=x0.device, dtype=torch.long)
        if t.ndim == 0:
            t = t.expand(x0.shape[0])
        if t.shape != (x0.shape[0],):
            raise ValueError("t must be a scalar or have shape [batch]")
        if torch.any((t < 1) | (t > self.timesteps)):
            raise ValueError("t must be in [1, timesteps]")

        keep = self.alpha_bar.to(x0.device)[t]
        while keep.ndim < x0.ndim:
            keep = keep.unsqueeze(-1)
        probabilities = torch.zeros(
            *x0.shape, self.vocab_size, device=x0.device, dtype=keep.dtype
        )
        probabilities.scatter_(-1, x0.unsqueeze(-1), keep.expand_as(x0).unsqueeze(-1))
        probabilities[..., self.mask_id] = 1.0 - keep
        return probabilities

    def posterior_unmask_probability(self, t: torch.Tensor) -> torch.Tensor:
        """Return q(x[t-1] != MASK | x[t] = MASK, x0), independent of x0."""
        t = torch.as_tensor(t, device=self.alpha_bar.device, dtype=torch.long)
        if torch.any((t < 1) | (t > self.timesteps)):
            raise ValueError("t must be in [1, timesteps]")
        alpha_previous = self.alpha_bar[t - 1]
        alpha_current = self.alpha_bar[t]
        beta = self.betas[t]
        return (alpha_previous * beta / (1.0 - alpha_current)).clamp_(0.0, 1.0)


def sinusoidal_embedding(values: torch.Tensor, dimension: int) -> torch.Tensor:
    """Build a standard sinusoidal embedding for scalar timestep values."""
    half = dimension // 2
    if half == 0:
        return values.float().unsqueeze(-1)
    positions = torch.arange(half, device=values.device, dtype=torch.float32)
    inv_freq = math.log(10000.0) / max(half - 1, 1)
    frequencies = torch.exp(-positions * inv_freq)
    phases = values.float().unsqueeze(-1) * frequencies
    embedding = torch.cat((torch.sin(phases), torch.cos(phases)), dim=-1)
    if dimension % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class DenoisingTransformer(nn.Module):
    """Bidirectional Transformer with learned positions and additive time conditioning."""

    def __init__(self, vocab_size: int = 128, max_length: int = 64,
                 dimension: int = 128, layers: int = 4, heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if heads < 1:
            raise ValueError("heads must be positive")
        if dimension % heads:
            raise ValueError("dimension must be divisible by heads")
        if max_length < 1 or layers < 1:
            raise ValueError("max_length and layers must be positive")

        self.vocab_size = vocab_size
        self.max_length = max_length
        self.token_embedding = nn.Embedding(vocab_size, dimension)
        self.position_embedding = nn.Parameter(torch.empty(1, max_length, dimension))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        self.time_mlp = nn.Sequential(
            nn.Linear(dimension, dimension * 4),
            nn.SiLU(),
            nn.Linear(dimension * 4, dimension),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dimension,
            nhead=heads,
            dim_feedforward=dimension * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=layers, enable_nested_tensor=False
        )
        self.final_norm = nn.LayerNorm(dimension)
        self.output_head = nn.Linear(dimension, vocab_size)

    def forward(self, tokens: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, sequence]")
        batch, length = tokens.shape
        if length > self.max_length:
            raise ValueError(f"sequence length {length} exceeds max_length {self.max_length}")
        t = torch.as_tensor(t, device=tokens.device, dtype=torch.float32)
        if t.ndim == 0:
            t = t.expand(batch)
        if t.shape != (batch,):
            raise ValueError("t must be a scalar or have shape [batch]")

        time_features = sinusoidal_embedding(t, self.token_embedding.embedding_dim)
        time_features = self.time_mlp(time_features).unsqueeze(1)
        hidden = self.token_embedding(tokens)
        hidden = hidden + self.position_embedding[:, :length] + time_features
        hidden = self.encoder(hidden)
        return self.output_head(self.final_norm(hidden))


class CharTokenizer:
    """Character vocabulary adapter with a reserved final MASK token."""

    def __init__(self, stoi: Dict[str, int], itos: List[str]):
        if not itos or itos[-1] != "[MASK]":
            raise ValueError("tokenizer vocabulary must reserve its final ID for [MASK]")
        if len(stoi) + 1 != len(itos):
            raise ValueError("tokenizer stoi/itos sizes do not match")
        if any(stoi.get(character) != index for index, character in enumerate(itos[:-1])):
            raise ValueError("tokenizer stoi/itos mappings do not match")
        self.stoi = dict(stoi)
        self.itos = list(itos)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def mask_id(self) -> int:
        return self.vocab_size - 1

    def encode(self, text: str) -> List[int]:
        missing = sorted(set(text) - self.stoi.keys())
        if missing:
            valid = sorted(self.stoi)
            preview = valid[:16]
            suffix = ", ..." if len(valid) > len(preview) else ""
            raise ValueError(
                f"text contains unavailable character(s) {missing!r}; "
                f"checkpoint characters include {preview!r}{suffix}"
            )
        return [self.stoi[character] for character in text]

    def encode_prompt(self, text: str) -> List[int]:
        return parse_prompt(text, self.stoi, self.mask_id).tolist()

    def decode(self, token_ids: Union[Sequence[int], torch.Tensor]) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().reshape(-1).cpu().tolist()
        decoded = []
        for token_id in token_ids:
            if not 0 <= int(token_id) < self.vocab_size:
                raise ValueError(f"token ID {token_id} is outside the vocabulary")
            decoded.append(
                "[MASK]" if int(token_id) == self.mask_id else self.itos[int(token_id)]
            )
        return "".join(decoded)

    def checkpoint_metadata(self) -> Dict[str, Union[str, int]]:
        return {"type": "char", "version": 1}


class WordTokenizer:
    """Word/punctuation vocabulary adapter with reserved UNK and MASK tokens."""

    TOKEN_PATTERN = re.compile(
        r"\n|<PAD>|<EOS>|<UNK>|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\w\s]"
    )

    def __init__(self, stoi: Dict[str, int], itos: List[str]):
        if len(itos) < 2 or itos[-1] != "[MASK]":
            raise ValueError("word vocabulary must reserve [MASK] as the final token")
        if "<UNK>" not in itos:
            raise ValueError("word vocabulary must contain <UNK>")
        if len(set(itos)) != len(itos):
            raise ValueError("word vocabulary contains duplicate tokens")

        stoi = dict(stoi)
        if len(stoi) == len(itos) - 1 and "[MASK]" not in stoi:
            stoi["[MASK]"] = len(itos) - 1
        if len(stoi) != len(itos):
            raise ValueError(
                f"word tokenizer stoi/itos sizes do not match "
                f"(stoi={len(stoi)}, itos={len(itos)})"
            )
        if set(stoi) != set(itos):
            raise ValueError("word tokenizer stoi/itos keys do not match")
        if any(stoi[token] != index for index, token in enumerate(itos)):
            raise ValueError("word tokenizer stoi/itos mappings do not match")
        self.stoi = stoi
        self.itos = list(itos)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def unk_id(self) -> int:
        return self.vocab_size - 2

    @property
    def mask_id(self) -> int:
        return self.vocab_size - 1

    @property
    def eos_id(self) -> Optional[int]:
        if "<EOS>" in self.itos:
            return self.itos.index("<EOS>")
        return None

    @property
    def pad_id(self) -> Optional[int]:
        if "<PAD>" in self.itos:
            return self.itos.index("<PAD>")
        return None

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        return cls.TOKEN_PATTERN.findall(text)

    def encode(self, text: str) -> List[int]:
        pieces = self.tokenize(text)
        encoded = []
        in_bot_reply = False
        for index, token in enumerate(pieces):
            if token == "Bot":
                in_bot_reply = True
            elif token == "User":
                in_bot_reply = False
            elif token == "\n" and in_bot_reply:
                if self.eos_id is not None:
                    encoded.append(self.eos_id)
                encoded.append(self.stoi["\n"])
                in_bot_reply = False
                continue
            encoded.append(self.stoi.get(token, self.unk_id))
        if in_bot_reply and self.eos_id is not None:
            encoded.append(self.eos_id)
        return encoded

    def encode_fragment(self, text: str) -> List[int]:
        """Encode a prompt fragment without adding terminal EOS state."""
        pieces = self.tokenize(text)
        return [self.stoi.get(token, self.unk_id) for token in pieces]

    def encode_prompt(self, text: str) -> List[int]:
        tokens = []
        for index, segment in enumerate(text.split("[MASK]")):
            tokens.extend(self.encode_fragment(segment))
            if index < len(text.split("[MASK]")) - 1:
                tokens.append(self.mask_id)
        return tokens

    def decode(self, token_ids: Union[Sequence[int], torch.Tensor]) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().reshape(-1).cpu().tolist()
        pieces = []
        for token_id in token_ids:
            if not 0 <= int(token_id) < self.vocab_size:
                raise ValueError(f"token ID {token_id} is outside the vocabulary")
            pieces.append(
                "[MASK]" if int(token_id) == self.mask_id
                else "<UNK>" if int(token_id) == self.unk_id
                else self.itos[int(token_id)]
            )

        output = ""
        no_space_before = set(",.!?;:%)]}")
        no_space_after = set("([{")
        previous = ""
        for piece in pieces:
            if piece == "<EOS>":
                break
            if piece == "<PAD>":
                continue
            if piece == "[MASK]":
                output += piece
                previous = piece
                continue
            if piece == "\n":
                output = output.rstrip(" ")
                output += "\n"
                previous = "\n"
                continue
            if piece in no_space_before:
                output = output.rstrip(" ")
                output += piece
            else:
                if output and not output.endswith(("\n", " ")) and piece not in no_space_after:
                    output += " "
                elif output.endswith(" ") and piece in no_space_after:
                    output = output.rstrip(" ")
                    output += " "
                output += piece
            previous = piece
        return output

    def checkpoint_metadata(self) -> Dict[str, Union[str, int]]:
        return {"type": "word", "version": 1}


def bot_reply_positions(row: torch.Tensor, tokenizer: Union[CharTokenizer, WordTokenizer]) -> torch.Tensor:
    """Return a boolean mask for token positions inside Bot: reply spans."""
    length = row.numel()
    positions = torch.zeros(length, dtype=torch.bool, device=row.device)

    if isinstance(tokenizer, CharTokenizer):
        text = tokenizer.decode(row)
        position = 0
        while True:
            marker = text.find("Bot:", position)
            if marker < 0:
                break
            start = marker + len("Bot:")
            end_candidates = []
            newline = text.find("\n", start)
            if newline >= 0:
                end_candidates.append(newline)
            next_user = text.find("User:", start)
            if next_user >= 0:
                end_candidates.append(next_user)
            end = min(end_candidates) if end_candidates else len(text)
            start_index = max(0, min(length, start))
            end_index = max(start_index, min(length, end))
            positions[start_index:end_index] = True
            position = end
        return positions

    pieces = []
    for token_id in row.detach().cpu().tolist():
        token_id = int(token_id)
        if 0 <= token_id < tokenizer.vocab_size:
            pieces.append(
                "[MASK]" if token_id == tokenizer.mask_id
                else "<UNK>" if token_id == tokenizer.unk_id
                else tokenizer.itos[token_id]
            )
        else:
            pieces.append("<UNK>")

    position = 0
    while position < len(pieces):
        if pieces[position] == "Bot" and position + 1 < len(pieces) and pieces[position + 1] == ":":
            start = position + 2
        elif pieces[position] == "Bot:":
            start = position + 1
        else:
            position += 1
            continue

        end = len(pieces)
        for index in range(start, len(pieces)):
            if pieces[index] == "\n":
                end = index
                break
            if pieces[index] == "User" and index + 1 < len(pieces) and pieces[index + 1] == ":":
                end = index
                break
        positions[start:end] = True
        position = end
    return positions


def variational_loss(model: DenoisingTransformer, diffusion: AbsorbingDiffusion,
                     x0: torch.Tensor, mask_mode: str = "random",
                     tokenizer: Optional[Union[CharTokenizer, WordTokenizer]] = None,
                     reply_masks: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Unbiased Monte Carlo estimate of the absorbing diffusion VLB, per token."""
    batch = x0.shape[0]
    t = torch.randint(1, diffusion.timesteps + 1, (batch,), device=x0.device)
    if mask_mode == "reply" and tokenizer is not None:
        if reply_masks is None:
            reply_masks = torch.stack([
                bot_reply_positions(x0[row_index], tokenizer)
                for row_index in range(batch)
            ])
        keep = diffusion.alpha_bar[t]
        mask_probability = 0.75 + 0.25 * (1.0 - keep)
        mask_probability = torch.where(
            t >= diffusion.timesteps * 3 // 4,
            torch.ones_like(mask_probability),
            mask_probability,
        )
        selected = reply_masks & (
            torch.rand(reply_masks.shape, device=x0.device) < mask_probability[:, None]
        )

        row_has_reply = reply_masks.any(dim=-1)
        row_has_mask = selected.any(dim=-1)
        guaranteed = torch.zeros_like(reply_masks)
        first_positions = reply_masks.to(torch.int32).argmax(dim=-1)
        guaranteed[
            torch.arange(batch, device=x0.device),
            first_positions,
        ] = row_has_reply & ~row_has_mask
        masked = selected | guaranteed
        xt = torch.where(masked, torch.full_like(x0, diffusion.mask_id), x0)
    else:
        xt, masked = diffusion.diffuse(x0, t)
    logits = model(xt, t)

    # MASK cannot be a clean target, so normalize over clean-token logits only.
    clean_logits = logits[..., :diffusion.vocab_size]
    clean_logits = clean_logits.clone()
    clean_logits[..., diffusion.mask_id] = -torch.inf
    nll = F.cross_entropy(
        clean_logits.reshape(-1, diffusion.vocab_size),
        x0.reshape(-1),
        reduction="none",
    ).reshape_as(x0)

    if mask_mode == "reply" and tokenizer is not None:
        if masked.any():
            return nll[masked].mean()
        return nll.sum() * 0.0
    weight = diffusion.posterior_unmask_probability(t).to(x0.device)
    while weight.ndim < x0.ndim:
        weight = weight.unsqueeze(-1)
    weighted_nll = masked.to(nll.dtype) * weight * nll
    return diffusion.timesteps * weighted_nll.mean()


class TextDataset(Dataset):
    """Fixed-length character windows from one deterministic text split."""

    def __init__(self, text: str, tokenizer: CharTokenizer, sequence_length: int,
                 stride: Optional[int] = None,
                 precompute_reply_masks: bool = True):
        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        if stride is None:
            stride = sequence_length
        if stride < 1:
            raise ValueError("stride must be positive")
        if len(text) < sequence_length:
            raise ValueError(
                f"text split has {len(text)} characters, but sequence_length is "
                f"{sequence_length}; use a shorter --sequence-length or a larger text file"
            )
        self.tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        self.sequence_length = sequence_length
        self.stride = stride
        last_start = len(self.tokens) - sequence_length
        self.starts = list(range(0, last_start + 1, stride))
        if self.starts[-1] != last_start:
            self.starts.append(last_start)
        self.reply_masks = None
        if precompute_reply_masks:
            masks = []
            for start in self.starts:
                row = self.tokens[start:start + self.sequence_length]
                masks.append(bot_reply_positions(row, tokenizer))
            self.reply_masks = torch.stack(masks)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> torch.Tensor:
        start = self.starts[index]
        return self.tokens[start:start + self.sequence_length]

    def window_tensor(self, device: torch.device) -> torch.Tensor:
        return torch.stack([
            self.tokens[start:start + self.sequence_length]
            for start in self.starts
        ]).to(device)

    def reply_mask_tensor(self, device: torch.device) -> Optional[torch.Tensor]:
        if self.reply_masks is None:
            return None
        return self.reply_masks.to(device)


DEFAULT_CORPUS = (
    "The quick brown fox jumps over the lazy dog. "
    "A small language model learns patterns from the words it reads. "
    "Good writing is clear, useful, and kind. "
    "The morning light came through the window, and the town began to wake. "
    "People shared stories, asked questions, and found their way home. "
    "Character-level models build every sentence one letter at a time. "
) * 8


def build_tokenizer(text: str, tokenizer_type: str = "char",
                    min_freq: int = 1,
                    vocab_cap: Optional[int] = None) -> Union[CharTokenizer, WordTokenizer]:
    """Create a character or word vocabulary."""
    if not text:
        raise ValueError("training text is empty")
    if tokenizer_type == "word":
        if min_freq < 1:
            raise ValueError("min_freq must be positive")
        word_tokens: List[str] = []
        frequencies = {}
        for token in WordTokenizer.tokenize(text):
            if token not in ("<PAD>", "<EOS>", "<UNK>", "[MASK]"):
                frequencies[token] = frequencies.get(token, 0) + 1
        ranked = [
            token for token, count in sorted(
                frequencies.items(), key=lambda item: (-item[1], item[0])
            )
            if count >= min_freq
        ]
        if vocab_cap is not None:
            if vocab_cap < 4:
                raise ValueError("vocab_cap must leave room for PAD, EOS, UNK, and MASK")
            ranked = ranked[:max(0, vocab_cap - 4)]
        word_tokens = ranked
        word_tokens.extend(["<PAD>", "<EOS>", "<UNK>", "[MASK]"])
        itos = word_tokens
        if len(set(itos)) != len(itos):
            raise ValueError("internal word vocabulary contains duplicate tokens")
        stoi = {token: index for index, token in enumerate(itos)}
        if len(stoi) != len(itos):
            raise ValueError("internal word tokenizer stoi/itos mapping is invalid")
        return WordTokenizer(stoi, itos)
    if tokenizer_type != "char":
        raise ValueError("tokenizer_type must be 'char' or 'word'")
    characters = sorted(set(text) | set("User: Bot:\n"))
    stoi = {character: index for index, character in enumerate(characters)}
    return CharTokenizer(stoi, characters + ["[MASK]"])


def load_text(path: Optional[str]) -> str:
    if path is None:
        print("No --data file supplied; using the built-in sample corpus.")
        return DEFAULT_CORPUS
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Text data file not found: {data_path}")
    text = data_path.read_text(encoding="utf-8")
    if not text:
        raise ValueError(f"Text data file is empty: {data_path}")
    return text


def sample_sequences(model: DenoisingTransformer, diffusion: AbsorbingDiffusion,
                     batch_size: int, sequence_length: int, temperature: float = 1.0,
                     top_k: Optional[int] = None, strategy: str = "multinomial",
                     remask: bool = True, show_progress: bool = False,
                     prompt: Optional[torch.Tensor] = None,
                     itos: Optional[list] = None,
                     progress_every: int = 25,
                     tokenizer: Optional[Union[CharTokenizer, WordTokenizer]] = None,
                     unmask_mode: str = "confidence",
                     remask_mode: str = "none",
                     remask_rate: float = 0.15,
                     repetition_penalty: float = 1.0) -> torch.Tensor:
    """Sample from all-MASK or infill MASK positions while preserving prompt tokens."""
    if batch_size < 1 or sequence_length < 1:
        raise ValueError("batch_size and sequence_length must be positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive")
    if progress_every < 1:
        raise ValueError("progress_every must be positive")
    if strategy not in ("multinomial", "greedy"):
        raise ValueError("strategy must be 'multinomial' or 'greedy'")
    if unmask_mode not in ("random", "confidence"):
        raise ValueError("unmask_mode must be 'random' or 'confidence'")
    if remask_mode not in ("none", "low-confidence"):
        raise ValueError("remask_mode must be 'none' or 'low-confidence'")
    if not 0.0 <= remask_rate <= 1.0:
        raise ValueError("remask_rate must be in [0, 1]")
    if repetition_penalty < 1.0:
        raise ValueError("repetition_penalty must be >= 1.0")

    device = next(model.parameters()).device
    if prompt is None:
        x = torch.full((batch_size, sequence_length), diffusion.mask_id,
                       dtype=torch.long, device=device)
        locked = x != diffusion.mask_id
        fixed_tokens = x
    else:
        prompt = torch.as_tensor(prompt, dtype=torch.long, device=device)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0).expand(batch_size, -1)
        if prompt.ndim != 2 or prompt.shape[0] != batch_size:
            raise ValueError("prompt must have shape [sequence] or [batch, sequence]")
        if prompt.shape[1] < 1 or prompt.shape[1] > model.max_length:
            raise ValueError(f"prompt length must be in [1, {model.max_length}]")
        if torch.any((prompt < 0) | (prompt >= diffusion.vocab_size)):
            raise ValueError("prompt token IDs must be inside the model vocabulary")
        x = prompt.clone()
        locked = x != diffusion.mask_id
        fixed_tokens = x.clone()
        sequence_length = prompt.shape[1]
    first_reply_indices = []
    for batch_index in range(batch_size):
        mask_positions = torch.nonzero(x[batch_index] == diffusion.mask_id,
                                       as_tuple=False).flatten()
        first_reply_indices.append(
            int(mask_positions[0].item()) if mask_positions.numel() else None
        )
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for step in range(diffusion.timesteps, 0, -1):
            t = torch.full((batch_size,), step, dtype=torch.long, device=device)
            logits = model(x, t)[..., :diffusion.vocab_size].clone()
            logits[..., diffusion.mask_id] = -torch.inf
            if isinstance(tokenizer, WordTokenizer):
                if tokenizer.pad_id is not None:
                    logits[..., tokenizer.pad_id] = -torch.inf
                logits[..., tokenizer.unk_id] = -torch.inf
                if tokenizer.eos_id is not None:
                    for batch_index, reply_position in enumerate(first_reply_indices):
                        if reply_position is not None:
                            logits[batch_index, reply_position, tokenizer.eos_id] = -torch.inf
            if repetition_penalty > 1.0:
                special_ids = {diffusion.mask_id}
                if isinstance(tokenizer, WordTokenizer):
                    if tokenizer.pad_id is not None:
                        special_ids.add(tokenizer.pad_id)
                    if tokenizer.eos_id is not None:
                        special_ids.add(tokenizer.eos_id)
                    special_ids.add(tokenizer.unk_id)
                for batch_index, reply_position in enumerate(first_reply_indices):
                    if reply_position is None:
                        continue
                    reply_tokens = x[batch_index, reply_position:]
                    seen = set(
                        int(token_id) for token_id in reply_tokens.tolist()
                        if int(token_id) not in special_ids
                    )
                    for token_id in seen:
                        reply_logits = logits[batch_index, reply_position:, token_id]
                        positive = reply_logits > 0
                        logits[batch_index, reply_position:, token_id] = torch.where(
                            positive,
                            reply_logits / repetition_penalty,
                            reply_logits * repetition_penalty,
                        )
            logits = logits / temperature
            if top_k is not None:
                k = max(1, min(top_k, logits.shape[-1] - 1))
                threshold = torch.topk(logits, k, dim=-1).values[..., -1, None]
                logits = logits.masked_fill(logits < threshold, -torch.inf)
            probabilities = torch.softmax(logits, dim=-1)
            if strategy == "multinomial":
                probabilities = probabilities.clamp_min(0)
                normalization = probabilities.sum(dim=-1, keepdim=True)
                if not torch.isfinite(normalization).all() or torch.any(normalization <= 0):
                    raise RuntimeError("sampling probabilities must have finite positive sums")
                probabilities = probabilities / normalization
                proposals = torch.multinomial(
                    probabilities.reshape(-1, probabilities.shape[-1]), 1
                ).reshape(batch_size, sequence_length)
            else:
                proposals = probabilities.argmax(dim=-1)

            masked = x == diffusion.mask_id
            if remask:
                if unmask_mode == "confidence":
                    reveal = torch.zeros_like(masked)
                    if step == 1:
                        reveal = masked.clone()
                    else:
                        reveal_probability = float(
                            diffusion.posterior_unmask_probability(
                                torch.tensor(step, device=device)
                            ).item()
                        )
                        confidence = probabilities.max(dim=-1).values
                        for batch_index in range(batch_size):
                            batch_masked = masked[batch_index]
                            masked_count = int(batch_masked.sum().item())
                            reveal_count = min(
                                masked_count,
                                max(1, math.ceil(masked_count * reveal_probability)),
                            )
                            if reveal_count > 0:
                                scores = confidence[batch_index].masked_fill(
                                    ~batch_masked, -torch.inf
                                )
                                positions = torch.topk(
                                    scores, reveal_count, largest=True, sorted=False
                                ).indices
                                reveal[batch_index].scatter_(0, positions, True)
                else:
                    reveal_probability = diffusion.posterior_unmask_probability(
                        torch.tensor(step, device=device)
                    )
                    reveal = torch.rand(x.shape, device=device) < reveal_probability
                    reveal &= masked
            else:
                reveal = masked
            x = torch.where(reveal, proposals, x)
            x = torch.where(locked, fixed_tokens, x)

            if remask_mode == "low-confidence" and step > 1:
                annealed_rate = remask_rate * (step - 1) / max(1, diffusion.timesteps - 1)
                proposal_confidence = probabilities.max(dim=-1).values
                for batch_index in range(batch_size):
                    candidates = (~locked[batch_index]) & (x[batch_index] != diffusion.mask_id)
                    if isinstance(tokenizer, WordTokenizer):
                        if tokenizer.eos_id is not None:
                            candidates &= x[batch_index] != tokenizer.eos_id
                        if tokenizer.pad_id is not None:
                            candidates &= x[batch_index] != tokenizer.pad_id
                    candidate_ids = torch.nonzero(candidates, as_tuple=False).flatten()
                    remask_count = min(
                        candidate_ids.numel(),
                        math.ceil(candidate_ids.numel() * annealed_rate),
                    )
                    if remask_count > 0:
                        scores = proposal_confidence[batch_index, candidate_ids]
                        selected = torch.topk(
                            scores, remask_count, largest=False, sorted=False
                        ).indices
                        positions = candidate_ids[selected]
                        x[batch_index].scatter_(0, positions, diffusion.mask_id)

            if show_progress and (
                step == diffusion.timesteps or step == 1 or step % progress_every == 0
            ):
                snapshot = (
                    tokenizer.decode(x[0]) if tokenizer is not None
                    else format_sequence(x[0], itos, diffusion.mask_id)
                )
                print(f"t={step:3d}: {snapshot}")
    model.train(was_training)
    return x


def parse_prompt(text: str, stoi: Dict[str, int], mask_id: int) -> torch.Tensor:
    """Encode ordinary text with literal [MASK] markers for infill positions."""
    tokens = []
    segments = text.split("[MASK]")
    missing = sorted({
        character
        for segment in segments
        for character in segment
        if character not in stoi
    })
    if missing:
        valid = sorted(stoi)
        preview = valid[:16]
        suffix = ", ..." if len(valid) > len(preview) else ""
        raise ValueError(
            f"prompt contains unavailable character(s) {missing!r}; "
            f"checkpoint characters include {preview!r}{suffix}"
        )
    for index, segment in enumerate(segments):
        tokens.extend(stoi[character] for character in segment)
        if index < len(segments) - 1:
            tokens.append(mask_id)
    if not tokens:
        raise ValueError("prompt must contain text or at least one [MASK] marker")
    return torch.tensor(tokens, dtype=torch.long)


def print_vocabulary(itos: list, full: bool = False) -> None:
    characters = itos[:-1]
    print(f"Vocabulary: {len(characters)} characters plus [MASK]")
    if full:
        print(f"Characters: {characters!r}")
    else:
        print(f"Character preview: first {characters[:8]!r}; last {characters[-8:]!r}")


def format_sequence(tokens: torch.Tensor, itos: Optional[list], mask_id: int) -> str:
    if itos is None:
        return "".join("[MASK]" if int(token) == mask_id else str(int(token))
                       for token in tokens)
    return "".join("[MASK]" if int(token) == mask_id else itos[int(token)]
                   for token in tokens)


def build_chat_prompt(history: List[Tuple[str, str]], user_message: str,
                      tokenizer: Union[CharTokenizer, WordTokenizer], reply_masks: int,
                      max_length: int) -> Tuple[torch.Tensor, List[Tuple[str, str]], int]:
    """Build a pinned User/Bot prompt, dropping oldest turns to fit the context."""
    if reply_masks < 1:
        raise ValueError("reply_masks must be positive")
    if max_length < 1:
        raise ValueError("max_length must be positive")

    current_prefix = f"User: {user_message}\nBot: "
    current_tokens = (
        tokenizer.encode_prompt(current_prefix)
        if isinstance(tokenizer, (CharTokenizer, WordTokenizer))
        else tokenizer.encode(current_prefix)
    )
    if len(current_tokens) + reply_masks > max_length:
        raise ValueError(
            "current user message and reply mask budget exceed the model context length"
        )

    retained_history = list(history)
    while True:
        history_text = "".join(
            f"User: {user}\nBot: {reply}\n" for user, reply in retained_history
        )
        history_tokens = (
            tokenizer.encode_prompt(history_text)
            if isinstance(tokenizer, (CharTokenizer, WordTokenizer))
            else tokenizer.encode(history_text)
        )
        if len(history_tokens) + len(current_tokens) + reply_masks <= max_length:
            break
        retained_history.pop(0)

    reply_start = len(history_tokens) + len(current_tokens)
    prompt = history_tokens + current_tokens + [tokenizer.mask_id] * reply_masks
    return torch.tensor(prompt, dtype=torch.long), retained_history, reply_start


def save_checkpoint(path: Path, model: DenoisingTransformer,
                    optimizer: torch.optim.Optimizer, step: int,
                    config: Dict[str, int], timesteps: int,
                    stoi: Dict[str, int], itos: list,
                    mask_id: Optional[int] = None,
                    tokenizer_metadata: Optional[Dict[str, Union[str, int]]] = None) -> None:
    path = normalize_checkpoint_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "config": config,
        "timesteps": timesteps,
        "mask_id": model.vocab_size - 1 if mask_id is None else mask_id,
        "stoi": stoi,
        "itos": itos,
        "tokenizer": tokenizer_metadata or {"type": "char", "version": 1},
    }, temporary_path)
    os.replace(temporary_path, path)


def normalize_checkpoint_path(path: Path) -> Path:
    return path if path.suffix else path.with_suffix(".pt")


def evaluate(model: DenoisingTransformer, diffusion: AbsorbingDiffusion,
             loader: DataLoader, device: torch.device, max_batches: int,
             mask_mode: str = "random",
             tokenizer: Optional[Union[CharTokenizer, WordTokenizer]] = None,
             direct_windows: Optional[torch.Tensor] = None,
             direct_reply_masks: Optional[torch.Tensor] = None) -> float:
    was_training = model.training
    model.eval()
    losses = []
    with torch.no_grad():
        if direct_windows is not None:
            batch_size = min(loader.batch_size if hasattr(loader, "batch_size") else 32, direct_windows.shape[0])
            for batch_index in range(max_batches):
                start = (batch_index * batch_size) % direct_windows.shape[0]
                indices = torch.arange(
                    start, start + batch_size, device=device
                ) % direct_windows.shape[0]
                x0 = direct_windows[indices]
                reply_masks = direct_reply_masks[indices] if direct_reply_masks is not None else None
                losses.append(
                    variational_loss(
                        model, diffusion, x0, mask_mode, tokenizer, reply_masks
                    ).item()
                )
        else:
            for batch_index, x0 in enumerate(loader):
                if batch_index >= max_batches:
                    break
                losses.append(
                    variational_loss(model, diffusion, x0.to(device), mask_mode, tokenizer).item()
                )
    model.train(was_training)
    if not losses:
        raise ValueError("evaluation loader produced no batches")
    return sum(losses) / len(losses)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    text = load_text(args.data)
    if args.val_data:
        validation_text = load_text(args.val_data)
        train_text = text
        tokenizer_text = text + "\n" + validation_text
    else:
        split_index = int(len(text) * 0.9)
        if split_index == 0 or split_index == len(text):
            raise ValueError("text must contain enough characters for a 90/10 train/validation split")
        train_text, validation_text = text[:split_index], text[split_index:]
        tokenizer_text = text
    tokenizer = build_tokenizer(
        tokenizer_text, args.tokenizer, args.min_freq, args.vocab_cap
    )
    vocab_size = tokenizer.vocab_size
    if args.show_vocab:
        print_vocabulary(tokenizer.itos, full=True)
    diffusion = AbsorbingDiffusion(
        vocab_size=vocab_size, timesteps=args.timesteps
    ).to(device)
    model_config = {
        "vocab_size": vocab_size,
        "max_length": args.sequence_length,
        "dimension": args.dimension,
        "layers": args.layers,
        "heads": args.heads,
        "dropout": args.dropout,
    }
    model = DenoisingTransformer(**model_config).to(device)
    if args.init_checkpoint:
        init_path = normalize_checkpoint_path(Path(args.init_checkpoint))
        if not init_path.is_file():
            raise FileNotFoundError(f"Initialization checkpoint not found: {init_path}")
        init_checkpoint = torch.load(init_path, map_location="cpu", weights_only=True)
        init_state = init_checkpoint.get("model")
        if not isinstance(init_state, dict):
            raise ValueError("Initialization checkpoint does not contain model weights")
        target_state = model.state_dict()
        compatible_state = {}
        skipped_state = []
        for name, tensor in init_state.items():
            if name in target_state and tensor.shape == target_state[name].shape:
                compatible_state[name] = tensor
            else:
                skipped_state.append(name)
        model.load_state_dict(compatible_state, strict=False)
        if skipped_state:
            print(
                "Skipped mismatched initialization weights: "
                + ", ".join(skipped_state)
            )
        print(f"Loaded matching model weights from {init_path}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    warmup_steps = (
        max(10, int(round(args.steps * 0.05)))
        if args.warmup_steps is None
        else args.warmup_steps
    )
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    min_learning_rate = args.learning_rate * args.min_lr_ratio
    dataset = TextDataset(train_text, tokenizer, args.sequence_length, args.stride)
    validation_data = TextDataset(
        validation_text, tokenizer, args.sequence_length, args.stride
    )
    direct_windows = dataset.window_tensor(device)
    direct_reply_masks = dataset.reply_mask_tensor(device)
    direct_validation_windows = validation_data.window_tensor(device)
    direct_validation_reply_masks = validation_data.reply_mask_tensor(device)
    train_window_count = direct_windows.shape[0]
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=False,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=False,
    )
    best_validation = None

    for step in range(1, args.steps + 1):
        if warmup_steps > 0 and step <= warmup_steps:
            learning_rate = args.learning_rate * step / warmup_steps
        else:
            decay_steps = max(1, args.steps - warmup_steps)
            decay_progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
            learning_rate = min_learning_rate + 0.5 * (
                args.learning_rate - min_learning_rate
            ) * (1.0 + math.cos(math.pi * decay_progress))
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate

        batch_indices = torch.randint(
            0, train_window_count, (args.batch_size,), device=device
        )
        x0 = direct_windows[batch_indices]
        reply_masks = (
            direct_reply_masks[batch_indices]
            if direct_reply_masks is not None
            else None
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = variational_loss(
            model, diffusion, x0, args.mask_mode, tokenizer, reply_masks
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0:
            metric_name = "raw CE/token" if args.mask_mode == "reply" else "VLB/token"
            print(f"step {step:6d}/{args.steps} | {metric_name} {loss.item():.4f}")
        if step % args.eval_every == 0 or step == args.steps:
            validation_loss = evaluate(
                model, diffusion, validation_loader, device, args.eval_batches,
                args.mask_mode, tokenizer,
                direct_validation_windows, direct_validation_reply_masks
            )
            metric_name = "validation CE/token" if args.mask_mode == "reply" else "validation VLB/token"
            print(f"step {step:6d}/{args.steps} | {metric_name} {validation_loss:.4f}")
            if math.isfinite(validation_loss) and (
                best_validation is None or validation_loss < best_validation
            ):
                best_validation = validation_loss
                regular_path = normalize_checkpoint_path(Path(args.checkpoint))
                best_path = regular_path.with_name(
                    regular_path.stem + "_best" + regular_path.suffix
                )
                save_checkpoint(
                    best_path, model, optimizer, step,
                    model_config, args.timesteps, tokenizer.stoi, tokenizer.itos,
                    diffusion.mask_id, tokenizer.checkpoint_metadata()
                )
        if args.checkpoint and step % args.checkpoint_every == 0:
            save_checkpoint(Path(args.checkpoint), model, optimizer, step,
                            model_config, args.timesteps, tokenizer.stoi, tokenizer.itos,
                            diffusion.mask_id, tokenizer.checkpoint_metadata())

    if args.checkpoint:
        save_checkpoint(Path(args.checkpoint), model, optimizer, args.steps,
                        model_config, args.timesteps, tokenizer.stoi, tokenizer.itos,
                        diffusion.mask_id, tokenizer.checkpoint_metadata())


def load_model_checkpoint(args: argparse.Namespace) -> Tuple[
        DenoisingTransformer, AbsorbingDiffusion,
        Union[CharTokenizer, WordTokenizer]]:
    path = normalize_checkpoint_path(Path(args.checkpoint))
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    tokenizer_metadata = checkpoint.get("tokenizer", {"type": "char"})
    tokenizer_type = tokenizer_metadata.get("type", "char")
    if tokenizer_type == "char":
        tokenizer = CharTokenizer(checkpoint["stoi"], checkpoint["itos"])
    elif tokenizer_type == "word":
        tokenizer = WordTokenizer(checkpoint["stoi"], checkpoint["itos"])
    else:
        raise ValueError(f"unsupported checkpoint tokenizer: {tokenizer_type!r}")
    checkpoint_mask_id = checkpoint.get("mask_id", config["vocab_size"] - 1)
    diffusion = AbsorbingDiffusion(
        vocab_size=config["vocab_size"],
        timesteps=checkpoint.get("timesteps", args.timesteps),
        mask_id=checkpoint_mask_id,
    ).to(device)
    if config["vocab_size"] - 1 != diffusion.mask_id:
        raise ValueError(
            f"checkpoint config vocab_size={config['vocab_size']} requires "
            f"MASK ID {config['vocab_size'] - 1}, but checkpoint uses {diffusion.mask_id}"
        )
    model = DenoisingTransformer(**config).to(device)
    model.load_state_dict(checkpoint["model"])
    if tokenizer.vocab_size != config["vocab_size"]:
        raise ValueError("checkpoint tokenizer does not match the model vocabulary")
    return model, diffusion, tokenizer


def sample_from_checkpoint(args: argparse.Namespace) -> None:
    model, diffusion, tokenizer = load_model_checkpoint(args)
    if args.show_vocab:
        print_vocabulary(tokenizer.itos, full=True)
    prompt_text = args.prompt
    if prompt_text:
        prompt_text = re.sub(r"Bot:(?![ \r\n])", "Bot: ", prompt_text)
    prompt = (
        torch.tensor(tokenizer.encode_prompt(prompt_text), dtype=torch.long)
        if prompt_text else None
    )
    if prompt is not None and prompt.numel() > model.max_length:
        raise ValueError(
            f"prompt has {prompt.numel()} tokens, longer than model max_length "
            f"{model.max_length}"
        )
    sequence_length = prompt.numel() if prompt is not None else model.max_length
    if args.length is not None:
        if not 1 <= args.length <= model.max_length:
            raise ValueError(
                f"--length must be in [1, {model.max_length}] for this checkpoint"
            )
        if prompt is not None:
            if prompt.numel() > args.length:
                raise ValueError(
                    f"prompt has {prompt.numel()} tokens, longer than requested "
                    f"--length {args.length}"
                )
            if prompt.numel() < args.length:
                prompt = F.pad(
                    prompt, (0, args.length - prompt.numel()), value=diffusion.mask_id
                )
        sequence_length = args.length
    print("Sampling from checkpoint" + (" with prompt:" if prompt is not None else ":"))
    samples = sample_sequences(
        model, diffusion, batch_size=args.num_samples,
        sequence_length=sequence_length,
        temperature=args.temperature, top_k=args.top_k, strategy=args.strategy,
        remask=not args.no_remask, show_progress=True, prompt=prompt,
        itos=tokenizer.itos, tokenizer=tokenizer, progress_every=args.progress_every,
        unmask_mode=args.unmask_mode,
        remask_mode=args.remask_mode,
        remask_rate=args.remask_rate,
        repetition_penalty=args.repetition_penalty,
    )
    for index, sample in enumerate(samples, start=1):
        print(f"sample {index}: {tokenizer.decode(sample)}")


def chat(args: argparse.Namespace) -> None:
    model, diffusion, tokenizer = load_model_checkpoint(args)
    if not 1 <= args.reply_masks <= model.max_length:
        raise ValueError(f"--reply-masks must be in [1, {model.max_length}]")

    history: List[Tuple[str, str]] = []
    print("Chat ready. Enter /quit or /exit to leave.")
    while True:
        try:
            user_message = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if user_message.strip().lower() in ("/quit", "/exit", "quit", "exit"):
            return

        try:
            prompt, history, reply_start = build_chat_prompt(
                history, user_message, tokenizer, args.reply_masks, model.max_length
            )
        except ValueError as error:
            print(f"Cannot build chat prompt: {error}")
            continue

        samples = sample_sequences(
            model, diffusion, batch_size=1, sequence_length=prompt.numel(),
            temperature=args.temperature, top_k=args.top_k, strategy=args.strategy,
            remask=not args.no_remask, prompt=prompt, tokenizer=tokenizer,
            progress_every=args.progress_every, unmask_mode=args.unmask_mode,
            remask_mode=args.remask_mode,
            remask_rate=args.remask_rate,
            repetition_penalty=args.repetition_penalty,
        )
        reply = tokenizer.decode(samples[0, reply_start:])
        print(f"Bot: {reply}")
        history.append((user_message, reply))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "sample", "chat"), default="train")
    parser.add_argument("--checkpoint", default="checkpoints/discrete_diffusion.pt")
    parser.add_argument("--timesteps", type=int, default=100)
    parser.add_argument("--data", default=None, help="UTF-8 plain-text training file")
    parser.add_argument("--val-data", default=None,
                        help="Optional separate UTF-8 validation text file")
    parser.add_argument("--tokenizer", choices=("char", "word"), default="char",
                        help="Training tokenizer type; checkpoints store their own type")
    parser.add_argument("--min-freq", type=int, default=1,
                        help="Minimum word-frequency for word-tokenizer vocabulary entries")
    parser.add_argument("--vocab-cap", type=int, default=None,
                        help="Optional maximum word-tokenizer vocabulary size")
    parser.add_argument("--mask-mode", choices=("random", "reply"), default="random",
                        help="Training mask strategy; reply masks only Bot: reply spans")
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--stride", type=int, default=None,
                        help="Character window stride in train mode; defaults to --sequence-length")
    parser.add_argument("--init-checkpoint", default=None,
                        help="Load matching model weights without loading optimizer state")
    parser.add_argument("--length", type=int, default=None,
                        help="Output length in sample mode; shorter prompts are padded with [MASK]")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Transformer dropout probability")
    parser.add_argument("--weight-decay", type=float, default=0.01,
                        help="AdamW weight-decay coefficient")
    parser.add_argument("--warmup-steps", type=int, default=None,
                        help="Linear warmup steps; default is max(10, 5%% of --steps)")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1,
                        help="Final learning-rate ratio after cosine decay")
    parser.add_argument("--unmask-mode", choices=("random", "confidence"),
                        default="confidence",
                        help="Mask reveal strategy for sample and chat modes")
    parser.add_argument("--remask-mode", choices=("none", "low-confidence"),
                        default="none",
                        help="Optional low-confidence re-masking during intermediate reverse steps")
    parser.add_argument("--remask-rate", type=float, default=0.15,
                        help="Maximum fraction of non-prompt tokens re-masked")
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="Penalize tokens already used in the current Bot reply span")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--reply-masks", type=int, default=48,
                        help="Number of character slots reserved for each chat reply")
    parser.add_argument(
        "--progress-every", type=int, default=25,
        help="Print sample snapshots every N reverse steps (always includes t=T and t=1)",
    )
    parser.add_argument(
        "--show-vocab", action="store_true",
        help="Print the checkpoint/training character vocabulary",
    )
    parser.add_argument(
        "--prompt", default=None,
        help="Character-level text prompt; use [MASK] markers for positions to infill",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--strategy", choices=("multinomial", "greedy"), default="multinomial")
    parser.add_argument("--no-remask", action="store_true",
                        help="Reveal every still-masked token at each reverse step (approximate)")
    parser.add_argument("--device", default=None, help="Defaults to CUDA when available")
    parser.add_argument("--seed", type=int, default=1234)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.timesteps < 1:
        raise SystemExit("--timesteps must be positive")
    if args.temperature <= 0:
        raise SystemExit("--temperature must be positive")
    if not 0.0 <= args.dropout < 1.0:
        raise SystemExit("--dropout must be in [0, 1)")
    if args.weight_decay < 0:
        raise SystemExit("--weight-decay must be non-negative")
    if args.num_samples < 1:
        raise SystemExit("--num-samples must be positive")
    if args.top_k is not None and args.top_k < 1:
        raise SystemExit("--top-k must be positive")
    if args.progress_every < 1:
        raise SystemExit("--progress-every must be positive")
    if args.warmup_steps is not None and args.warmup_steps < 0:
        raise SystemExit("--warmup-steps must be non-negative")
    if args.min_freq < 1:
        raise SystemExit("--min-freq must be positive")
    if args.vocab_cap is not None and args.vocab_cap < 4:
        raise SystemExit("--vocab-cap must leave room for PAD, EOS, UNK, and MASK")
    if not 0 < args.min_lr_ratio <= 1:
        raise SystemExit("--min-lr-ratio must be in (0, 1]")
    if not 0.0 <= args.remask_rate <= 1.0:
        raise SystemExit("--remask-rate must be in [0, 1]")
    if args.repetition_penalty < 1.0:
        raise SystemExit("--repetition-penalty must be >= 1.0")
    if args.mode == "chat" and args.reply_masks < 1:
        raise SystemExit("--reply-masks must be positive")
    if args.mode == "train":
        if args.steps < 1 or args.batch_size < 1 or args.log_every < 1:
            raise SystemExit("--steps, --batch-size, and --log-every must be positive")
        if args.sequence_length < 1:
            raise SystemExit("--sequence-length must be positive")
        stride = args.sequence_length if args.stride is None else args.stride
        if stride < 1:
            raise SystemExit("--stride must be positive")
        if args.eval_every < 1 or args.eval_batches < 1:
            raise SystemExit("--eval-every and --eval-batches must be positive")
        if args.checkpoint_every < 1:
            raise SystemExit("--checkpoint-every must be positive")
        train(args)
    elif args.mode == "sample":
        sample_from_checkpoint(args)
    else:
        chat(args)


if __name__ == "__main__":
    main()
