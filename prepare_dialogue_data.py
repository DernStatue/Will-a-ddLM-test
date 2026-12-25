#!/usr/bin/env python3
"""Prepare clean train/validation dialogue text from local or Hugging Face sources."""

import argparse
import csv
import difflib
import json
import re
import sys
import zipfile
import unicodedata
import io
from urllib.request import urlopen
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


Pair = Tuple[str, str]
Conversation = List[Pair]


def clean_text(text: object) -> str:
    text = str(text or "")
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u2026": "...",
    }))
    text = text.replace("__eou__", " ")
    text = "".join(character for character in text if character.isascii()
                   and (character.isprintable() or character in "\n\t"))
    text = re.sub(r"[\t\r\f\v]+", " ", text)
    text = re.sub(r"\s*([,.;!?])\s*", r"\1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*'\s*", "'", text)
    text = re.sub(r"\b([A-Z])'([A-Z])\b", r"\1'\2", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?;:)])", r"\1", text)
    text = re.sub(r"\(\s*", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    return text


def reply_words(reply: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", reply))


def normalized_reply(reply: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", reply.lower()).strip()


def filter_conversation(pairs: Iterable[Pair], seen_replies: Sequence[str]) -> Conversation:
    kept: Conversation = []
    seen = list(seen_replies)
    seen_set = set(seen)
    for user, bot in pairs:
        user = clean_text(user)
        bot = clean_text(bot)
        if not user or not bot:
            continue
        words = reply_words(bot)
        if words < 3 or words > 20:
            continue
        normalized = normalized_reply(bot)
        duplicate = False
        if normalized in seen_set:
            duplicate = True
        else:
            for prior in seen[-50:]:
                if difflib.SequenceMatcher(None, normalized, prior).ratio() >= 0.88:
                    duplicate = True
                    break
        if duplicate:
            continue
        kept.append((user, bot))
        seen.append(normalized)
        seen_set.add(normalized)
    return kept


def parse_txt(path: Path) -> List[Conversation]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    conversations: List[Conversation] = []
    eou_lines = any("__eou__" in line for line in lines)
    if eou_lines:
        for raw_line in lines:
            if "__eou__" not in raw_line:
                continue
            utterances = [
                clean_text(part)
                for part in raw_line.split("__eou__")
                if clean_text(part)
            ]
            pairs = [
                (utterances[index], utterances[index + 1])
                for index in range(0, len(utterances) - 1, 2)
            ]
            if pairs:
                conversations.append(pairs)
        return conversations

    current_pairs: Conversation = []
    pending_user = None
    for line in lines:
        line = clean_text(line)
        if line.startswith("User:"):
            if pending_user is not None:
                continue
            pending_user = line[5:].strip()
        elif line.startswith("Bot:") and pending_user is not None:
            current_pairs.append((pending_user, line[4:].strip()))
            pending_user = None
            if len(current_pairs) >= 4:
                conversations.append(current_pairs)
                current_pairs = []
    if pending_user is not None:
        pending_user = None
    if current_pairs:
        conversations.append(current_pairs)
    if not conversations:
        return [[]]
    return conversations


def parse_jsonl(path: Path) -> List[Conversation]:
    conversations: List[Conversation] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            conversations.append(extract_record_pairs(record))
    return conversations


def parse_csv(path: Path) -> List[Conversation]:
    conversations: List[Conversation] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            conversations.append(extract_record_pairs(row))
    return conversations


def extract_record_pairs(record: object) -> Conversation:
    if not isinstance(record, dict):
        return []

    for key in ("dialogue", "turns", "messages", "conversations"):
        value = record.get(key)
        if isinstance(value, list):
            pairs: Conversation = []
            pending_user = None
            for turn in value:
                if isinstance(turn, dict):
                    speaker = str(
                        turn.get("speaker") or turn.get("role") or turn.get("from") or ""
                    ).lower()
                    message = turn.get("text") or turn.get("content") or turn.get("message") or ""
                elif isinstance(turn, str):
                    speaker = ""
                    message = turn
                else:
                    continue
                if speaker in ("user", "human"):
                    pending_user = str(message)
                elif speaker in ("bot", "assistant"):
                    if pending_user is not None:
                        pairs.append((pending_user, str(message)))
                        pending_user = None
            if pairs:
                return pairs

    user = record.get("user") or record.get("prompt") or record.get("input")
    bot = record.get("bot") or record.get("reply") or record.get("response") or record.get("output")
    if user is not None and bot is not None:
        return [(str(user), str(bot))]
    return []


def load_huggingface_dailydialog(cache_path: Path) -> List[Conversation]:
    try:
        from datasets import load_dataset
    except Exception as error:
        print(f"DailyDialog download unavailable: {error}")
        return []

    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cache, list):
                print(f"Loaded cached DailyDialog conversations: {len(cache)}")
                return [extract_record_pairs({"turns": turns}) for turns in cache]
        except Exception:
            pass

    try:
        dataset = load_dataset("daily_dialog", trust_remote_code=True)
    except Exception as error:
        print(f"Could not download DailyDialog: {error}")
        return []

    conversations: List[Conversation] = []
    cache_records = []
    for split_name in ("train", "validation", "test"):
        if split_name not in dataset:
            continue
        for row in dataset[split_name]:
            lines = row.get("dialog")
            if not isinstance(lines, list):
                continue
            pairs: Conversation = []
            for index in range(0, len(lines) - 1, 2):
                pairs.append((str(lines[index]), str(lines[index + 1])))
            if pairs:
                conversations.append(pairs)
                cache_records.append([
                    {"speaker": "user", "text": user}
                    for user, bot in [] 
                ])
    if conversations:
        cache_payload = []
        for conversation in conversations:
            turns = []
            for user, bot in conversation:
                turns.append({"speaker": "user", "text": user})
                turns.append({"speaker": "bot", "text": bot})
            cache_payload.append(turns)
        cache_path.write_text(json.dumps(cache_payload), encoding="utf-8")
        print(f"Cached DailyDialog conversations: {len(conversations)}")
    return conversations


def extract_merged_dialogue(row: object) -> Conversation:
    if not isinstance(row, dict):
        return []
    for key in ("free_messages", "guided_messages", "history", "messages",
                "dialogue", "turns", "utterances"):
        value = row.get(key)
        if not isinstance(value, (list, tuple)):
            continue
        turns = []
        for turn in value:
            if turn is None:
                continue
            if isinstance(turn, str):
                message = turn
            elif isinstance(turn, dict):
                message = (
                    turn.get("text") or turn.get("content")
                    or turn.get("message") or turn.get("utterance")
                )
                if message is None:
                    continue
                message = str(message)
            else:
                message = str(turn)
            message = clean_text(message)
            if message:
                turns.append(message)
        pairs = [
            (turns[index], turns[index + 1])
            for index in range(0, len(turns) - 1, 2)
        ]
        if pairs:
            return pairs
    user = row.get("user") or row.get("prompt") or row.get("input")
    bot = row.get("bot") or row.get("reply") or row.get("response") or row.get("output")
    if user is not None and bot is not None:
        return [(str(user), str(bot))]
    return []


def load_huggingface_merge(dataset_name: str, cache_path: Path,
                           max_conversations: int = 10000) -> List[Conversation]:
    conversations: List[Conversation] = []
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file():
        try:
            cache_object = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cache_object, dict):
                cached = cache_object.get("conversations")
                cache_source = cache_object.get("dataset")
            else:
                cached = None
                cache_source = None
            if isinstance(cached, list) and cache_source == dataset_name:
                cached_conversations = [
                    extract_record_pairs({"turns": turns})
                    for turns in cached
                ]
                cached_conversations = [
                    conversation for conversation in cached_conversations
                    if conversation
                ]
                print(
                    f"Loaded cached merge dataset: {dataset_name} "
                    f"({len(cached_conversations)} conversations)"
                )
                return cached_conversations[:max_conversations]
        except Exception:
            pass

    cache_payload = []

    if "/" in dataset_name:
        try:
            import pyarrow.parquet as pq
            url = (
                "https://huggingface.co/datasets/"
                + dataset_name
                + "/resolve/main/data/train-00000-of-00001.parquet"
            )
            with urlopen(url, timeout=60) as response:
                parquet_bytes = response.read()
            table = pq.read_table(io.BytesIO(parquet_bytes))
            for row in table.to_pylist():
                conversation = extract_merged_dialogue(row)
                if conversation:
                    conversations.append(conversation)
                    turns = []
                    for user, bot in conversation:
                        turns.append({"speaker": "user", "text": user})
                        turns.append({"speaker": "bot", "text": bot})
                    cache_payload.append(turns)
                    if len(conversations) >= max_conversations:
                        break
        except Exception as parquet_error:
            print(f"Direct Parquet merge unavailable: {parquet_error}")

    if not conversations:
        try:
            from datasets import load_dataset
            dataset = load_dataset(dataset_name)
            for split_name in dataset:
                for row in dataset[split_name]:
                    conversation = extract_merged_dialogue(row)
                    if conversation:
                        conversations.append(conversation)
                        turns = []
                        for user, bot in conversation:
                            turns.append({"speaker": "user", "text": user})
                            turns.append({"speaker": "bot", "text": bot})
                        cache_payload.append(turns)
                        if len(conversations) >= max_conversations:
                            break
                if len(conversations) >= max_conversations:
                    break
        except Exception as error:
            raise RuntimeError(f"Could not download {dataset_name}: {error}") from error
    if conversations:
        cache_path.write_text(
            json.dumps({
                "dataset": dataset_name,
                "conversations": cache_payload,
            }),
            encoding="utf-8",
        )
    return conversations


def load_source(source: Path) -> List[Conversation]:
    if source.is_dir():
        return load_dialogue_directory(source)
    suffix = source.suffix.lower()
    if suffix == ".zip":
        return parse_dialogue_zip(source)
    if suffix == ".jsonl" or suffix == ".ndjson":
        return parse_jsonl(source)
    if suffix == ".csv":
        return parse_csv(source)
    if suffix in (".txt", ".text"):
        return parse_txt(source)
    raise ValueError(f"Unsupported source format: {suffix}")


def parse_dialogue_text(text: str) -> List[Conversation]:
    lines = text.splitlines()
    conversations: List[Conversation] = []
    for raw_line in lines:
        if "__eou__" in raw_line:
            utterances = [
                clean_text(part)
                for part in raw_line.split("__eou__")
                if clean_text(part)
            ]
        else:
            utterances = [clean_text(raw_line)] if clean_text(raw_line) else []
        pairs = [
            (utterances[index], utterances[index + 1])
            for index in range(0, len(utterances) - 1, 2)
        ]
        if pairs:
            conversations.append(pairs)
    return conversations


def parse_dialogue_zip(path: Path) -> List[Conversation]:
    conversations: List[Conversation] = []
    with zipfile.ZipFile(path, "r") as archive:
        for name in archive.namelist():
            lower = name.lower()
            if not lower.endswith(".txt"):
                continue
            if "dialog" not in lower or "_text" not in lower and "/dialogues_" not in "/" + lower:
                continue
            if "act_" in lower or "emotion_" in lower or "topic_" in lower:
                continue
            text = archive.read(name).decode("utf-8", errors="replace")
            conversations.extend(parse_dialogue_text(text))
    return conversations


def load_dialogue_directory(directory: Path) -> List[Conversation]:
    conversations: List[Conversation] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".zip":
            try:
                conversations.extend(parse_dialogue_zip(path))
            except zipfile.BadZipFile:
                continue
        elif suffix in (".txt", ".text"):
            lower = path.as_posix().lower()
            if "__macosx" in lower:
                continue
            if "dialogue" not in lower and "chat" not in lower:
                continue
            if any(marker in lower for marker in ("topic", "emotion", "act")):
                continue
            try:
                conversations.extend(parse_dialogue_text(path.read_text(
                    encoding="utf-8", errors="replace"
                )))
            except OSError:
                continue
        elif suffix == ".jsonl" or suffix == ".ndjson":
            try:
                conversations.extend(parse_jsonl(path))
            except (OSError, json.JSONDecodeError):
                continue
        elif suffix == ".csv":
            try:
                conversations.extend(parse_csv(path))
            except (OSError, csv.Error):
                continue
    return conversations


def format_conversations(conversations: Iterable[Conversation]) -> str:
    blocks = []
    for conversation in conversations:
        lines = []
        for user, bot in conversation:
            lines.append(f"User: {user}")
            lines.append(f"Bot: {bot}")
        if lines:
            blocks.append("\n".join(lines))
    return "\n".join(blocks) + "\n" if blocks else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=None,
                        help="Local JSONL, CSV, or TXT dialogue file")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--download", action="store_true",
                        help="Try loading/caching DailyDialog through Hugging Face datasets")
    parser.add_argument("--external-dir", default="external_dialog_sources",
                        help="Directory recursively scanned when no --source is supplied")
    parser.add_argument("--keep-val-data", default=None,
                        help="Preserve this existing DailyDialog validation file instead of rewriting it")
    parser.add_argument("--merge-dataset", default=None,
                        help="Optional Hugging Face dataset to merge into chat_real_train.txt")
    parser.add_argument("--merge-limit", type=int, default=10000,
                        help="Maximum conversations from the merged Hugging Face dataset")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print merged pairs and do not write chat_real_train.txt or chat_real_val.txt")
    args = parser.parse_args()

    if not 0.0 < args.val_ratio < 1.0:
        raise SystemExit("--val-ratio must be between 0 and 1")
    if args.merge_limit < 1:
        raise SystemExit("--merge-limit must be positive")

    root = Path(__file__).resolve().parent
    conversations: List[Conversation] = []
    source_name = "local"

    if args.source:
        source = (root / args.source).resolve() if not Path(args.source).is_absolute() else Path(args.source)
        if not source.exists():
            raise SystemExit(f"Source file not found: {source}")
        conversations = load_source(source)
        source_name = source.name
    elif args.download:
        cache = root / "data" / "daily_dialog_cache.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        conversations = load_huggingface_dailydialog(cache)
        source_name = "DailyDialog"
    else:
        external = (root / args.external_dir).resolve() if not Path(args.external_dir).is_absolute() else Path(args.external_dir)
        if external.is_dir():
            conversations = load_dialogue_directory(external)
            source_name = external.name

    if not conversations:
        fallback = root / "chat_expanded.txt"
        if not fallback.is_file():
            fallback = root / "chat.txt"
        if not fallback.is_file():
            raise SystemExit("No dialogue source found and no local chat fallback exists")
        conversations = parse_txt(fallback)
        source_name = fallback.name
        print(f"Using clear local fallback: {fallback.name}")

    dd_filtered: List[Conversation] = []
    seen_replies: List[str] = []
    for conversation in conversations:
        kept = filter_conversation(conversation, seen_replies)
        if kept:
            dd_filtered.append(kept)
            seen_replies.extend(normalized_reply(reply) for _, reply in kept)

    if not dd_filtered:
        raise SystemExit("No dialogue pairs survived filtering")

    split_index = max(1, int(len(dd_filtered) * (1.0 - args.val_ratio)))
    split_index = min(split_index, len(dd_filtered) - 1) if len(dd_filtered) > 1 else 1
    dd_train_conversations = dd_filtered[:split_index]
    val_conversations = dd_filtered[split_index:] if len(dd_filtered) > 1 else dd_filtered

    train_conversations = dd_train_conversations
    if args.merge_dataset:
        cache_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.merge_dataset)
        cache_path = root / "data" / f"{cache_name}_cache.json"
        try:
            merged = load_huggingface_merge(
                args.merge_dataset, cache_path, max_conversations=args.merge_limit
            )
        except RuntimeError as error:
            raise SystemExit(str(error)) from error
        merge_filtered: List[Conversation] = []
        merge_seen: List[str] = list(seen_replies)
        for conversation in merged:
            kept = filter_conversation(conversation, merge_seen)
            if kept:
                merge_filtered.append(kept)
                merge_seen.extend(normalized_reply(reply) for _, reply in kept)
        train_conversations = dd_train_conversations + merge_filtered
        print(
            f"Merged {len(merge_filtered)} conversations "
            f"from {args.merge_dataset} into training only"
        )

    if args.dry_run:
        sample_count = 0
        print("Dry-run sample pairs:")
        for conversation in merge_filtered if args.merge_dataset else dd_filtered:
            for user, bot in conversation:
                print(f"User: {user}")
                print(f"Bot: {bot}")
                sample_count += 1
                if sample_count >= 10:
                    break
            if sample_count >= 10:
                break
        print(
            f"Dry-run extracted {sum(len(c) for c in merge_filtered)} merge pairs "
            f"from {len(merge_filtered)} conversations; no files written."
        )
        return

    train_text = format_conversations(train_conversations)
    output_dir = (root / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "chat_real_train.txt"
    val_path = output_dir / "chat_real_val.txt"
    train_path.write_text(train_text, encoding="utf-8", newline="\n")
    if args.keep_val_data:
        keep_val = (root / args.keep_val_data).resolve() if not Path(args.keep_val_data).is_absolute() else Path(args.keep_val_data)
        if not keep_val.is_file():
            raise SystemExit(f"--keep-val-data file not found: {keep_val}")
        if keep_val.resolve() != val_path.resolve():
            val_text = keep_val.read_text(encoding="utf-8")
            val_path.write_text(val_text, encoding="utf-8", newline="\n")
        print(f"Validation preserved unchanged: {keep_val}")
    else:
        val_text = format_conversations(val_conversations)
        val_path.write_text(val_text, encoding="utf-8", newline="\n")

    train_pairs = sum(len(conversation) for conversation in train_conversations)
    if args.keep_val_data:
        keep_val = (root / args.keep_val_data).resolve() if not Path(args.keep_val_data).is_absolute() else Path(args.keep_val_data)
        val_lines = keep_val.read_text(encoding="utf-8").splitlines()
        val_pairs = sum(1 for line in val_lines if line.startswith("User: "))
    else:
        val_pairs = sum(len(conversation) for conversation in val_conversations)
    print(f"Source: {source_name}")
    print(f"Train: {train_pairs} pairs in {len(train_conversations)} conversations -> {train_path}")
    print(f"Validation: {val_pairs} pairs in {len(val_conversations)} conversations -> {val_path}")
    print("Sample pairs:")
    for user, bot in dd_filtered[0][:3]:
        print(f"User: {user}")
        print(f"Bot: {bot}")


if __name__ == "__main__":
    main()
