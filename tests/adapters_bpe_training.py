from __future__ import annotations

import os
from collections.abc import Iterable
from typing import IO, Any, BinaryIO

import numpy.typing as npt
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor
import regex as re
from collections import Counter


def split_on_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    """
    Splits the input text on any of the special tokens, ensuring no merging across boundaries.

    Args:
        text (str): The input string to split.
        special_tokens (list[str]): List of special token strings.

    Returns:
        List of document strings split by special tokens.
    """
    # Escape each special token for regex
    escaped_tokens = [re.escape(token) for token in special_tokens]
    # Build regex pattern to match any special token
    pattern = "|".join(escaped_tokens)
    # Split the text on the special tokens
    docs = re.split(pattern, text)
    return docs

def initilize_vocab(special_tokens: list[str] = None):
    """
    Initializes the vocabulary with all 256 byte values and special tokens.

    Args:
        special_tokens (list[str], optional): List of special tokens as strings.

    Returns:
        vocab (dict[int, bytes]): Mapping from token ID to token bytes.
    """
    vocab = {}
    # Add all single-byte values
    for i in range(256):
        vocab[i] = bytes([i])
    next_id = 256

    # Add special tokens if provided
    if special_tokens:
        for token in special_tokens:
            vocab[next_id] = token.encode("utf-8")
            next_id += 1
    return vocab

def pretokenize_and_count(docs: list[str]) -> dict[tuple[int, ...], int]:
    """
    Pre-tokenizes each document using the regex pattern and counts token frequencies.

    Args:
        docs (list[str]): List of document strings.

    Returns:
        dict[tuple[int, ...], int]: Counter of token frequencies, with tokens as tuple of byte values.
    """
    counter = Counter()
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    for doc in docs:
        print(doc)
        for match in re.finditer(PAT, doc):
            token = match.group().strip()
            key = tuple(token.encode("utf-8"))
            counter[key] += 1
    return dict(counter)

def merge_tokens(token_counts: (dict[tuple[int, ...], int]),
                 vocab: (dict[int, bytes]),
                 merges: list[tuple[bytes, bytes]] = []
                 ) -> Any:
    """
    Merges tokens based on their frequencies.

    Args:
        token_counts (dict[tuple[int, ...], int]): Counter of token frequencies.
        vocab (dict[int, bytes]): Current vocabulary mapping from token ID to token bytes.

    Returns:
        list[tuple[bytes, bytes]]: List of merges as tuples of byte sequences.
        (dict[int, bytes]): Updated vocabulary with new merged tokens.
    """
    merge_counter = Counter()
    for token_seq, count in token_counts.items():
        for i in range(len(token_seq) - 1):
            pair = (token_seq[i], token_seq[i + 1])
            merge_counter[pair] += count
    ## Find the most frequent paris in the merge_counter, if there are ties, sort them lexicographically
    merge_counter = dict(sorted(merge_counter.items(), key=lambda item: (-item[1], tuple(-x for x in item[0]))))
    # Append the keys of the first element in the counter
    if merge_counter:
        first_key = next(iter(merge_counter.keys()))
        # print("first key is" ,first_key)
        # print(vocab[first_key[0]], vocab[first_key[1]])

        # Merge the most frequent pair
        merges.append(tuple((vocab[first_key[0]], vocab[first_key[1]])))
        # print("merges:", merges)

        # Add the new merged token to the vocab
        merged_bytes = vocab[first_key[0]] + vocab[first_key[1]]
        # print("merged bytes:", merged_bytes)
        vocab[len(vocab)] = merged_bytes

        # Replace occurrences of the merged pair in token_counts
        new_token_counts = Counter()
        for token_seq, count in token_counts.items():
            i = 0
            new_seq = []
            while i < len(token_seq):
                # Check if the pair matches
                if i < len(token_seq) - 1 and token_seq[i] == first_key[0] and token_seq[i+1] == first_key[1]:
                    # print("Merging:", token_seq[i], token_seq[i+1], "->", merged_bytes)
                    new_seq.append(len(vocab) - 1)  # Use the new token ID
                    i += 2
                else:
                    new_seq.append(token_seq[i])
                    i += 1
            new_token_counts[tuple(new_seq)] += count
        token_counts = dict(new_token_counts)

    return merges, vocab, merge_counter, token_counts

def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    from cs336_basics.pretokenization_example import find_chunk_boundaries
    # from common import FIXTURES_PATH, gpt2_bytes_to_unicode

    # Test initilize_vocab
    vocab = initilize_vocab(special_tokens=special_tokens)
    # print(vocab)

    # num_processes = 2
    # delimiter = b"<|endoftext|>"
    
    # chunks = []
    # with open(input_path, "rb") as f:
    #     boundaries = find_chunk_boundaries(f, num_processes, delimiter)
    #     print(boundaries)
    #     for start, end in zip(boundaries[:-1], boundaries[1:]):
    #         f.seek(start)
    #         chunk = f.read(end - start).decode("utf-8", errors="ignore")
    #         chunks.append(chunk)
    # # Run pre-tokenization on your chunk and store the counts for each pre-token
    # # print(f"Chunk 0: {chunks[0][:100]}")  # Example output
    # test_chunk_0 = split_on_special_tokens(chunks[0], ["<|endoftext|>"])
    # print(len(test_chunk_0))
    # print(pretokenize_and_count(test_chunk_0))

    with open(input_path, "rb") as f:
        text = f.read().decode("utf-8", errors="ignore")
    docs = split_on_special_tokens(text=text, special_tokens=special_tokens)
    print(len(docs))
    # Run BPE merges until vocab_size is reached
    token_counts = pretokenize_and_count(docs=docs)
    merges = []
    while len(vocab) < vocab_size:
        merges, vocab, merge_counter, token_counts = merge_tokens(token_counts, vocab, merges)
        print(merges)
        print(vocab)
        # print(token_counts)
    return vocab, merges


if __name__ == "__main__":
    from cs336_basics.pretokenization_example import find_chunk_boundaries
    from common import FIXTURES_PATH, gpt2_bytes_to_unicode

    # Test initilize_vocab
    vocab = initilize_vocab(special_tokens=["<|endoftext|>"])
    # print(vocab)
    
    # input_path = FIXTURES_PATH / "corpus.en"
    input_path = FIXTURES_PATH / "tinystories_sample.txt"
    num_processes = 2
    delimiter = b"<|endoftext|>"
    vocab_size = 500
    
    chunks = []
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, delimiter)
        print(boundaries)
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            chunks.append(chunk)
    # Run pre-tokenization on your chunk and store the counts for each pre-token
    # print(f"Chunk 0: {chunks[0][:100]}")  # Example output
    test_chunk_0 = split_on_special_tokens(chunks[0], ["<|endoftext|>"])
    print(len(test_chunk_0))
    print(pretokenize_and_count(test_chunk_0))

    # Run BPE merges until vocab_size is reached
    token_counts = pretokenize_and_count(test_chunk_0)
    merges = []
    while len(vocab) < vocab_size:
        merges, vocab, merge_counter, token_counts = merge_tokens(token_counts, vocab, merges)
        print(merges)
        print(vocab)
        # print(token_counts)


