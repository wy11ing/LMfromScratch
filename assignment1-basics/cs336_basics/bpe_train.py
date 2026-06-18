import os 
import regex as re
from cs336_basics.pretokenization_example import find_chunk_boundaries
from multiprocessing import Pool
import time
import json
from tqdm import tqdm

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]):

    '''Train BPE tokenizer'''
    # Pre-tokenize large files into chunks
    split_token_str = special_tokens[0] if special_tokens else "<|endoftext|>"
    split_token_bytes = split_token_str.encode("utf-8")

    word_count = {}

    t0 = time.time()

    with open(input_path, "rb") as f:
        num_processes = 8
        boundaries = find_chunk_boundaries(f, num_processes, split_token_bytes)

        # Parallelized version
        tasks = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            tasks.append((input_path, start, end, PAT, special_tokens))
        
        with Pool(processes=8) as pool:
            # pool.imap runs 'process_chunk' on all items in 'tasks' simultaneously
            for partial_counts in pool.imap_unordered(process_chunk, tasks):
                # MERGE partial_dict into final_counts
                for token_tuple, count in partial_counts.items():
                    if token_tuple in word_count:
                        word_count[token_tuple] += count
                    else:
                        word_count[token_tuple] = count

    t1 = time.time()
    print(f"Pre-tokenization took {t1 - t0:.2f} seconds")

    # Initialize vocab size
    vocab = {i: bytes([i]) for i in range(256)}

    # Find how many times to merge
    num_merge = vocab_size - 256 - len(special_tokens)
    final_vocab, merges = merge(vocab, word_count, num_merge)

    # Add special tokens into vocab
    next_id = len(final_vocab)
    for st in special_tokens:
        final_vocab[next_id] = st.encode("utf-8")
        next_id += 1

    t2 = time.time()
    print(f"Training took {t2 - t1:.2f} seconds")
    print(f"Total time: {t2 - t0:.2f} seconds")

    return final_vocab, merges

def process_chunk(args) -> dict:
    filename, start, end, PAT, special_tokens = args

    local_count = {}
    pat = re.compile(PAT)

    with open(filename, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")

        # Run pre-tokenization on your chunk and store the counts for each pre-token
        if special_tokens:
            pattern = f"({'|'.join(re.escape(s) for s in special_tokens)})"
            text_parts = re.split(pattern, chunk)
        else:
            text_parts = [chunk]
        
        # Apply regex
        for part in text_parts:
            if part in special_tokens:
                continue

            # Find all words and add to word_count
            pre_tokens = re.findall(pat, part)
            for tokens in pre_tokens:
                tokens_bytes = tokens.encode('utf-8')
                token_tuple = tuple(tokens_bytes)
                if token_tuple not in local_count: local_count[token_tuple] = 0
                local_count[token_tuple] += 1

    return local_count

def merge(vocab: dict, word_dict: dict, times: int) -> dict:
    '''merging logic'''
    # Save merges
    merges = []
    pair_freq = {}
    for pair in word_dict:
        for i in range(len(pair)-1):
            # save it as a tuple
            merge_pair = pair[i], pair[i+1]
            if not merge_pair in pair_freq: pair_freq[merge_pair] = 0
            pair_freq[merge_pair] += word_dict[pair]
    

    new_token_id = 256
    for t in tqdm(range(times)):
        # find max pair to merge
        max_pair = max(pair_freq, key=lambda p: (pair_freq[p], (vocab[p[0]], vocab[p[1]])))

        # Add this pair into merge[]
        merges.append((vocab[max_pair[0]], vocab[max_pair[1]]))

        # add new token to vocab
        new_token_bytes = vocab[max_pair[0]] + vocab[max_pair[1]]
        vocab[new_token_id] = new_token_bytes

        # words_to_update = pair_to_words[max_pair].copy()

        # check each word if they have max_pair to merge
        for word in list(word_dict.keys()):
            if max_pair in zip(word, word[1:]):
                freq = word_dict[word]
                # create a new word with max_pair merged
                new_word = []
                i = 0
                while i < len(word):
                    if i+1 < len(word) and (word[i] == max_pair[0] and word[i+1] == max_pair[1]):
                        new_word.append(new_token_id)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                # update pair_freq
                new_word_tuple = tuple(new_word)
                for p in zip(word, word[1:]):
                    pair_freq[p] -= freq
                for p in zip(new_word_tuple, new_word_tuple[1:]):
                    if p not in pair_freq: pair_freq[p] = 0
                    pair_freq[p] += freq

                # modify the dictionary
                if new_word_tuple in word_dict:
                    word_dict[new_word_tuple] += freq
                else:
                    word_dict[new_word_tuple] = freq

                del word_dict[word]
        
        new_token_id += 1

    return vocab, merges

import collections

def merge_efficient(vocab: dict, word_dict: dict, times: int) -> tuple[dict, list]:
    """
    Optimized BPE merge function.
    
    Args:
        vocab: Dictionary mapping token_id -> bytes
        word_dict: Dictionary mapping word_tuple -> frequency
        times: Number of merges to perform
        
    Returns:
        Updated vocab and list of merges
    """
    
    # 1. PREPARATION: Convert word_dict to a mutable list structure
    # We use a list of [tokens, frequency] so we can update words in-place.
    # Structure: [ [[t1, t2, ...], freq], [[t1, t2...], freq], ... ]
    word_list = []
    for word_tuple, freq in word_dict.items():
        word_list.append([list(word_tuple), freq])

    # 2. INDEXING: Build the initial stats and inverted index
    # pair_stats: maps (p0, p1) -> frequency count
    # pair_index: maps (p0, p1) -> set of indices in 'word_list' containing this pair
    pair_stats = collections.defaultdict(int)
    pair_index = collections.defaultdict(set)

    # Helper to calculate pairs for a single word and update stats/index
    def update_stats(tokens, freq, list_idx, add=True):
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i+1])
            if add:
                pair_stats[pair] += freq
                pair_index[pair].add(list_idx)
            else:
                pair_stats[pair] -= freq
                # Only remove from index if we are sure it's gone? 
                # Actually, safe simply to discard. 
                # Ideally we only discard if freq hits 0 or we do a lazy clean, 
                # but explicit discard is cleaner for logic.
                if pair in pair_index and list_idx in pair_index[pair]:
                    pair_index[pair].discard(list_idx)
                if pair_stats[pair] <= 0:
                    if pair in pair_stats: del pair_stats[pair]
                    if pair in pair_index: del pair_index[pair]

    # Build initial index
    for idx, (tokens, freq) in enumerate(word_list):
        update_stats(tokens, freq, idx, add=True)

    merges = []
    next_token_id = max(vocab.keys()) + 1 if vocab else 256

    # 3. MERGE LOOP
    for _ in tqdm(range(times), desc="Merging BPE"):
        if not pair_stats:
            break

        # Find the most frequent pair
        # Tie-breaker: frequency first, then lexicographical order of token IDs for determinism
        best_pair = max(pair_stats, key=lambda p: (pair_stats[p], (vocab[p[0]], vocab[p[1]])))
        
        # Record the merge
        merges.append((best_pair[0], best_pair[1]))
        
        # Create new token in vocab
        new_token_bytes = vocab[best_pair[0]] + vocab[best_pair[1]]
        vocab[next_token_id] = new_token_bytes
        
        # 4. UPDATE ONLY AFFECTED WORDS
        # We explicitly copy the set because we might modify pair_index inside the loop
        indices_to_update = list(pair_index[best_pair])
        
        for idx in indices_to_update:
            tokens, freq = word_list[idx]
            
            # OPTIMIZATION: "Subtract-Update-Add"
            # 1. Remove ALL stats for this word (it is about to change)
            update_stats(tokens, freq, idx, add=False)
            
            # 2. Perform the merge on the tokens list
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == best_pair[0] and tokens[i+1] == best_pair[1]:
                    new_tokens.append(next_token_id)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            
            # Update the word in our main list
            word_list[idx][0] = new_tokens
            
            # 3. Add ALL stats for the new version of the word
            update_stats(new_tokens, freq, idx, add=True)

        next_token_id += 1

    return vocab, merges


def save_tokenizer(vocab: dict, merges: list):
    prefix = "tiny_stories"

    vocab_str = {
        idx: token_bytes.decode('latin-1')
        for idx, token_bytes in vocab.items()
    }
    vocab_path = f"{prefix}_vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab_str, f, indent=2, ensure_ascii=False)

    merges_path = f"{prefix}_merges.txt"
    with open(merges_path, "w", encoding="utf-8") as f:
        for p1, p2 in merges:
            # p1 and p2 are bytes. Decode to write to text file.
            s1 = p1.decode("latin-1")
            s2 = p2.decode("latin-1")
            f.write(f"{s1} {s2}\n")

    print(f"Saved tokenizer to {vocab_path} and {merges_path}")

# For GPT-2 conversion of bytes to unicode
import functools

@functools.lru_cache()
def bytes_to_unicode():
    """
    Returns dictionary mapping byte values (0-255) to Unicode characters.
    e.g. 32 -> 'Ġ', 10 -> 'Ċ'
    """
    bs = (
        list(range(ord("!"), ord("~") + 1)) + 
        list(range(ord("¡"), ord("¬") + 1)) + 
        list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def save_gpt2_format(vocab, merges, prefix="tokenizer"):
    # Get the mapper
    byte_encoder = bytes_to_unicode()

    # --- Helper: Convert sequence of bytes to GPT-2 string ---
    # Input:  b' t'  (which is [32, 116])
    # Output: 'Ġt'
    def convert_bytes_to_gpt2(b_obj):
        return "".join([byte_encoder[b] for b in b_obj])

    print(f"Saving vocab to {prefix}_vocab.json ...")
    
    # 1. SAVE VOCAB (vocab.json)
    # Your 'vocab' is {ID: b'raw_bytes'}
    # We want {ID: 'Unicode_String'}
    vocab_gpt2 = {}
    for token_id, token_bytes in vocab.items():
        # Convert raw bytes to safe unicode string
        vocab_gpt2[token_id] = convert_bytes_to_gpt2(token_bytes)
        
    with open(f"{prefix}_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab_gpt2, f, indent=2, ensure_ascii=False)

    print(f"Saving merges to {prefix}_merges.txt ...")

    # 2. SAVE MERGES (merges.txt)
    # Your 'merges' is list of (b'part1', b'part2')
    with open(f"{prefix}_merges.txt", "w", encoding="utf-8") as f:
        # Optional: Write version header
        # f.write("#version: 0.2\n")
        
        for p1_bytes, p2_bytes in merges:
            # Convert both parts to GPT-2 strings
            s1 = convert_bytes_to_gpt2(p1_bytes)
            s2 = convert_bytes_to_gpt2(p2_bytes)
            
            # Write: "Ġ t" instead of "  t"
            f.write(f"{s1} {s2}\n")
            
    print("Done!")

if __name__ == "__main__":
    # input_path = "/home/sam/LMfromScratch/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt"
    input_path = "/home/sam/LMfromScratch/assignment1-basics/data/owt_train.txt"
    vocab_size = 32000
    special_token = ["<|endoftext|>"]
    vocab, merges = train_bpe(input_path, vocab_size, special_token)
    
    # save_tokenizer(vocab, merges)
    save_gpt2_format(vocab, merges, prefix="open_web_text_gpt2")

