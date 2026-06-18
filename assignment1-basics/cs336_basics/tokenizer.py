import os
import regex as re
import json

from typing import Iterable, Iterator

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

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


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        '''
        Should accept extra special tokens
        '''
        self.vocab = vocab
        # Save merges as a dict for fast lookup
        self.merges = {pair: i for i, pair in enumerate(merges)}

        # Save an inverse vocab to speed up lookup
        self.token_to_id = {v: k for k, v in self.vocab.items()}
        
        if special_tokens:
            self.st = sorted(special_tokens, key=len, reverse=True)
        else:
            self.st = []

        # append new ids for special_tokens
        new_id = max(self.vocab.keys()) + 1 if self.vocab else 0
        for st in self.st:
            st_bytes = st.encode('utf-8')
            if st_bytes not in self.token_to_id:
                self.vocab[new_id] = st_bytes
                self.token_to_id[st_bytes] = new_id
                new_id += 1


        self.pat = re.compile(PAT)
    
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        '''
        Class method that constructs and return a Tokenizer from a serialized vocab and merges
        '''
        # save bytes_to_unicode as encoder and the reverse as decoder
        encoder = bytes_to_unicode()
        decoder = {v: k for k, v in encoder.items()}

        # helper function to convert character to bytes using decoder
        def convert_to_bytes(s):
            return bytes([decoder[c] for c in s])
            
        # vocab: first convert all characters to bytes using decoder and then save it as a dict
        with open(vocab_filepath, 'r', encoding='utf-8') as f:
            raw_vocab = json.load(f)
        
        vocab = {
            int(i): convert_to_bytes(token_string)
            for i, token_string in raw_vocab.items()
        }

        # merges: first convert all characters to bytes using decoder and then save it as a dict
        merges = []
        with open(merges_filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue

                parts = line.split(' ')

                p1 = convert_to_bytes(parts[0])
                p2 = convert_to_bytes(parts[1])

                merges.append((p1, p2))

        return cls(vocab, merges, special_tokens)
    
    def encode(self, text: str) -> list[int]:
        '''
        Encode a input text into a sequence of token IDs
        '''
        ids = []

        if self.st:
            pattern = f"({'|'.join(re.escape(s) for s in self.st)})"
            text_parts = re.split(pattern, text)
        else:
            text_parts = [text]

        for part in text_parts:
            if not part: continue
            if self.st and part in self.st:
                parts_bytes = part.encode('utf-8')
                if parts_bytes in self.token_to_id:
                    ids.append(self.token_to_id[parts_bytes])
                continue
            pretokenized = re.findall(self.pat, part)
            for tok in pretokenized:
                token_bytes = [bytes([b]) for b in tok.encode('utf-8')]
                # keep them as bytes objects
                merged_tokens = self._bpe(token_bytes)
                ids.extend(self.token_to_id[tok] for tok in merged_tokens)

        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        '''
        Given an iterable of strings, return a generator that lazily yields token IDs
        Should watch out for large files that can be loaded directly into memory
        '''
        for text_chunk in iterable:
            ids = self.encode(text_chunk)
            for id in ids:
                yield id
    
    def decode(self, ids: list[int]) -> str:
        '''
        Decode a sequence of token IDs into text
        '''
        decode_str = b""
        for id in ids:
            decode_str += self.vocab[id]

        return decode_str.decode('utf-8', errors='replace')
    
    def _bpe(self, token_bytes: list[bytes]) -> list[bytes]:
        '''
        Helper function to iterate until no merges are found
        '''
        while len(token_bytes) >= 2:
            # pairs: pairs of adjacent bytes to check whether they are in self.merge
            pairs = [(token_bytes[i], token_bytes[i+1]) for i in range(len(token_bytes)-1)]
            # mergeble_pairs: find the pair with the lowest order
            mergeable_pairs = {p: self.merges[p] for p in pairs if p in self.merges}

            # break if no pairs in merges anymore
            if not mergeable_pairs: break

            best_pair = min(mergeable_pairs, key=mergeable_pairs.get)
            # save new tokens after merging
            new_tokens = []
            i = 0
            while i < len(token_bytes):
                if i < len(token_bytes)-1 and (token_bytes[i] == best_pair[0] and token_bytes[i+1] == best_pair[1]):
                    new_tokens.append(token_bytes[i] + token_bytes[i+1])
                    i += 2
                else:
                    new_tokens.append(token_bytes[i])
                    i += 1
            # update token_bytes to new_tokens
            token_bytes = new_tokens 

        return token_bytes

import numpy as np
import os
import argparse

from tqdm import tqdm

def encode_file(args):
    if not os.path.isfile(args.vocab):
        print("[Error]: vocab file is not valid")
        return
    if not os.path.isfile(args.merges):
        print("[Error]: merges file is not valid")
        return
    if not os.path.isfile(args.input):
        print("[Error]: input path is not valid")
    
    tokenizer = Tokenizer.from_files(args.vocab, args.merges, ['<|endoftext|>'])

    print("Start encoding...")
    with open(args.output, 'wb') as f_out:
        with open(args.input, 'r', encoding='utf-8') as f_in:
            for line in tqdm(f_in, desc="Processing lines"):
                line = line.strip()
                if not line: continue

                ids = tokenizer.encode(line)
                eot_id = tokenizer.token_to_id[b"<|endoftext|>"]
                if ids[-1] != eot_id:
                    ids.append(eot_id)

                chunk = np.array(ids, dtype=np.uint16)
                f_out.write(chunk.tobytes())    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vocab', type=str, required=True)
    parser.add_argument('--merges', type=str, required=True)
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)

    args = parser.parse_args()
    encode_file(args)

    return

if __name__ == "__main__":
    main()