from tokenizer import Tokenizer
import os
import argparse
import time

def compression_rate_throughput(tokenizer: Tokenizer, text: str):
    total_bytes = len(text.encode('utf-8'))

    start_time = time.time()

    ids = tokenizer.encode(text)

    end_time = time.time()

    total_tokens = len(ids)

    if total_tokens == 0:
        return 0.0

    compression_ratio = total_bytes / total_tokens
    duration = end_time - start_time
    throughput_bytes = total_bytes / duration
    throughput_token = total_tokens / duration

    print(f"Original bytes: {total_bytes}")
    print(f"Token counts: {total_tokens}")
    print(f"Duration: {duration}s")
    print(f"Compression ratio: {compression_ratio:.2f}")
    print(f"Throughput: {throughput_bytes:.2f} bytes/sec, {throughput_token:.2f} tokens/sec")

def main(arg):
    # model = Tokenizer.from_files(
    #     '/home/sam/LMfromScratch/assignment1-basics/open_web_text_gpt2_vocab.json',
    #     '/home/sam/LMfromScratch/assignment1-basics/open_web_text_gpt2_merges.txt',
    #     ['<|endoftext|>'])
    model = Tokenizer.from_files(
        '/home/sam/LMfromScratch/assignment1-basics/tiny_stories_vocab.json',
        '/home/sam/LMfromScratch/assignment1-basics/tiny_stories_merges.txt',
        ['<|endoftext|>'])

    text_to_process = ""

    if arg.input:
        if os.path.isfile(arg.input):
            try:
                with open(arg.input, 'r', encoding='utf-8') as f:
                    text_to_process = f.read()
            except Exception as e:
                print(f"Error reading file: {e}")
                return
    elif arg.text:
        text_to_process = arg.text
    
    compression_rate_throughput(model, text_to_process)

    '''
    print(f"Original Text: {arg.text}")

    ids = model.encode(arg.text)
    print(f"Ids: {ids}")

    decode_str = model.decode(ids)
    print(f"Decode string: {decode_str}")

    if decode_str == arg.text:
        print("Strings are the same!")
    else:
        print("Not the same")
    '''

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate BPE Compression Ratio")
    
    # Define mutually exclusive group so user doesn't pass both
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--text', type=str, help="Raw text string to process")
    group.add_argument('--input', type=str, help="Path to a text file to process")

    args = parser.parse_args()

    main(args)