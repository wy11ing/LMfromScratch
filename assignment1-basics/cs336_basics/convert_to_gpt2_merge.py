import functools

# 1. THE GPT-2 MAPPING HELPER
@functools.lru_cache()
def bytes_to_unicode():
    """
    Returns the mapping from Byte Value (0-255) -> Printable Unicode Char.
    e.g., Byte 32 (Space) -> 'Ġ'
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

def rescue_and_convert(input_path, output_path):
    print(f"Rescuing {input_path} and converting to GPT-2 format...")
    
    # Get the encoder (Byte -> Ġ)
    byte_encoder = bytes_to_unicode()
    
    # helper to convert latin-1 string -> GPT-2 string
    # e.g. " " -> b' ' -> 'Ġ'
    def to_gpt2(s_latin1):
        b_obj = s_latin1.encode('latin-1')
        return "".join(byte_encoder[b] for b in b_obj)

    # 1. Initialize known tokens (as latin-1 strings, same as your current file)
    known_tokens = {bytes([i]).decode('latin-1') for i in range(256)}
    
    saved_count = 0
    
    with open(input_path, "r", encoding="utf-8") as f_in, \
         open(output_path, "w", encoding="utf-8") as f_out:
        
        # Write a header comment (optional, but helpful)
        f_out.write("#version: 0.2\n")
        
        for line_num, line in enumerate(f_in):
            line = line.strip('\n')
            if not line: continue
            
            # --- RESCUE LOGIC (Find the split) ---
            found_split = False
            p1, p2 = None, None
            
            # Try splitting at every position
            for i in range(1, len(line)):
                # Assume valid split is at index i
                cand_p1 = line[:i]
                cand_p2 = line[i+1:] # Skip the space delimiter at i
                
                if cand_p1 in known_tokens and cand_p2 in known_tokens:
                    p1, p2 = cand_p1, cand_p2
                    found_split = True
                    break
            
            # Fallback if specific split not found (e.g. simple tokens)
            if not found_split:
                parts = line.split(" ")
                if len(parts) == 2:
                    p1, p2 = parts[0], parts[1]
                    found_split = True
            
            # --- SAVE LOGIC (Convert & Write) ---
            if found_split and p1 is not None:
                # Add merged result to known tokens so future merges can use it
                known_tokens.add(p1 + p2)
                
                # Convert to GPT-2 format (visible spaces)
                p1_gpt2 = to_gpt2(p1)
                p2_gpt2 = to_gpt2(p2)
                
                # Write to text file: "Ġ t"
                f_out.write(f"{p1_gpt2} {p2_gpt2}\n")
                saved_count += 1
            else:
                print(f"⚠️ Skipping line {line_num}: '{line}' (Could not resolve)")

    print(f"Done! Converted {saved_count} merges to {output_path}")

# --- RUN IT ---
rescue_and_convert("/home/sam/LMfromScratch/assignment1-basics/open_web_text_merges.txt", "merges_gpt2_open.txt")