"""Build tokenizer_corpus.txt from slices of the source texts."""

def take_percent(path, pct):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    cutoff = int(len(text) * pct)
    while cutoff < len(text) and text[cutoff] != '\n':
        cutoff += 1
    return text[:cutoff + 1]

def take_all(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

parts = [
    take_percent('inputs/shakespeare.txt', 0.25),
    take_percent('inputs/elizabethan_dramatists.txt', 0.25),
    take_all('inputs/marlowe_vol2.txt'),
]

out = '\n'.join(parts)
out_path = 'inputs/tokenizer_corpus.txt'
with open(out_path, 'w', encoding='utf-8') as f:
    f.write(out)

print(f"shakespeare slice:       {len(parts[0]):>10,} chars")
print(f"elizabethan_dram slice:  {len(parts[1]):>10,} chars")
print(f"marlowe_vol2 (full):     {len(parts[2]):>10,} chars")
print(f"total written:           {len(out):>10,} chars  ->  {out_path}")
