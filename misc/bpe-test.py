def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]): # Pythonic way to iterate consecutive elements
        counts[pair] = counts.get(pair, 0) + 1 #get returns 0 if pair is not found
    return counts

def merge(ids, pair, idx):
  # in the list of ints (ids), replace all consecutive occurences of pair with the new token idx
  newids = []
  i = 0
  while i < len(ids):
    # if we are not at the very last position AND the pair matches, replace it
    if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
      newids.append(idx)
      i += 2
    else:
      newids.append(ids[i])
      i += 1
  return newids

def decode(ids, vocab):
  # given ids (list of integers), return Python string
  tokens = b"".join(vocab[idx] for idx in ids)
  text = tokens.decode("utf-8", errors="replace")
  return text

def encode(text):
  # given a string, return list of integers (the tokens)
  tokens = list(text.encode("utf-8"))
  while len(tokens) >= 2:
    stats = get_stats(tokens)
    pair = min(stats, key=lambda p: merges.get(p, float("inf")))
    if pair not in merges:
      break # nothing else can be merged
    idx = merges[pair]
    tokens = merge(tokens, pair, idx)
  return tokens

# print(list("안녕하세요 👋 (hello in Korean!)".encode("utf-8")))
text = "I've seen things you people wouldn't believe. Attack ships on fire off the shoulder of Orion. I watched C-beams glitter in the dark near the Tannhäuser Gate. All those moments will be lost in time, like tears in rain. Time to die."
text = "Ｕｎｉｃｏｄｅ! 🅤🅝🅘🅒🅞🅓🅔‽ 🇺‌🇳‌🇮‌🇨‌🇴‌🇩‌🇪! 😄 The very name strikes fear and awe into the hearts of programmers worldwide. We all know we ought to “support Unicode” in our software (whatever that means—like using wchar_t for all the strings, right?). But Unicode can be abstruse, and diving into the thousand-page Unicode Standard plus its dozens of supplementary annexes, reports, and notes can be more than a little intimidating. I don’t blame programmers for still finding the whole thing mysterious, even 30 years after Unicode’s inception."

with open('inputs/shakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read()

raw_tokens = text.encode("utf-8")
tokens = text.encode("utf-8") # raw byte
tokens = list(map(int, tokens)) # convert to a list of integers in range 0..255 for convenience
# print(tokens)
stats = get_stats(tokens)
# print(stats)
# print(sorted(((v,k) for k,v in stats.items()), reverse=True))
top_pair = max(stats, key=stats.get)
# print(top_pair)
# print(merge([5, 6, 6, 7, 9, 1], (6, 7), 99))

vocab_size = 276 # the desired final vocabulary size
num_merges = vocab_size - 256

merges = {} # (int, int) -> int
for i in range(num_merges):
  stats = get_stats(tokens)
  pair = max(stats, key=stats.get)
  idx = 256 + i
#   print(f"merging {pair} into a new token {idx}")
  tokens = merge(tokens, pair, idx)
  merges[pair] = idx

print("raw tokens length:", len(raw_tokens))
print("compressed tokens length:", len(tokens))
print(f"compression ratio: {len(raw_tokens) / len(tokens):.2f}X")

vocab = {idx: bytes([idx]) for idx in range(256)}
# print(merges)

# merged tokens get added to this dict with their combined bytes value
for (p0, p1), idx in merges.items():
    vocab[idx] = vocab[p0] + vocab[p1]

print(decode(encode("hello world"), vocab))