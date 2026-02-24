import time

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


class BPETokenizer:
    def __init__(self):
        self.merges = {}  # (int, int) -> int
        self.vocab = {}   # int -> bytes

    def train(self, text: str, vocab_size: int):
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        tokens = list(text.encode("utf-8"))
        print(f"BPE training: {num_merges} merges on {len(tokens):,} tokens")
        _train_start = time.time()

        log_every = max(1, num_merges // 100)

        self.vocab = {idx: bytes([idx]) for idx in range(256)}

        for i in range(num_merges):
            stats = get_stats(tokens)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = 256 + i
            tokens = merge(tokens, pair, idx)
            self.merges[pair] = idx
            self.vocab[idx] = self.vocab[pair[0]] + self.vocab[pair[1]]

            if (i + 1) % log_every == 0 or i == num_merges - 1:
                print(f"  [{i+1:>{len(str(num_merges))}}/{num_merges}] token {idx} = {self.vocab[idx]!r}  (freq {stats[pair]})")

        _train_elapsed = time.time() - _train_start
        print(f"BPE training done. Vocab size: {len(self.vocab)}  ({_train_elapsed:.1f}s)")

    def encode(self, text: str) -> list[int]:
        print(f"Encoding {len(text):,} chars...")
        _t = time.time()
        tokens = list(text.encode("utf-8"))
        while len(tokens) >= 2:
            stats = get_stats(tokens)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            tokens = merge(tokens, pair, self.merges[pair])
        print(f"Encoding done: {len(tokens):,} tokens  ({time.time() - _t:.1f}s)")
        return tokens

    def decode(self, ids: list[int]) -> str:
        print(f"Decoding {len(ids):,} tokens...")
        _t = time.time()
        tokens = b"".join(self.vocab[idx] for idx in ids)
        result = tokens.decode("utf-8", errors="replace")
        print(f"Decoding done: {len(result):,} chars  ({time.time() - _t:.1f}s)")
        return result

    def save(self, path: str):
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({'merges': self.merges, 'vocab': self.vocab}, f)

    @classmethod
    def load(cls, path: str) -> 'BPETokenizer':
        import pickle
        obj = cls()
        with open(path, 'rb') as f:
            data = pickle.load(f)
        obj.merges = data['merges']
        obj.vocab = data['vocab']
        return obj
