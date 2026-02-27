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

        _interval_start = time.time()
        _tokens_at_interval_start = len(tokens)

        for i in range(num_merges):
            _iter_start = time.time()

            stats = get_stats(tokens)
            _stats_time = time.time() - _iter_start

            if not stats:
                print(f"  [!] No pairs left at merge {i+1} — stopping early.")
                break

            pair = max(stats, key=stats.get)
            idx = 256 + i

            _merge_start = time.time()
            tokens = merge(tokens, pair, idx)
            _merge_time = time.time() - _merge_start

            self.merges[pair] = idx
            self.vocab[idx] = self.vocab[pair[0]] + self.vocab[pair[1]]

            _iter_time = time.time() - _iter_start

            # warn if a single iteration is unusually slow
            if _iter_time > 2.0:
                print(f"  [SLOW] merge {i+1}: {_iter_time:.2f}s total "
                      f"(get_stats={_stats_time:.2f}s, merge={_merge_time:.2f}s) "
                      f"| tokens={len(tokens):,} | pair_freq={stats[pair]} "
                      f"| unique_pairs={len(stats):,}")

            if (i + 1) % log_every == 0 or i == num_merges - 1:
                _interval_time = time.time() - _interval_start
                _tokens_merged = _tokens_at_interval_start - len(tokens)
                print(f"  [{i+1:>{len(str(num_merges))}}/{num_merges}] token {idx} = {self.vocab[idx]!r} "
                      f"| freq={stats[pair]} | unique_pairs={len(stats):,} "
                      f"| tokens={len(tokens):,} (-{_tokens_merged:,}) "
                      f"| last {log_every} merges: {_interval_time:.1f}s "
                      f"({_interval_time/log_every*1000:.0f}ms/merge)")
                _interval_start = time.time()
                _tokens_at_interval_start = len(tokens)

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

    def encode_fast(self, text: str) -> list[int]:
        """
        Priority-queue BPE encoder. O(n log m) vs O(n * m) for encode().

        Uses a doubly linked list (index-based prev/nxt arrays) so each merge
        is an O(1) pointer update instead of a full-list rewrite.
        A min-heap keyed by merge rank ensures we always apply the
        highest-priority merge next, and stale heap entries are discarded
        lazily via a rank-validation check.
        """
        import heapq
        print(f"Encoding (fast) {len(text):,} chars...")
        _t = time.time()

        tokens = list(text.encode("utf-8"))
        n = len(tokens)
        if n <= 1:
            print(f"Encoding (fast) done: {n:,} tokens  ({time.time() - _t:.1f}s)")
            return tokens

        # --- doubly linked list over token indices ---
        vals     = list(tokens)
        prev     = list(range(-1, n - 1))  # prev[0] = -1  (no predecessor)
        nxt      = list(range(1, n + 1))   # nxt[n-1] = n  (past-end sentinel)
        deleted  = [False] * n

        # --- seed heap with all adjacent pairs that have a known merge ---
        heap = []
        for i in range(n - 1):
            pair = (vals[i], vals[i + 1])
            if pair in self.merges:
                heapq.heappush(heap, (self.merges[pair], i))

        while heap:
            rank, i = heapq.heappop(heap)

            # discard stale entries: node deleted or pair has changed
            if deleted[i]:
                continue
            j = nxt[i]
            if j >= n or deleted[j]:
                continue
            if self.merges.get((vals[i], vals[j])) != rank:
                continue

            # apply merge: absorb j into i, mark j deleted
            vals[i] = rank          # rank IS the new merged token id
            deleted[j] = True
            k = nxt[j]
            nxt[i] = k
            if k < n:
                prev[k] = i

            # push new pairs formed at the two boundaries
            pi = prev[i]
            if pi >= 0:
                new_pair = (vals[pi], vals[i])
                if new_pair in self.merges:
                    heapq.heappush(heap, (self.merges[new_pair], pi))
            if k < n:
                new_pair = (vals[i], vals[k])
                if new_pair in self.merges:
                    heapq.heappush(heap, (self.merges[new_pair], i))

        # traverse linked list to collect surviving tokens
        result = []
        i = 0
        while i < n:
            result.append(vals[i])
            i = nxt[i]

        print(f"Encoding (fast) done: {len(result):,} tokens  ({time.time() - _t:.1f}s)")
        return result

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
