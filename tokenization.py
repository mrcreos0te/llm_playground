import re

def build_char_tokenizer(text: str):
    """
    Build a character-level tokenizer from a corpus.

    Each individual character is a token.

    Returns
    -------
    encode    : str  -> list[int]
    decode    : list[int] -> str
    vocab_size: int
    """
    chars = sorted(set(text))
    stoi  = {ch: i for i, ch in enumerate(chars)}
    itos  = {i: ch for i, ch in enumerate(chars)}

    def encode(s: str) -> list[int]:
        return [stoi[c] for c in s]

    def decode(ids: list[int]) -> str:
        return ''.join(itos[i] for i in ids)

    return encode, decode, len(chars)


# Pattern: words (incl. contractions), punctuation, whitespace runs
_PATTERN = re.compile(r"[a-zA-Z']+|[^\w\s]|\s+")

def build_tokenizer(text: str):
    """
    Build a word-level tokenizer from a corpus.

    Tokens are:
      - words / contractions  ("hello", "don't")
      - punctuation           (",", ":", "!")
      - whitespace runs       (" ", "\n")

    Joining all decoded tokens reconstructs the original text exactly.

    Returns
    -------
    encode    : str  -> list[int]
    decode    : list[int] -> str
    vocab_size: int
    """
    tokens = _PATTERN.findall(text)
    vocab  = sorted(set(tokens))
    stoi   = {t: i for i, t in enumerate(vocab)}
    itos   = {i: t for i, t in enumerate(vocab)}

    def encode(s: str) -> list[int]:
        return [stoi[t] for t in _PATTERN.findall(s)]

    def decode(ids: list[int]) -> str:
        return ''.join(itos[i] for i in ids)

    return encode, decode, len(vocab)
