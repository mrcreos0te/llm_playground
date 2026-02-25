import re

test_str = "I've seen things you people wouldn't believe. Attack ships on fire off the shoulder of Orion. I watched C-beams glitter in the dark near the Tannhäuser Gate. All those moments will be lost in time, like tears in rain. Time to die."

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


if __name__ == "__main__":
    # --- Character-level tokenizer ---
    char_encode, char_decode, char_vocab_size = build_char_tokenizer(test_str)
    char_ids = char_encode(test_str)

    print("=== Character-level tokenizer ===")
    print(f"Vocab size : {char_vocab_size}")
    print(f"Token IDs  : {char_ids[:20]} ...")
    print(f"Decoded    : {char_decode(char_ids[:20])} ...")
    print()

    # --- Word-level tokenizer ---
    word_encode, word_decode, word_vocab_size = build_tokenizer(test_str)
    word_ids = word_encode(test_str)

    tokens = _PATTERN.findall(test_str)
    vocab  = sorted(set(tokens))

    print("=== Word-level tokenizer ===")
    print(f"Vocab size : {word_vocab_size}")
    print(f"Vocabulary : {vocab}")
    print(f"Token IDs  : {word_ids[:10]} ...")
    print(f"Decoded    : '{word_decode(word_ids[:10])}' ...")
