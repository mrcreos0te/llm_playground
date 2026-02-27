"""
Extract dialogue pairs from Galsworthy plays for fine-tuning.

Dialogue format in the source text:
    SPEAKER.  [optional stage direction]  utterance text
    continuation of utterance on next line (no leading name)

Output format (JSONL):
    {"prompt": "SPEAKER: utterance", "completion": "SPEAKER: utterance"}

Each pair is two consecutive utterances (by different speakers by default).
"""

import re
import json
import argparse
from pathlib import Path

# Match a dialogue line: ALL_CAPS name at column 0, followed by period + 2+ spaces.
# [ \t]{2,} ensures we don't eat newlines (which would match act/scene headings).
# Name length capped at 35 chars to avoid runaway matches.
DIALOGUE_RE = re.compile(
    r'^([A-Z][A-Z .]{1,35}?)\.[ \t]{2,}'
    r'(.*)',
    re.MULTILINE,
)

# Remove inline stage directions in [brackets] — may span multiple lines.
STAGE_DIR_RE = re.compile(r'\[.*?\]', re.DOTALL)


def clean_text(text: str) -> str:
    text = STAGE_DIR_RE.sub('', text)
    return ' '.join(text.split())


def parse_dialogues(path: Path) -> list[dict]:
    raw = path.read_text(encoding='utf-8')
    matches = list(DIALOGUE_RE.finditer(raw))

    dialogues = []
    for i, m in enumerate(matches):
        speaker = m.group(1).strip()
        # Collect everything from this match to the start of the next
        start = m.start(2)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        text = clean_text(raw[start:end])
        if text:
            dialogues.append({'speaker': speaker, 'text': text})

    return dialogues


def extract_pairs(dialogues: list[dict], skip_same_speaker: bool = True) -> list[dict]:
    pairs = []
    for i in range(len(dialogues) - 1):
        a, b = dialogues[i], dialogues[i + 1]
        if skip_same_speaker and a['speaker'] == b['speaker']:
            continue
        pairs.append({
            'prompt': f"{a['speaker']}: {a['text']}",
            'completion': f"{b['speaker']}: {b['text']}",
        })
    return pairs


def main():
    parser = argparse.ArgumentParser(description='Extract dialogue pairs for fine-tuning.')
    parser.add_argument('input', type=Path, help='Input play text file')
    parser.add_argument('-o', '--output', type=Path, default=None,
                        help='Output JSONL file (default: <input_stem>_pairs.jsonl)')
    parser.add_argument('--allow-same-speaker', action='store_true',
                        help='Include consecutive turns by the same speaker')
    args = parser.parse_args()

    output = args.output or args.input.with_name(args.input.stem + '_pairs.jsonl')

    dialogues = parse_dialogues(args.input)
    pairs = extract_pairs(dialogues, skip_same_speaker=not args.allow_same_speaker)

    output.write_text(
        '\n'.join(json.dumps(p, ensure_ascii=False) for p in pairs),
        encoding='utf-8',
    )

    print(f"Parsed {len(dialogues)} utterances -> {len(pairs)} pairs")
    print(f"Written to {output}")


if __name__ == '__main__':
    main()
