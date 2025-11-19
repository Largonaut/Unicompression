"""
Unicode Mapper - Maps words to optimal Unicode characters

Creates optimal mappings from words/concepts to Unicode characters
based on:
1. Word frequency (high frequency → low token count chars)
2. Unicode character token count (prefer 1-token > 2-token)
3. Semantic clustering (similar words → similar Unicode blocks)
"""

import json
from typing import Dict, List, Tuple, Set, Optional
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class UnicodeMapping:
    """Represents a word→Unicode character mapping."""
    word: str
    unicode_char: str
    codepoint: int
    token_count: int
    word_rank: int
    word_frequency: float


class UnicodeMapper:
    """
    Creates optimal word→Unicode character mappings.

    Strategy:
    1. Sort words by frequency (most frequent first)
    2. Sort Unicode chars by token count (1-token first, then 2-token)
    3. Assign sequentially: highest frequency word → lowest token count char
    """

    def __init__(self):
        self.mappings: List[UnicodeMapping] = []
        self.word_to_unicode: Dict[str, str] = {}
        self.unicode_to_word: Dict[str, str] = {}
        self.codepoint_to_word: Dict[int, str] = {}

        # Token count data
        self.single_token_chars: List[int] = []
        self.double_token_chars: List[int] = []
        self.unicode_token_map: Dict[int, int] = {}

    def load_unicode_token_data(self, filepath: str) -> bool:
        """Load Unicode→token count mapping."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            self.single_token_chars = data.get("single_token_chars", [])
            self.double_token_chars = data.get("double_token_chars", [])
            self.unicode_token_map = {int(cp): tc for cp, tc in data["mapping"].items()}

            print(f"✓ Loaded Unicode token data: {len(self.single_token_chars)} single-token, "
                  f"{len(self.double_token_chars)} double-token chars")
            return True

        except Exception as e:
            print(f"✗ Failed to load Unicode token data: {e}")
            return False

    def filter_usable_characters(self) -> List[Tuple[int, int]]:
        """
        Filter Unicode characters that are suitable for compression.

        Excludes:
        - Control characters
        - Combining marks
        - Private use areas
        - Surrogates

        Returns:
            List of (codepoint, token_count) tuples, sorted by token count then codepoint
        """
        usable = []

        # Exclude ranges
        exclude_ranges = [
            (0x0000, 0x0020),  # C0 controls
            (0x007F, 0x00A0),  # C1 controls
            (0x0300, 0x0370),  # Combining diacriticals
            (0xD800, 0xF900),  # Surrogates and private use
            (0xFDD0, 0xFDF0),  # Non-characters
            (0xFFF0, 0xFFFF),  # Specials
        ]

        for codepoint, token_count in self.unicode_token_map.items():
            # Check if in exclude range
            excluded = False
            for start, end in exclude_ranges:
                if start <= codepoint < end:
                    excluded = True
                    break

            if not excluded and token_count <= 2:
                usable.append((codepoint, token_count))

        # Sort by token count first, then by codepoint
        # This gives us: all 1-token chars, then all 2-token chars
        usable.sort(key=lambda x: (x[1], x[0]))

        print(f"✓ Found {len(usable)} usable Unicode characters")
        print(f"  → {len([c for c in usable if c[1] == 1])} single-token")
        print(f"  → {len([c for c in usable if c[1] == 2])} double-token")

        return usable

    def create_mappings(
        self,
        words: List[str],
        word_frequencies: Dict[str, float],
        word_ranks: Dict[str, int]
    ) -> List[UnicodeMapping]:
        """
        Create optimal word→Unicode mappings.

        Args:
            words: List of words to map (should be pre-sorted by frequency)
            word_frequencies: Word→frequency mapping
            word_ranks: Word→rank mapping

        Returns:
            List of UnicodeMapping objects
        """
        print("\n=== Creating Word→Unicode Mappings ===\n")

        # Get usable Unicode characters
        usable_chars = self.filter_usable_characters()

        if len(words) > len(usable_chars):
            print(f"⚠ Warning: {len(words)} words but only {len(usable_chars)} usable Unicode chars")
            print(f"  → Will need multi-character encoding for some words")

        # Create mappings
        mappings = []
        for i, word in enumerate(words):
            if i >= len(usable_chars):
                print(f"⚠ Ran out of single Unicode characters at word {i}")
                break

            codepoint, token_count = usable_chars[i]
            unicode_char = chr(codepoint)

            mapping = UnicodeMapping(
                word=word,
                unicode_char=unicode_char,
                codepoint=codepoint,
                token_count=token_count,
                word_rank=word_ranks.get(word, 0),
                word_frequency=word_frequencies.get(word, 0.0)
            )

            mappings.append(mapping)

            # Update lookup dictionaries
            self.word_to_unicode[word] = unicode_char
            self.unicode_to_word[unicode_char] = word
            self.codepoint_to_word[codepoint] = word

        self.mappings = mappings

        print(f"✓ Created {len(mappings)} word→Unicode mappings")
        return mappings

    def get_compression_statistics(self) -> Dict:
        """Calculate compression statistics."""
        if not self.mappings:
            return {}

        single_token_count = sum(1 for m in self.mappings if m.token_count == 1)
        double_token_count = sum(1 for m in self.mappings if m.token_count == 2)

        # Calculate average tokens saved
        # Assume average English word is 3-4 tokens
        avg_tokens_before = 3.5
        avg_tokens_after = (single_token_count * 1 + double_token_count * 2) / len(self.mappings)
        tokens_saved_percent = ((avg_tokens_before - avg_tokens_after) / avg_tokens_before) * 100

        stats = {
            "total_mappings": len(self.mappings),
            "single_token_mappings": single_token_count,
            "double_token_mappings": double_token_count,
            "average_tokens_per_word": avg_tokens_after,
            "estimated_token_savings_percent": tokens_saved_percent,
            "coverage": {
                "top_1k": sum(1 for m in self.mappings if m.word_rank <= 1000),
                "top_10k": sum(1 for m in self.mappings if m.word_rank <= 10000),
                "top_100k": sum(1 for m in self.mappings if m.word_rank <= 100000),
            }
        }

        return stats

    def save_mappings(self, filepath: str):
        """Save word→Unicode mappings to JSON file."""
        stats = self.get_compression_statistics()

        data = {
            "metadata": {
                "version": "0.1.0",
                "total_mappings": len(self.mappings),
                "statistics": stats
            },
            "mappings": [
                {
                    "word": m.word,
                    "unicode_char": m.unicode_char,
                    "codepoint": m.codepoint,
                    "codepoint_hex": f"U+{m.codepoint:04X}",
                    "token_count": m.token_count,
                    "word_rank": m.word_rank,
                    "word_frequency": m.word_frequency
                }
                for m in self.mappings
            ]
        }

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"\n✓ Saved {len(self.mappings)} mappings to: {filepath}")

        # Also save compact lookup dictionaries
        lookup_file = filepath.replace('.json', '_lookup.json')
        lookup_data = {
            "word_to_unicode": self.word_to_unicode,
            "unicode_to_word": self.unicode_to_word
        }

        with open(lookup_file, 'w', encoding='utf-8') as f:
            json.dump(lookup_data, f, ensure_ascii=False)

        print(f"✓ Saved lookup tables to: {lookup_file}")

    def load_mappings(self, filepath: str) -> bool:
        """Load previously saved mappings."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            self.mappings = [
                UnicodeMapping(
                    word=item["word"],
                    unicode_char=item["unicode_char"],
                    codepoint=item["codepoint"],
                    token_count=item["token_count"],
                    word_rank=item["word_rank"],
                    word_frequency=item["word_frequency"]
                )
                for item in data["mappings"]
            ]

            # Rebuild lookup dictionaries
            for m in self.mappings:
                self.word_to_unicode[m.word] = m.unicode_char
                self.unicode_to_word[m.unicode_char] = m.word
                self.codepoint_to_word[m.codepoint] = m.word

            print(f"✓ Loaded {len(self.mappings)} mappings from {filepath}")
            return True

        except Exception as e:
            print(f"✗ Failed to load mappings: {e}")
            return False

    def compress_word(self, word: str) -> Optional[str]:
        """Compress a single word to its Unicode representation."""
        return self.word_to_unicode.get(word.lower())

    def decompress_char(self, unicode_char: str) -> Optional[str]:
        """Decompress a Unicode character back to its word."""
        return self.unicode_to_word.get(unicode_char)


def main():
    """Test Unicode mapper."""
    mapper = UnicodeMapper()

    # This would normally load from pre-generated files
    print("=== Unicode Mapper Test ===")
    print("This module requires tokenizer analysis and word frequency data.")
    print("Run the full pipeline with: python build_compression_pack.py")


if __name__ == "__main__":
    main()
