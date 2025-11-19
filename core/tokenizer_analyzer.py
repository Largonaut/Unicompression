"""
Tokenizer Analyzer - Analyzes which Unicode characters are 1-token vs 2-token

Targets Gemini/Gemma tokenizer to build a comprehensive mapping of Unicode
code points to their token counts.
"""

import json
from typing import Dict, List, Tuple, Set
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm


class TokenizerAnalyzer:
    """
    Analyzes Unicode characters to determine token counts in target tokenizer.

    Uses the Gemini/Gemma tokenizer to identify which Unicode characters
    compress to 1 token vs 2 tokens vs more.
    """

    def __init__(self, tokenizer_name: str = "gemini-1.5"):
        """
        Initialize tokenizer analyzer.

        Args:
            tokenizer_name: Target tokenizer ("gemini-1.5", "gemma-2")
        """
        self.tokenizer_name = tokenizer_name
        self.tokenizer = None
        self.unicode_token_map: Dict[int, int] = {}  # codepoint → token_count
        self.token_categories: Dict[int, Set[int]] = defaultdict(set)  # token_count → codepoints

    def load_tokenizer(self):
        """Load the Gemini/Gemma tokenizer."""
        try:
            # Try to load Gemma tokenizer from transformers
            from transformers import AutoTokenizer

            # Gemma 2 uses the same tokenizer family as Gemini
            model_map = {
                "gemini-1.5": "google/gemma-2-9b",
                "gemma-2": "google/gemma-2-9b",
                "gemma-2-9b": "google/gemma-2-9b",
                "gemma-2-27b": "google/gemma-2-27b"
            }

            model_name = model_map.get(self.tokenizer_name, "google/gemma-2-9b")
            print(f"Loading tokenizer: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            print("✓ Tokenizer loaded successfully")
            return True

        except Exception as e:
            print(f"✗ Failed to load tokenizer: {e}")
            print("  → Will use fallback estimation mode")
            return False

    def analyze_unicode_range(
        self,
        start: int,
        end: int,
        max_tokens: int = 5
    ) -> Dict[int, int]:
        """
        Analyze a range of Unicode code points to determine token counts.

        Args:
            start: Start code point (inclusive)
            end: End code point (exclusive)
            max_tokens: Maximum token count to record (ignore if higher)

        Returns:
            Dict mapping code point → token count
        """
        results = {}

        if self.tokenizer is None:
            # Fallback: estimate based on Unicode block
            return self._estimate_token_counts(start, end)

        for codepoint in tqdm(range(start, end), desc=f"Analyzing U+{start:04X}–U+{end:04X}"):
            try:
                char = chr(codepoint)
                tokens = self.tokenizer.encode(char, add_special_tokens=False)
                token_count = len(tokens)

                if token_count <= max_tokens:
                    results[codepoint] = token_count
                    self.token_categories[token_count].add(codepoint)

            except (ValueError, UnicodeEncodeError):
                # Invalid or unassigned code point
                continue

        return results

    def _estimate_token_counts(self, start: int, end: int) -> Dict[int, int]:
        """
        Fallback estimation when tokenizer unavailable.

        Based on general Unicode tokenization patterns:
        - ASCII: 1 token
        - Latin Extended, Common symbols: 1-2 tokens
        - CJK, Emoji: 2-3 tokens
        - Rare scripts: 3+ tokens
        """
        results = {}

        for codepoint in range(start, end):
            try:
                char = chr(codepoint)

                # Estimate based on Unicode block
                if codepoint < 0x80:  # ASCII
                    token_count = 1
                elif codepoint < 0x300:  # Latin Extended
                    token_count = 1
                elif codepoint < 0x370:  # Combining diacritics
                    token_count = 2
                elif codepoint < 0x500:  # Greek, Cyrillic
                    token_count = 1
                elif codepoint < 0x2000:  # Extended Latin, symbols
                    token_count = 2
                elif codepoint < 0x3000:  # Punctuation, math
                    token_count = 2
                elif codepoint < 0xA000:  # CJK
                    token_count = 2
                elif codepoint < 0x10000:  # Hangul, symbols
                    token_count = 2
                else:  # Higher planes (emoji, rare scripts)
                    token_count = 3

                results[codepoint] = token_count
                self.token_categories[token_count].add(codepoint)

            except ValueError:
                continue

        return results

    def analyze_common_blocks(self) -> Dict[int, int]:
        """
        Analyze commonly-used Unicode blocks for token counts.

        Returns:
            Complete mapping of analyzed code points → token counts
        """
        print("\n=== Analyzing Unicode Blocks for Token Counts ===\n")

        # Priority blocks (most likely to be 1-2 tokens)
        blocks = [
            (0x0000, 0x0080, "Basic Latin (ASCII)"),
            (0x0080, 0x0100, "Latin-1 Supplement"),
            (0x0100, 0x0180, "Latin Extended-A"),
            (0x0180, 0x0250, "Latin Extended-B"),
            (0x0250, 0x02B0, "IPA Extensions"),
            (0x0370, 0x0400, "Greek and Coptic"),
            (0x0400, 0x0500, "Cyrillic"),
            (0x0530, 0x0590, "Armenian"),
            (0x0590, 0x0600, "Hebrew"),
            (0x0600, 0x0700, "Arabic"),
            (0x0900, 0x0980, "Devanagari"),
            (0x0E00, 0x0E80, "Thai"),
            (0x1100, 0x1200, "Hangul Jamo"),
            (0x2000, 0x2070, "General Punctuation"),
            (0x2070, 0x20D0, "Superscripts and Subscripts"),
            (0x2100, 0x2150, "Letterlike Symbols"),
            (0x2190, 0x2200, "Arrows"),
            (0x2200, 0x2300, "Mathematical Operators"),
            (0x2600, 0x2700, "Miscellaneous Symbols"),
            (0x3000, 0x3040, "CJK Symbols and Punctuation"),
            (0x3040, 0x30A0, "Hiragana"),
            (0x30A0, 0x3100, "Katakana"),
            (0x4E00, 0x5000, "CJK Unified Ideographs (sample)"),
            (0xAC00, 0xAD00, "Hangul Syllables (sample)"),
            (0x1F300, 0x1F600, "Miscellaneous Symbols and Pictographs"),
            (0x1F600, 0x1F650, "Emoticons"),
        ]

        for start, end, name in blocks:
            print(f"Analyzing: {name}")
            block_results = self.analyze_unicode_range(start, end)
            self.unicode_token_map.update(block_results)

        print(f"\n✓ Analyzed {len(self.unicode_token_map)} Unicode characters")
        return self.unicode_token_map

    def get_single_token_chars(self) -> List[int]:
        """Get all code points that tokenize to exactly 1 token."""
        return sorted(list(self.token_categories[1]))

    def get_double_token_chars(self) -> List[int]:
        """Get all code points that tokenize to exactly 2 tokens."""
        return sorted(list(self.token_categories[2]))

    def get_statistics(self) -> Dict:
        """Get statistics about token distribution."""
        stats = {
            "total_analyzed": len(self.unicode_token_map),
            "by_token_count": {},
            "single_token_count": len(self.token_categories[1]),
            "double_token_count": len(self.token_categories[2]),
            "tokenizer": self.tokenizer_name
        }

        for token_count, codepoints in sorted(self.token_categories.items()):
            stats["by_token_count"][token_count] = len(codepoints)

        return stats

    def save_mapping(self, filepath: str):
        """Save Unicode→token mapping to JSON file."""
        data = {
            "tokenizer": self.tokenizer_name,
            "statistics": self.get_statistics(),
            "mapping": {str(cp): tc for cp, tc in self.unicode_token_map.items()},
            "single_token_chars": self.get_single_token_chars(),
            "double_token_chars": self.get_double_token_chars()
        }

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"\n✓ Saved mapping to: {filepath}")

    def load_mapping(self, filepath: str) -> bool:
        """Load previously saved Unicode→token mapping."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            self.tokenizer_name = data["tokenizer"]
            self.unicode_token_map = {int(cp): tc for cp, tc in data["mapping"].items()}

            # Rebuild categories
            self.token_categories.clear()
            for cp, tc in self.unicode_token_map.items():
                self.token_categories[tc].add(cp)

            print(f"✓ Loaded mapping from: {filepath}")
            print(f"  → {len(self.unicode_token_map)} characters analyzed")
            return True

        except Exception as e:
            print(f"✗ Failed to load mapping: {e}")
            return False


def main():
    """Test the tokenizer analyzer."""
    analyzer = TokenizerAnalyzer("gemini-1.5")

    # Try to load tokenizer
    analyzer.load_tokenizer()

    # Analyze common Unicode blocks
    analyzer.analyze_common_blocks()

    # Print statistics
    stats = analyzer.get_statistics()
    print("\n=== Token Count Statistics ===")
    print(f"Total characters analyzed: {stats['total_analyzed']}")
    print(f"Single-token characters: {stats['single_token_count']}")
    print(f"Double-token characters: {stats['double_token_count']}")
    print("\nBreakdown by token count:")
    for tc, count in sorted(stats['by_token_count'].items()):
        print(f"  {tc} tokens: {count} characters")

    # Save mapping
    analyzer.save_mapping("data/unicode_token_mapping.json")

    # Show sample single-token characters
    single_tokens = analyzer.get_single_token_chars()
    if single_tokens:
        print(f"\nSample single-token characters (first 50):")
        for cp in single_tokens[:50]:
            print(f"  U+{cp:04X} '{chr(cp)}' → 1 token")


if __name__ == "__main__":
    main()
