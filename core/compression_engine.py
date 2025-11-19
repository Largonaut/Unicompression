"""
Compression Engine - Main text compression and decompression

Handles:
1. Text tokenization and word normalization
2. Word→Unicode compression
3. Unicode→word decompression
4. Human-readable I/O modes
5. Fallback for unknown words
"""

import json
import re
from typing import Dict, List, Tuple, Optional, Set
from pathlib import Path
from dataclasses import dataclass
from enum import Enum


class CompressionMode(Enum):
    """Compression modes."""
    AGGRESSIVE = "aggressive"  # Replace all known words
    CONSERVATIVE = "conservative"  # Only replace high-frequency words
    HYBRID = "hybrid"  # Mix compressed and original for readability


@dataclass
class CompressionResult:
    """Result of a compression operation."""
    original_text: str
    compressed_text: str
    compression_ratio: float
    words_compressed: int
    words_total: int
    estimated_token_savings: float


class UnicodeCompressor:
    """
    Main compression engine for Unicode-based text compression.

    Provides:
    - Text compression using word→Unicode mappings
    - Text decompression using Unicode→word mappings
    - Human-readable output modes
    - Statistics and analytics
    """

    def __init__(self, mapping_file: str = None):
        """
        Initialize compressor.

        Args:
            mapping_file: Path to word→Unicode mapping JSON file
        """
        self.word_to_unicode: Dict[str, str] = {}
        self.unicode_to_word: Dict[str, str] = {}
        self.mapping_file = mapping_file

        if mapping_file:
            self.load_mappings(mapping_file)

    def load_mappings(self, filepath: str) -> bool:
        """Load word→Unicode mappings."""
        try:
            # Try to load compact lookup file first
            lookup_file = filepath.replace('.json', '_lookup.json')
            if Path(lookup_file).exists():
                with open(lookup_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.word_to_unicode = data["word_to_unicode"]
                    self.unicode_to_word = data["unicode_to_word"]
                print(f"✓ Loaded {len(self.word_to_unicode)} mappings from {lookup_file}")
                return True

            # Fall back to full mapping file
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            for item in data["mappings"]:
                word = item["word"]
                unicode_char = item["unicode_char"]
                self.word_to_unicode[word] = unicode_char
                self.unicode_to_word[unicode_char] = word

            print(f"✓ Loaded {len(self.word_to_unicode)} mappings from {filepath}")
            return True

        except Exception as e:
            print(f"✗ Failed to load mappings: {e}")
            return False

    def tokenize_text(self, text: str) -> List[Tuple[str, bool]]:
        """
        Tokenize text into words and non-word segments.

        Returns:
            List of (segment, is_word) tuples
        """
        # Pattern: word boundaries with punctuation awareness
        # Captures words and preserves spaces/punctuation
        pattern = r'\b([a-zA-Z]+(?:\'[a-zA-Z]+)?)\b|(\s+|[^\w\s]+)'

        tokens = []
        for match in re.finditer(pattern, text):
            word_group = match.group(1)
            non_word_group = match.group(2)

            if word_group:
                tokens.append((word_group, True))
            elif non_word_group:
                tokens.append((non_word_group, False))

        return tokens

    def compress(
        self,
        text: str,
        mode: CompressionMode = CompressionMode.AGGRESSIVE,
        preserve_case: bool = False
    ) -> CompressionResult:
        """
        Compress text using word→Unicode mappings.

        Args:
            text: Input text to compress
            mode: Compression mode
            preserve_case: Preserve original case (experimental)

        Returns:
            CompressionResult with compressed text and statistics
        """
        if not self.word_to_unicode:
            raise ValueError("No mappings loaded! Call load_mappings() first.")

        tokens = self.tokenize_text(text)
        compressed_segments = []
        words_compressed = 0
        words_total = 0

        for segment, is_word in tokens:
            if is_word:
                words_total += 1
                word_lower = segment.lower()

                # Try to compress
                if word_lower in self.word_to_unicode:
                    compressed_char = self.word_to_unicode[word_lower]
                    compressed_segments.append(compressed_char)
                    words_compressed += 1
                else:
                    # Word not in mapping, keep original
                    compressed_segments.append(segment)
            else:
                # Preserve spaces, punctuation, etc.
                compressed_segments.append(segment)

        compressed_text = ''.join(compressed_segments)

        # Calculate compression ratio
        original_bytes = len(text.encode('utf-8'))
        compressed_bytes = len(compressed_text.encode('utf-8'))
        compression_ratio = compressed_bytes / original_bytes if original_bytes > 0 else 1.0

        # Estimate token savings
        # Assume average word is ~1.5 tokens before, ~1 token after for compressed words
        estimated_token_savings = words_compressed * 0.5  # Conservative estimate

        return CompressionResult(
            original_text=text,
            compressed_text=compressed_text,
            compression_ratio=compression_ratio,
            words_compressed=words_compressed,
            words_total=words_total,
            estimated_token_savings=estimated_token_savings
        )

    def decompress(self, compressed_text: str) -> str:
        """
        Decompress Unicode-compressed text back to original.

        Args:
            compressed_text: Text with Unicode character substitutions

        Returns:
            Decompressed text
        """
        if not self.unicode_to_word:
            raise ValueError("No mappings loaded! Call load_mappings() first.")

        result = []

        for char in compressed_text:
            if char in self.unicode_to_word:
                # Decompress this Unicode char to its word
                word = self.unicode_to_word[char]
                result.append(word)
            else:
                # Not a compressed char, keep as-is
                result.append(char)

        return ''.join(result)

    def compress_with_human_readable(
        self,
        text: str,
        show_mappings: bool = True
    ) -> Tuple[str, str]:
        """
        Compress text and generate human-readable representation.

        Args:
            text: Input text
            show_mappings: Include word→Unicode mappings in output

        Returns:
            Tuple of (compressed_text, human_readable_explanation)
        """
        result = self.compress(text)

        explanation_lines = [
            "=== Compression Result ===",
            f"Original length: {len(result.original_text)} chars",
            f"Compressed length: {len(result.compressed_text)} chars",
            f"Compression ratio: {result.compression_ratio:.2%}",
            f"Words compressed: {result.words_compressed}/{result.words_total}",
            f"Estimated token savings: ~{result.estimated_token_savings:.1f} tokens",
            ""
        ]

        if show_mappings:
            # Show which words were compressed
            tokens = self.tokenize_text(text)
            mappings_used = []

            for segment, is_word in tokens:
                if is_word:
                    word_lower = segment.lower()
                    if word_lower in self.word_to_unicode:
                        unicode_char = self.word_to_unicode[word_lower]
                        mappings_used.append(f"  {segment} → {unicode_char} (U+{ord(unicode_char):04X})")

            if mappings_used:
                explanation_lines.append("Mappings used:")
                # Show unique mappings
                unique_mappings = sorted(set(mappings_used))[:20]  # Limit to 20
                explanation_lines.extend(unique_mappings)
                if len(set(mappings_used)) > 20:
                    explanation_lines.append(f"  ... and {len(set(mappings_used)) - 20} more")

        explanation = '\n'.join(explanation_lines)

        return result.compressed_text, explanation

    def batch_compress(self, texts: List[str]) -> List[CompressionResult]:
        """Compress multiple texts."""
        return [self.compress(text) for text in texts]

    def get_coverage_stats(self, text: str) -> Dict:
        """
        Analyze how much of the text can be compressed.

        Args:
            text: Input text to analyze

        Returns:
            Dictionary with coverage statistics
        """
        tokens = self.tokenize_text(text)
        total_words = 0
        compressible_words = 0
        word_frequencies = {}

        for segment, is_word in tokens:
            if is_word:
                total_words += 1
                word_lower = segment.lower()
                word_frequencies[word_lower] = word_frequencies.get(word_lower, 0) + 1

                if word_lower in self.word_to_unicode:
                    compressible_words += 1

        coverage_percent = (compressible_words / total_words * 100) if total_words > 0 else 0

        return {
            "total_words": total_words,
            "unique_words": len(word_frequencies),
            "compressible_words": compressible_words,
            "coverage_percent": coverage_percent,
            "most_common_words": sorted(
                word_frequencies.items(),
                key=lambda x: x[1],
                reverse=True
            )[:20]
        }


def main():
    """Test compression engine."""
    print("=== Unicode Compression Engine Test ===\n")

    # Check if mappings exist
    mapping_file = "data/compression_mappings.json"
    if not Path(mapping_file).exists():
        print(f"✗ Mappings file not found: {mapping_file}")
        print("  → Run: python build_compression_pack.py first")
        return

    # Load compressor
    compressor = UnicodeCompressor(mapping_file)

    # Test text
    test_texts = [
        "Hello world, this is a test of the compression system.",
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence and machine learning are transforming technology.",
        "Python is a popular programming language for data science."
    ]

    for i, text in enumerate(test_texts, 1):
        print(f"\nTest {i}:")
        print(f"Original: {text}")

        result = compressor.compress(text)
        print(f"Compressed: {result.compressed_text}")
        print(f"Stats: {result.words_compressed}/{result.words_total} words compressed, "
              f"{result.compression_ratio:.2%} size, ~{result.estimated_token_savings:.1f} tokens saved")

        # Test decompression
        decompressed = compressor.decompress(result.compressed_text)
        print(f"Decompressed: {decompressed}")
        print(f"Match: {'✓' if decompressed.lower() == text.lower() else '✗'}")


if __name__ == "__main__":
    main()
