#!/usr/bin/env python3
"""
Unicompression Demo - Demonstrates Unicode-based text compression

Shows how to:
1. Load compression mappings
2. Compress text
3. Decompress text
4. Analyze compression statistics
5. Human-readable output
"""

import sys
from pathlib import Path

# Add core modules to path
sys.path.insert(0, str(Path(__file__).parent))

from core.compression_engine import UnicodeCompressor, CompressionMode


def demo_basic_compression():
    """Demonstrate basic compression and decompression."""
    print("=" * 70)
    print("DEMO 1: Basic Compression and Decompression")
    print("=" * 70)

    # Check if compression pack exists
    mapping_file = "data/compression_mappings.json"
    if not Path(mapping_file).exists():
        print(f"\n✗ Compression pack not found: {mapping_file}")
        print("  → Run: python build_compression_pack.py --include-wordnet")
        return

    # Load compressor
    print(f"\nLoading compression pack from {mapping_file}...")
    compressor = UnicodeCompressor(mapping_file)

    # Test texts
    test_texts = [
        "Hello world! This is a test of the compression system.",
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence and machine learning are transforming technology.",
        "Python is a popular programming language for data science and AI.",
    ]

    for i, text in enumerate(test_texts, 1):
        print(f"\n{'─' * 70}")
        print(f"Test {i}:")
        print(f"{'─' * 70}")
        print(f"Original ({len(text)} chars):")
        print(f"  {text}")

        # Compress
        result = compressor.compress(text)
        print(f"\nCompressed ({len(result.compressed_text)} chars):")
        print(f"  {result.compressed_text}")

        # Decompress
        decompressed = compressor.decompress(result.compressed_text)
        print(f"\nDecompressed ({len(decompressed)} chars):")
        print(f"  {decompressed}")

        # Statistics
        print(f"\nStatistics:")
        print(f"  Words compressed: {result.words_compressed}/{result.words_total}")
        print(f"  Compression ratio: {result.compression_ratio:.2%}")
        print(f"  Token savings: ~{result.estimated_token_savings:.1f} tokens")
        print(f"  Match: {'✓ PASS' if decompressed.lower() == text.lower() else '✗ FAIL'}")


def demo_human_readable():
    """Demonstrate human-readable output mode."""
    print("\n\n")
    print("=" * 70)
    print("DEMO 2: Human-Readable Output")
    print("=" * 70)

    mapping_file = "data/compression_mappings.json"
    if not Path(mapping_file).exists():
        print(f"\n✗ Compression pack not found: {mapping_file}")
        return

    compressor = UnicodeCompressor(mapping_file)

    text = "Machine learning models process data to make predictions and decisions."

    print(f"\nOriginal text:")
    print(f"  {text}")

    compressed, explanation = compressor.compress_with_human_readable(text, show_mappings=True)

    print(f"\nCompressed text:")
    print(f"  {compressed}")

    print(f"\n{explanation}")


def demo_coverage_analysis():
    """Demonstrate coverage analysis."""
    print("\n\n")
    print("=" * 70)
    print("DEMO 3: Coverage Analysis")
    print("=" * 70)

    mapping_file = "data/compression_mappings.json"
    if not Path(mapping_file).exists():
        print(f"\n✗ Compression pack not found: {mapping_file}")
        return

    compressor = UnicodeCompressor(mapping_file)

    # Analyze different types of text
    texts = {
        "Simple": "The cat sat on the mat.",
        "Technical": "Neural networks use backpropagation to optimize parameters.",
        "Mixed": "Python's scikit-learn library provides tools for machine learning.",
    }

    for text_type, text in texts.items():
        print(f"\n{text_type} text:")
        print(f"  {text}")

        stats = compressor.get_coverage_stats(text)

        print(f"  Coverage: {stats['coverage_percent']:.1f}% "
              f"({stats['compressible_words']}/{stats['total_words']} words)")
        print(f"  Unique words: {stats['unique_words']}")


def demo_batch_compression():
    """Demonstrate batch compression."""
    print("\n\n")
    print("=" * 70)
    print("DEMO 4: Batch Compression")
    print("=" * 70)

    mapping_file = "data/compression_mappings.json"
    if not Path(mapping_file).exists():
        print(f"\n✗ Compression pack not found: {mapping_file}")
        return

    compressor = UnicodeCompressor(mapping_file)

    texts = [
        "First sentence to compress.",
        "Second sentence with different words.",
        "Third sentence testing the system.",
    ]

    print("\nCompressing batch of texts...")
    results = compressor.batch_compress(texts)

    total_words = sum(r.words_total for r in results)
    total_compressed = sum(r.words_compressed for r in results)
    avg_ratio = sum(r.compression_ratio for r in results) / len(results)

    print(f"\nBatch statistics:")
    print(f"  Texts processed: {len(texts)}")
    print(f"  Total words: {total_words}")
    print(f"  Words compressed: {total_compressed} ({total_compressed/total_words*100:.1f}%)")
    print(f"  Average compression ratio: {avg_ratio:.2%}")


def demo_integration_with_gremlin():
    """Demonstrate integration with GREMLIN."""
    print("\n\n")
    print("=" * 70)
    print("DEMO 5: Integration with GREMLIN")
    print("=" * 70)

    mapping_file = "data/compression_mappings.json"
    if not Path(mapping_file).exists():
        print(f"\n✗ Compression pack not found: {mapping_file}")
        return

    gremlin_path = Path(__file__).parent.parent / "GREMLIN"
    if not gremlin_path.exists():
        print("\n✗ GREMLIN not found (optional demo)")
        print("  → This demo requires GREMLIN to be installed alongside Unicompression")
        return

    print("\n✓ GREMLIN detected")
    print("  → Unicompression can be used to compress GREMLIN's synthetic languages")
    print("  → This provides double compression: security + token efficiency")

    compressor = UnicodeCompressor(mapping_file)

    # Simulate GREMLIN synthetic text
    synthetic_text = "checking_in with authentication verify transmit from server"

    print(f"\nExample GREMLIN-like text:")
    print(f"  {synthetic_text}")

    result = compressor.compress(synthetic_text)
    print(f"\nUnicompressed:")
    print(f"  {result.compressed_text}")
    print(f"  Token savings: ~{result.estimated_token_savings:.1f} tokens")


def main():
    """Run all demos."""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 20 + "UNICOMPRESSION DEMO" + " " * 29 + "║")
    print("║" + " " * 15 + "Unicode Token Compression System" + " " * 20 + "║")
    print("╚" + "═" * 68 + "╝")

    try:
        demo_basic_compression()
        demo_human_readable()
        demo_coverage_analysis()
        demo_batch_compression()
        demo_integration_with_gremlin()

        print("\n\n")
        print("=" * 70)
        print("All demos completed!")
        print("=" * 70)
        print("\nNext steps:")
        print("  1. Integrate with your application")
        print("  2. Test with real-world text")
        print("  3. Measure token savings in production")
        print("  4. Combine with GREMLIN for secure+efficient communication")
        print()

    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\n\n✗ Error during demo: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
