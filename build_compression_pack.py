#!/usr/bin/env python3
"""
Build Compression Pack - Complete pipeline to build Unicode compression mappings

This script orchestrates the entire compression pack creation process:
1. Analyze Gemini tokenizer for Unicode token counts
2. Extract and rank word frequencies
3. Extract WordNet concepts
4. Create optimal word→Unicode mappings
5. Save compression pack for use
"""

import sys
from pathlib import Path
import argparse

# Add core modules to path
sys.path.insert(0, str(Path(__file__).parent))

from core.tokenizer_analyzer import TokenizerAnalyzer
from core.word_frequency import WordFrequencyRanker
from core.wordnet_integration import WordNetConceptExtractor
from core.unicode_mapper import UnicodeMapper


def main():
    parser = argparse.ArgumentParser(
        description="Build Unicode compression pack for Gemini tokenizer"
    )
    parser.add_argument(
        '--tokenizer',
        default='gemini-1.5',
        help='Target tokenizer (default: gemini-1.5)'
    )
    parser.add_argument(
        '--max-words',
        type=int,
        default=100000,
        help='Maximum number of words to include (default: 100000)'
    )
    parser.add_argument(
        '--include-wordnet',
        action='store_true',
        help='Include WordNet concepts (adds ~117K concepts)'
    )
    parser.add_argument(
        '--wordnet-top-n',
        type=int,
        default=10000,
        help='Number of top WordNet concepts to include (default: 10000)'
    )
    parser.add_argument(
        '--skip-tokenizer-analysis',
        action='store_true',
        help='Skip tokenizer analysis (use existing data)'
    )
    parser.add_argument(
        '--output-dir',
        default='data',
        help='Output directory for data files (default: data)'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Unicode Compression Pack Builder")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Tokenizer: {args.tokenizer}")
    print(f"  Max words: {args.max_words}")
    print(f"  Include WordNet: {args.include_wordnet}")
    if args.include_wordnet:
        print(f"  WordNet concepts: {args.wordnet_top_n}")
    print(f"  Output directory: {args.output_dir}")
    print()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Analyze tokenizer
    tokenizer_data_file = output_dir / "unicode_token_mapping.json"

    if not args.skip_tokenizer_analysis or not tokenizer_data_file.exists():
        print("\n" + "=" * 60)
        print("STEP 1: Analyzing Tokenizer")
        print("=" * 60)

        analyzer = TokenizerAnalyzer(args.tokenizer)
        analyzer.load_tokenizer()
        analyzer.analyze_common_blocks()

        stats = analyzer.get_statistics()
        print(f"\nTokenizer Analysis Results:")
        print(f"  Total characters analyzed: {stats['total_analyzed']}")
        print(f"  Single-token characters: {stats['single_token_count']}")
        print(f"  Double-token characters: {stats['double_token_count']}")

        analyzer.save_mapping(str(tokenizer_data_file))
    else:
        print(f"\n✓ Using existing tokenizer data: {tokenizer_data_file}")

    # Step 2: Build word frequency database
    print("\n" + "=" * 60)
    print("STEP 2: Building Word Frequency Database")
    print("=" * 60)

    word_freq_file = output_dir / "word_frequencies.json"

    if not word_freq_file.exists():
        ranker = WordFrequencyRanker()
        ranker.build_frequency_database(top_n=args.max_words)
        ranker.save_frequency_database(str(word_freq_file))
    else:
        print(f"✓ Using existing word frequency data: {word_freq_file}")
        ranker = WordFrequencyRanker()
        ranker.load_frequency_database(str(word_freq_file))

    # Get ranked words
    top_words = ranker.get_top_words(args.max_words)
    word_frequencies = {wf.word: wf.frequency for wf in ranker.ranked_words}
    word_ranks = {wf.word: wf.rank for wf in ranker.ranked_words}

    print(f"\n✓ Loaded {len(top_words)} words")

    # Step 3: Extract WordNet concepts (optional)
    if args.include_wordnet:
        print("\n" + "=" * 60)
        print("STEP 3: Extracting WordNet Concepts")
        print("=" * 60)

        wordnet_file = output_dir / f"wordnet_concepts_top{args.wordnet_top_n}.json"

        if not wordnet_file.exists():
            extractor = WordNetConceptExtractor()
            if extractor.load_wordnet():
                extractor.extract_all_concepts()
                extractor.save_concepts(str(wordnet_file), top_n=args.wordnet_top_n)
            else:
                print("✗ Failed to load WordNet, skipping concept extraction")
                args.include_wordnet = False
        else:
            print(f"✓ Using existing WordNet data: {wordnet_file}")
            extractor = WordNetConceptExtractor()
            extractor.load_concepts(str(wordnet_file))

        if args.include_wordnet:
            # Add WordNet concepts to word list
            # Use primary lemma from each concept
            for concept in extractor.concepts[:args.wordnet_top_n]:
                if concept.lemmas:
                    primary_lemma = concept.lemmas[0]
                    # Only add if not already in top words
                    if primary_lemma not in word_frequencies:
                        top_words.append(primary_lemma)
                        # Assign frequency based on concept rank
                        word_frequencies[primary_lemma] = concept.frequency_score
                        word_ranks[primary_lemma] = len(top_words)

            print(f"\n✓ Total words + concepts: {len(top_words)}")

    # Step 4: Create optimal mappings
    print("\n" + "=" * 60)
    print("STEP 4: Creating Optimal Word→Unicode Mappings")
    print("=" * 60)

    mapper = UnicodeMapper()
    mapper.load_unicode_token_data(str(tokenizer_data_file))

    mappings = mapper.create_mappings(top_words, word_frequencies, word_ranks)

    # Print statistics
    stats = mapper.get_compression_statistics()
    print(f"\n=== Compression Pack Statistics ===")
    print(f"Total mappings: {stats['total_mappings']}")
    print(f"Single-token mappings: {stats['single_token_mappings']}")
    print(f"Double-token mappings: {stats['double_token_mappings']}")
    print(f"Average tokens per word: {stats['average_tokens_per_word']:.2f}")
    print(f"Estimated token savings: {stats['estimated_token_savings_percent']:.1f}%")
    print(f"\nCoverage:")
    print(f"  Top 1K words: {stats['coverage']['top_1k']}")
    print(f"  Top 10K words: {stats['coverage']['top_10k']}")
    print(f"  Top 100K words: {stats['coverage']['top_100k']}")

    # Step 5: Save compression pack
    print("\n" + "=" * 60)
    print("STEP 5: Saving Compression Pack")
    print("=" * 60)

    compression_file = output_dir / "compression_mappings.json"
    mapper.save_mappings(str(compression_file))

    # Final summary
    print("\n" + "=" * 60)
    print("✓ Compression Pack Built Successfully!")
    print("=" * 60)
    print(f"\nOutput files:")
    print(f"  Tokenizer data: {tokenizer_data_file}")
    print(f"  Word frequencies: {word_freq_file}")
    if args.include_wordnet:
        print(f"  WordNet concepts: {wordnet_file}")
    print(f"  Compression mappings: {compression_file}")
    print(f"  Lookup tables: {compression_file.with_name('compression_mappings_lookup.json')}")

    print("\nUsage:")
    print("  from core.compression_engine import UnicodeCompressor")
    print(f"  compressor = UnicodeCompressor('{compression_file}')")
    print("  compressed = compressor.compress('Your text here')")
    print()


if __name__ == "__main__":
    main()
