"""
Word Frequency Ranker - Ranks top 100K English words by frequency

Uses multiple corpora to determine the most frequently used English words.
Combines NLTK's Brown corpus, word frequency lists, and other sources.
"""

import json
from typing import Dict, List, Tuple, Set
from pathlib import Path
from collections import Counter
from dataclasses import dataclass
import re


@dataclass
class WordFrequency:
    """Represents a word with its frequency information."""
    word: str
    frequency: float
    rank: int
    sources: List[str]
    pos_tags: Set[str] = None  # Part-of-speech tags


class WordFrequencyRanker:
    """
    Ranks English words by frequency across multiple corpora.

    Combines frequency data from:
    - NLTK Brown corpus
    - Google Web Trillion Word Corpus (if available)
    - Word frequency lists
    """

    def __init__(self):
        self.word_frequencies: Dict[str, float] = {}
        self.ranked_words: List[WordFrequency] = []
        self.sources_used: List[str] = []

    def load_nltk_brown_corpus(self) -> Dict[str, float]:
        """Load word frequencies from NLTK's Brown corpus."""
        try:
            import nltk
            from nltk.corpus import brown

            # Download if needed
            try:
                brown.words()
            except LookupError:
                print("Downloading NLTK Brown corpus...")
                nltk.download('brown', quiet=True)
                nltk.download('universal_tagset', quiet=True)

            print("Loading Brown corpus...")
            words = [word.lower() for word in brown.words() if word.isalpha()]
            frequencies = Counter(words)

            # Normalize to relative frequencies
            total = sum(frequencies.values())
            normalized = {word: count / total for word, count in frequencies.items()}

            self.sources_used.append("nltk_brown")
            print(f"✓ Loaded {len(normalized)} words from Brown corpus")
            return normalized

        except Exception as e:
            print(f"✗ Failed to load Brown corpus: {e}")
            return {}

    def load_google_ngrams(self, filepath: str = None) -> Dict[str, float]:
        """
        Load word frequencies from Google Ngrams data.

        Args:
            filepath: Path to Google Ngrams frequency file (optional)

        Note: Google Ngrams data is large. This is a placeholder for
        future integration if user provides the data.
        """
        if filepath and Path(filepath).exists():
            try:
                print(f"Loading Google Ngrams from {filepath}...")
                frequencies = {}
                # Implementation would parse Google Ngrams format
                # Format: word \t year \t frequency
                self.sources_used.append("google_ngrams")
                return frequencies
            except Exception as e:
                print(f"✗ Failed to load Google Ngrams: {e}")
        return {}

    def load_wordfreq_library(self) -> Dict[str, float]:
        """
        Load frequencies from wordfreq library if available.

        wordfreq provides frequency data from multiple sources including
        OpenSubtitles, Wikipedia, Twitter, etc.
        """
        try:
            from wordfreq import word_frequency

            print("Loading frequencies from wordfreq library...")
            # Get top 100K words
            # wordfreq uses Zipf scale (log10 of frequency per billion words)
            frequencies = {}

            # Sample common English words to build frequency list
            # In practice, we'd iterate through a comprehensive word list
            # For now, use Brown corpus as base and enrich with wordfreq
            test_words = set(self.word_frequencies.keys()) if self.word_frequencies else set()

            # Add common words if we don't have a base yet
            if not test_words:
                common_words_file = Path(__file__).parent.parent / "data" / "common_words.txt"
                if common_words_file.exists():
                    with open(common_words_file, 'r', encoding='utf-8') as f:
                        test_words = {line.strip().lower() for line in f if line.strip()}

            for word in test_words:
                freq = word_frequency(word, 'en', wordlist='best')
                if freq > 0:
                    frequencies[word] = freq

            self.sources_used.append("wordfreq")
            print(f"✓ Loaded {len(frequencies)} words from wordfreq")
            return frequencies

        except ImportError:
            print("✗ wordfreq library not available (optional)")
            return {}
        except Exception as e:
            print(f"✗ Failed to load wordfreq: {e}")
            return {}

    def merge_frequencies(self, *frequency_dicts: Dict[str, float]) -> Dict[str, float]:
        """
        Merge multiple frequency dictionaries with weighted averaging.

        Args:
            frequency_dicts: Variable number of frequency dictionaries

        Returns:
            Merged frequency dictionary
        """
        merged = {}
        all_words = set()

        for freq_dict in frequency_dicts:
            all_words.update(freq_dict.keys())

        for word in all_words:
            # Average frequencies across sources where word appears
            freqs = [fd.get(word, 0) for fd in frequency_dicts if word in fd]
            if freqs:
                merged[word] = sum(freqs) / len(freqs)

        return merged

    def rank_words(self, top_n: int = 100000) -> List[WordFrequency]:
        """
        Rank words by frequency.

        Args:
            top_n: Number of top words to return

        Returns:
            List of WordFrequency objects, sorted by rank
        """
        # Sort by frequency (descending)
        sorted_words = sorted(
            self.word_frequencies.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n]

        # Create WordFrequency objects
        ranked = []
        for rank, (word, freq) in enumerate(sorted_words, start=1):
            wf = WordFrequency(
                word=word,
                frequency=freq,
                rank=rank,
                sources=self.sources_used.copy()
            )
            ranked.append(wf)

        self.ranked_words = ranked
        return ranked

    def build_frequency_database(self, top_n: int = 100000) -> List[WordFrequency]:
        """
        Build complete frequency database from all available sources.

        Args:
            top_n: Number of top words to include

        Returns:
            Ranked list of words
        """
        print("\n=== Building Word Frequency Database ===\n")

        # Load from all available sources
        brown_freq = self.load_nltk_brown_corpus()
        wordfreq_freq = self.load_wordfreq_library()
        # google_freq = self.load_google_ngrams()  # Optional

        # Merge frequencies
        frequency_sources = [f for f in [brown_freq, wordfreq_freq] if f]
        if frequency_sources:
            self.word_frequencies = self.merge_frequencies(*frequency_sources)
        else:
            print("✗ No frequency sources available!")
            return []

        # Rank words
        ranked = self.rank_words(top_n)

        print(f"\n✓ Built frequency database with {len(ranked)} words")
        print(f"  Sources used: {', '.join(self.sources_used)}")

        return ranked

    def save_frequency_database(self, filepath: str):
        """Save ranked word frequencies to JSON file."""
        data = {
            "metadata": {
                "total_words": len(self.ranked_words),
                "sources": self.sources_used
            },
            "words": [
                {
                    "rank": wf.rank,
                    "word": wf.word,
                    "frequency": wf.frequency
                }
                for wf in self.ranked_words
            ]
        }

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"✓ Saved frequency database to: {filepath}")

    def load_frequency_database(self, filepath: str) -> bool:
        """Load previously saved frequency database."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            self.sources_used = data["metadata"]["sources"]
            self.ranked_words = [
                WordFrequency(
                    word=item["word"],
                    frequency=item["frequency"],
                    rank=item["rank"],
                    sources=self.sources_used
                )
                for item in data["words"]
            ]

            self.word_frequencies = {
                wf.word: wf.frequency for wf in self.ranked_words
            }

            print(f"✓ Loaded {len(self.ranked_words)} words from {filepath}")
            return True

        except Exception as e:
            print(f"✗ Failed to load frequency database: {e}")
            return False

    def get_top_words(self, n: int) -> List[str]:
        """Get list of top N words by frequency."""
        return [wf.word for wf in self.ranked_words[:n]]

    def get_word_rank(self, word: str) -> int:
        """Get rank of a specific word (0 if not found)."""
        word = word.lower()
        for wf in self.ranked_words:
            if wf.word == word:
                return wf.rank
        return 0


def main():
    """Test the word frequency ranker."""
    ranker = WordFrequencyRanker()

    # Build database
    ranked = ranker.build_frequency_database(top_n=100000)

    # Print statistics
    if ranked:
        print("\n=== Word Frequency Statistics ===")
        print(f"Total words ranked: {len(ranked)}")
        print(f"\nTop 20 most frequent words:")
        for wf in ranked[:20]:
            print(f"  {wf.rank:5d}. {wf.word:15s} (freq: {wf.frequency:.6f})")

        # Save database
        ranker.save_frequency_database("data/word_frequencies.json")

        # Test lookup
        test_words = ["the", "hello", "world", "python", "artificial", "intelligence"]
        print("\n=== Word Rank Lookups ===")
        for word in test_words:
            rank = ranker.get_word_rank(word)
            if rank > 0:
                print(f"  '{word}': rank {rank}")
            else:
                print(f"  '{word}': not in top 100K")


if __name__ == "__main__":
    main()
