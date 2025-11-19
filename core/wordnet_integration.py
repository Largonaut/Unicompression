"""
WordNet Integration - Extract and rank 117K WordNet concepts

Integrates WordNet's semantic network to add concept-level compression
alongside word-level compression. Uses frequency scoring similar to GREMLIN.
"""

import json
from typing import Dict, List, Tuple, Set, Optional
from pathlib import Path
from dataclasses import dataclass
from collections import Counter


@dataclass
class WordNetConcept:
    """Represents a WordNet synset concept."""
    synset_id: str  # e.g., "hello.n.01"
    lemmas: List[str]  # All words/lemmas for this concept
    definition: str
    pos: str  # Part of speech: n, v, a, r
    frequency_score: float
    rank: int = 0


class WordNetConceptExtractor:
    """
    Extracts and ranks WordNet concepts for compression.

    Similar to GREMLIN's WordNetConceptExtractor but optimized for
    compression use case.
    """

    def __init__(self):
        self.wordnet = None
        self.concepts: List[WordNetConcept] = []
        self.synset_to_concept: Dict[str, WordNetConcept] = {}

    def load_wordnet(self) -> bool:
        """Load WordNet from NLTK."""
        try:
            import nltk
            from nltk.corpus import wordnet as wn
            from nltk.corpus import brown

            # Download if needed
            try:
                wn.synsets('test')
            except LookupError:
                print("Downloading WordNet...")
                nltk.download('wordnet', quiet=True)
                nltk.download('omw-1.4', quiet=True)  # Open Multilingual WordNet

            try:
                brown.words()
            except LookupError:
                print("Downloading Brown corpus for frequency data...")
                nltk.download('brown', quiet=True)

            self.wordnet = wn
            print("✓ WordNet loaded successfully")
            return True

        except Exception as e:
            print(f"✗ Failed to load WordNet: {e}")
            return False

    def get_brown_frequencies(self) -> Counter:
        """Get word frequencies from Brown corpus for scoring."""
        try:
            from nltk.corpus import brown
            words = [word.lower() for word in brown.words() if word.isalpha()]
            return Counter(words)
        except:
            return Counter()

    def calculate_frequency_score(
        self,
        synset,
        brown_freq: Counter,
        total_words: int
    ) -> float:
        """
        Calculate frequency score for a synset.

        Based on GREMLIN's algorithm:
        - Corpus frequency (dominant factor)
        - POS weighting (nouns > verbs > adjectives > adverbs)
        - Depth bonus (shallower = more general = more useful)
        - Lemma count (more synonyms = higher utility)
        """
        # Get all lemmas (word forms) for this synset
        lemmas = [lemma.name().lower().replace('_', ' ') for lemma in synset.lemmas()]

        # Corpus frequency
        corpus_freq = sum(brown_freq.get(lemma, 0) for lemma in lemmas)
        normalized_freq = corpus_freq / total_words if total_words > 0 else 0

        # POS weighting
        pos_weights = {
            'n': 1.2,  # Nouns (most concrete)
            'v': 1.1,  # Verbs (actions)
            'a': 1.0,  # Adjectives
            's': 1.0,  # Adjective satellite
            'r': 0.9   # Adverbs
        }
        pos_weight = pos_weights.get(synset.pos(), 1.0)

        # Depth bonus (shallower = more general = more useful)
        try:
            min_depth = min(synset.min_depth(), 10)  # Cap at 10
            depth_bonus = 1.0 + (0.05 * (10 - min_depth))
        except:
            depth_bonus = 1.0

        # Lemma count bonus (more synonyms = more useful)
        lemma_bonus = 1.0 + (0.02 * len(lemmas))

        # Combined score
        score = normalized_freq * pos_weight * depth_bonus * lemma_bonus

        return score

    def extract_all_concepts(self) -> List[WordNetConcept]:
        """
        Extract all WordNet synsets as concepts.

        Returns:
            List of all WordNet concepts (~117K synsets)
        """
        if not self.wordnet:
            print("✗ WordNet not loaded!")
            return []

        print("\n=== Extracting WordNet Concepts ===\n")

        # Get frequency data
        brown_freq = self.get_brown_frequencies()
        total_words = sum(brown_freq.values())

        # Extract all synsets
        all_synsets = list(self.wordnet.all_synsets())
        print(f"Found {len(all_synsets)} total synsets")

        concepts = []
        for synset in all_synsets:
            # Get lemmas
            lemmas = [lemma.name().lower().replace('_', ' ') for lemma in synset.lemmas()]

            # Calculate frequency score
            freq_score = self.calculate_frequency_score(synset, brown_freq, total_words)

            # Create concept
            concept = WordNetConcept(
                synset_id=synset.name(),
                lemmas=lemmas,
                definition=synset.definition(),
                pos=synset.pos(),
                frequency_score=freq_score
            )

            concepts.append(concept)

        # Sort by frequency score
        concepts.sort(key=lambda c: c.frequency_score, reverse=True)

        # Assign ranks
        for rank, concept in enumerate(concepts, start=1):
            concept.rank = rank

        self.concepts = concepts
        self.synset_to_concept = {c.synset_id: c for c in concepts}

        print(f"✓ Extracted and ranked {len(concepts)} concepts")
        return concepts

    def get_top_concepts(self, n: int) -> List[WordNetConcept]:
        """Get top N concepts by frequency score."""
        return self.concepts[:n]

    def filter_by_pos(self, pos: str) -> List[WordNetConcept]:
        """Filter concepts by part of speech."""
        return [c for c in self.concepts if c.pos == pos]

    def get_concept_by_synset(self, synset_id: str) -> Optional[WordNetConcept]:
        """Get concept by synset ID."""
        return self.synset_to_concept.get(synset_id)

    def save_concepts(self, filepath: str, top_n: int = None):
        """
        Save WordNet concepts to JSON file.

        Args:
            filepath: Output file path
            top_n: If specified, only save top N concepts
        """
        concepts_to_save = self.concepts[:top_n] if top_n else self.concepts

        data = {
            "metadata": {
                "total_concepts": len(concepts_to_save),
                "source": "WordNet via NLTK",
                "top_n_filter": top_n
            },
            "concepts": [
                {
                    "rank": c.rank,
                    "synset_id": c.synset_id,
                    "lemmas": c.lemmas,
                    "definition": c.definition,
                    "pos": c.pos,
                    "frequency_score": c.frequency_score
                }
                for c in concepts_to_save
            ]
        }

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"✓ Saved {len(concepts_to_save)} concepts to: {filepath}")

    def load_concepts(self, filepath: str) -> bool:
        """Load previously saved concepts."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            self.concepts = [
                WordNetConcept(
                    synset_id=item["synset_id"],
                    lemmas=item["lemmas"],
                    definition=item["definition"],
                    pos=item["pos"],
                    frequency_score=item["frequency_score"],
                    rank=item["rank"]
                )
                for item in data["concepts"]
            ]

            self.synset_to_concept = {c.synset_id: c for c in self.concepts}

            print(f"✓ Loaded {len(self.concepts)} concepts from {filepath}")
            return True

        except Exception as e:
            print(f"✗ Failed to load concepts: {e}")
            return False


def main():
    """Test WordNet concept extraction."""
    extractor = WordNetConceptExtractor()

    # Load WordNet
    if not extractor.load_wordnet():
        return

    # Extract all concepts
    concepts = extractor.extract_all_concepts()

    if concepts:
        # Print statistics
        print("\n=== WordNet Concept Statistics ===")
        print(f"Total concepts: {len(concepts)}")

        pos_counts = {}
        for c in concepts:
            pos_counts[c.pos] = pos_counts.get(c.pos, 0) + 1

        print("\nBreakdown by part of speech:")
        for pos, count in sorted(pos_counts.items()):
            pos_names = {'n': 'Nouns', 'v': 'Verbs', 'a': 'Adjectives', 'r': 'Adverbs', 's': 'Satellite Adj'}
            print(f"  {pos_names.get(pos, pos)}: {count}")

        # Show top 20 concepts
        print("\nTop 20 concepts by frequency:")
        for c in concepts[:20]:
            primary_lemma = c.lemmas[0] if c.lemmas else "???"
            print(f"  {c.rank:5d}. {primary_lemma:20s} ({c.synset_id}) - score: {c.frequency_score:.8f}")

        # Save all concepts
        extractor.save_concepts("data/wordnet_concepts_all.json")

        # Save top 10K for faster loading
        extractor.save_concepts("data/wordnet_concepts_top10k.json", top_n=10000)

        # Save top 1K for testing
        extractor.save_concepts("data/wordnet_concepts_top1k.json", top_n=1000)


if __name__ == "__main__":
    main()
