"""
MRL Integration - Integration with GREMLIN's MRL Vector Store

Provides semantic clustering of words using MRL (Matryoshka Representation Learning)
vectors for context-aware compression optimization.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import numpy as np

# Add GREMLIN to path for imports
GREMLIN_PATH = Path(__file__).parent.parent.parent / "GREMLIN"
if GREMLIN_PATH.exists():
    sys.path.insert(0, str(GREMLIN_PATH))


class MRLVectorIntegration:
    """
    Integration with GREMLIN's MRL vector store for semantic clustering.

    Uses EmbeddingGemma to create embeddings for words, enabling:
    1. Semantic similarity detection
    2. Context-aware compression
    3. Intelligent fallback for unknown words
    """

    def __init__(self):
        self.vector_store = None
        self.word_embeddings: Dict[str, np.ndarray] = {}
        self.gremlin_available = False

    def load_gremlin_vector_store(self) -> bool:
        """Load GREMLIN's vector store if available."""
        try:
            from translation.vector_store import VectorStore

            self.vector_store = VectorStore()
            self.gremlin_available = True
            print("✓ GREMLIN VectorStore loaded successfully")
            return True

        except ImportError as e:
            print(f"ℹ GREMLIN not available: {e}")
            print("  → Will use fallback embedding mode")
            self.gremlin_available = False
            return False

    def embed_word(self, word: str) -> Optional[np.ndarray]:
        """
        Create MRL embedding for a word.

        Args:
            word: Word to embed

        Returns:
            Embedding vector or None if unavailable
        """
        if word in self.word_embeddings:
            return self.word_embeddings[word]

        if self.vector_store:
            try:
                # Use GREMLIN's vector store
                embedding = self.vector_store.embed_text(word)
                self.word_embeddings[word] = embedding
                return embedding
            except Exception as e:
                print(f"✗ Failed to embed '{word}': {e}")

        # Fallback: simple hash-based pseudo-embedding
        return self._hash_embedding(word)

    def _hash_embedding(self, word: str, dim: int = 256) -> np.ndarray:
        """
        Create deterministic hash-based embedding as fallback.

        Args:
            word: Word to embed
            dim: Embedding dimension

        Returns:
            Pseudo-embedding vector
        """
        # Deterministic pseudo-random embedding based on word hash
        np.random.seed(hash(word) % (2**32))
        embedding = np.random.randn(dim)
        embedding = embedding / np.linalg.norm(embedding)  # Normalize
        return embedding

    def find_similar_words(
        self,
        word: str,
        candidates: List[str],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Find semantically similar words from candidates.

        Args:
            word: Query word
            candidates: List of candidate words
            top_k: Number of similar words to return

        Returns:
            List of (word, similarity_score) tuples
        """
        word_emb = self.embed_word(word)
        if word_emb is None:
            return []

        similarities = []
        for candidate in candidates:
            candidate_emb = self.embed_word(candidate)
            if candidate_emb is not None:
                # Cosine similarity
                similarity = np.dot(word_emb, candidate_emb)
                similarities.append((candidate, float(similarity)))

        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def cluster_words_by_similarity(
        self,
        words: List[str],
        threshold: float = 0.7
    ) -> List[List[str]]:
        """
        Cluster words by semantic similarity.

        Args:
            words: List of words to cluster
            threshold: Similarity threshold for clustering

        Returns:
            List of word clusters
        """
        if not words:
            return []

        # Embed all words
        embeddings = {}
        for word in words:
            emb = self.embed_word(word)
            if emb is not None:
                embeddings[word] = emb

        # Simple agglomerative clustering
        clusters = []
        remaining = set(embeddings.keys())

        while remaining:
            # Start new cluster with first remaining word
            seed = remaining.pop()
            cluster = [seed]
            seed_emb = embeddings[seed]

            # Find similar words
            to_remove = set()
            for word in remaining:
                word_emb = embeddings[word]
                similarity = np.dot(seed_emb, word_emb)

                if similarity >= threshold:
                    cluster.append(word)
                    to_remove.add(word)

            remaining -= to_remove
            clusters.append(cluster)

        return clusters

    def optimize_compression_mapping(
        self,
        words: List[str],
        unicode_chars: List[str]
    ) -> Dict[str, str]:
        """
        Create semantically-optimized word→Unicode mapping.

        Groups semantically similar words near each other in Unicode space
        for better context compression.

        Args:
            words: List of words to map
            unicode_chars: List of available Unicode characters

        Returns:
            Optimized word→Unicode mapping
        """
        print("\n=== Creating Semantic-Aware Mappings ===\n")

        # Cluster words by similarity
        clusters = self.cluster_words_by_similarity(words, threshold=0.6)
        print(f"Created {len(clusters)} semantic clusters")

        # Assign Unicode characters cluster-by-cluster
        mapping = {}
        char_idx = 0

        for cluster in clusters:
            for word in cluster:
                if char_idx >= len(unicode_chars):
                    break
                mapping[word] = unicode_chars[char_idx]
                char_idx += 1

        print(f"✓ Created {len(mapping)} semantic mappings")
        return mapping

    def save_embeddings(self, filepath: str):
        """Save word embeddings to file."""
        # Convert numpy arrays to lists for JSON serialization
        data = {
            word: emb.tolist()
            for word, emb in self.word_embeddings.items()
        }

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f)

        print(f"✓ Saved {len(data)} embeddings to {filepath}")

    def load_embeddings(self, filepath: str) -> bool:
        """Load word embeddings from file."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            self.word_embeddings = {
                word: np.array(emb)
                for word, emb in data.items()
            }

            print(f"✓ Loaded {len(self.word_embeddings)} embeddings from {filepath}")
            return True

        except Exception as e:
            print(f"✗ Failed to load embeddings: {e}")
            return False


def main():
    """Test MRL integration."""
    mrl = MRLVectorIntegration()

    # Try to load GREMLIN's vector store
    mrl.load_gremlin_vector_store()

    # Test word embeddings
    test_words = ["hello", "world", "python", "programming", "artificial", "intelligence"]

    print("\n=== Testing Word Embeddings ===\n")
    for word in test_words:
        emb = mrl.embed_word(word)
        if emb is not None:
            print(f"'{word}': embedding shape {emb.shape}, norm {np.linalg.norm(emb):.4f}")

    # Test similarity
    print("\n=== Testing Similarity ===\n")
    query = "programming"
    candidates = ["coding", "python", "hello", "world", "software", "development"]
    similar = mrl.find_similar_words(query, candidates, top_k=3)

    print(f"Words similar to '{query}':")
    for word, score in similar:
        print(f"  {word}: {score:.4f}")

    # Test clustering
    print("\n=== Testing Clustering ===\n")
    words_to_cluster = [
        "python", "java", "programming", "coding",
        "hello", "world", "greetings",
        "machine", "learning", "artificial", "intelligence"
    ]
    clusters = mrl.cluster_words_by_similarity(words_to_cluster, threshold=0.5)

    print(f"Created {len(clusters)} clusters:")
    for i, cluster in enumerate(clusters, 1):
        print(f"  Cluster {i}: {', '.join(cluster)}")


if __name__ == "__main__":
    main()
