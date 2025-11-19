# Unicompression

Token compression system that maps English words and WordNet concepts to optimized Unicode characters for maximum token efficiency in LLMs.

## Concept

Assign each of the top 100,000 most frequently used English words + 117,000 WordNet concepts to single Unicode characters, using the lowest token-count characters first. This transforms most words into 1-2 tokens instead of 3-5+ tokens.

## Target

- **Primary**: Gemini/Gemma tokenizer with MRL (Matryoshka Representation Learning) vectors
- **Architecture**: Inspired by [GREMLIN](https://github.com/Largonaut/GREMLIN)'s semantic/syntactic separation

## Features

- **Tokenizer-Aware Mapping**: Analyzes which Unicode characters are 1-token vs 2-token in target tokenizer
- **Frequency-Optimized**: High-frequency words get lowest token-count Unicode characters
- **WordNet Integration**: All 117K WordNet synsets mapped alongside common words
- **Dual-Layer System**:
  - Semantic layer (permanent): English words/concepts
  - Syntactic layer (optimized): Unicode character assignments
- **Human-Readable I/O**: Optional plaintext input/output modes
- **MRL Vector Integration**: Uses EmbeddingGemma for semantic clustering

## Architecture

```
English Word/Concept (permanent)
    ↓
Frequency Ranking + Token Analysis
    ↓
Unicode Character Assignment (optimized per tokenizer)
    ↓
Compression Codebook
```

## Components

- `tokenizer_analyzer.py` - Analyze Gemini tokenizer Unicode token counts
- `word_frequency.py` - Rank top 100K English words by frequency
- `wordnet_integration.py` - Extract and rank 117K WordNet concepts
- `unicode_mapper.py` - Build Unicode→token count mappings
- `compression_engine.py` - Main compression/decompression logic
- `mrl_integration.py` - Integration with GREMLIN's MRL vectors

## Usage

```python
from compression_engine import UnicodeCompressor

# Initialize with Gemini tokenizer
compressor = UnicodeCompressor(tokenizer="gemini-1.5")

# Compress text
compressed = compressor.compress("Hello world, this is a test")

# Decompress
original = compressor.decompress(compressed)
```

## Integration with GREMLIN

Unicompression can compress GREMLIN's synthetic languages for double compression:
- GREMLIN: Security through linguistic obscurity
- Unicompression: Token efficiency through Unicode mapping
- Combined: Secure + token-efficient AI-to-AI communication

## Status

🚧 **In Development** - Building core components
