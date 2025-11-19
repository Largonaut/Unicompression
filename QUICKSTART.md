# Unicompression Quick Start Guide

Get started with Unicode token compression in 5 minutes.

## Installation

```bash
# Clone the repository
git clone https://github.com/Largonaut/Unicompression.git
cd Unicompression

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (required for word frequencies and WordNet)
python -c "import nltk; nltk.download('brown'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## Build Compression Pack

Build the compression pack with top 100K words + WordNet concepts:

```bash
python build_compression_pack.py --include-wordnet --wordnet-top-n 10000
```

This will create:
- `data/unicode_token_mapping.json` - Unicode character token counts
- `data/word_frequencies.json` - Ranked word frequencies
- `data/wordnet_concepts_top10000.json` - Top WordNet concepts
- `data/compression_mappings.json` - Final word→Unicode mappings
- `data/compression_mappings_lookup.json` - Fast lookup tables

**Expected time:** 2-5 minutes depending on hardware

## Run Demo

```bash
python demo.py
```

This shows:
1. Basic compression/decompression
2. Human-readable output
3. Coverage analysis
4. Batch processing
5. GREMLIN integration (if available)

## Basic Usage

```python
from core.compression_engine import UnicodeCompressor

# Initialize
compressor = UnicodeCompressor("data/compression_mappings.json")

# Compress text
text = "Hello world! This is a test of the compression system."
result = compressor.compress(text)

print(f"Original: {text}")
print(f"Compressed: {result.compressed_text}")
print(f"Token savings: ~{result.estimated_token_savings:.1f} tokens")

# Decompress
original = compressor.decompress(result.compressed_text)
print(f"Decompressed: {original}")
```

## Advanced Options

### Custom Word Count

Build with fewer words for faster loading:

```bash
python build_compression_pack.py --max-words 10000
```

### Skip Tokenizer Analysis

Reuse existing tokenizer data:

```bash
python build_compression_pack.py --skip-tokenizer-analysis --include-wordnet
```

### Different Tokenizer

Target different tokenizer (experimental):

```bash
python build_compression_pack.py --tokenizer gemma-2-27b
```

## Integration with GREMLIN

Combine with GREMLIN for secure + token-efficient communication:

```python
from core.compression_engine import UnicodeCompressor

# Compress GREMLIN synthetic text
compressor = UnicodeCompressor("data/compression_mappings.json")
gremlin_text = "authenticate verify transmit from server"
compressed = compressor.compress(gremlin_text)

# Double compression: security + efficiency!
```

## Troubleshooting

### "ModuleNotFoundError: No module named 'transformers'"

Install dependencies:
```bash
pip install -r requirements.txt
```

### "Resource 'brown' not found"

Download NLTK data:
```bash
python -c "import nltk; nltk.download('brown'); nltk.download('wordnet')"
```

### "Failed to load tokenizer"

The system will use fallback estimation mode. This is fine for testing but may be less accurate.

### Low compression ratio

- Ensure you built with `--include-wordnet` for more coverage
- Try increasing `--max-words` to 200000+
- Check coverage: `compressor.get_coverage_stats(your_text)`

## Performance Tips

1. **Load once, compress many**: Initialize `UnicodeCompressor` once and reuse it
2. **Use lookup tables**: The `_lookup.json` file is much faster to load
3. **Batch processing**: Use `batch_compress()` for multiple texts
4. **Coverage analysis**: Use `get_coverage_stats()` to understand your text

## Next Steps

- Read [README.md](README.md) for architecture details
- Check [GREMLIN](https://github.com/Largonaut/GREMLIN) for AI-to-AI communication
- Experiment with different tokenizers
- Integrate with your LLM application
- Measure token savings in production

## Support

Report issues: https://github.com/Largonaut/Unicompression/issues
