# DeepThoughtLM

A GPT-style language model built from scratch in PyTorch and trained on Douglas Adams' *The Hitchhiker's Guide to the Galaxy* series.

DeepThoughtLM is an educational implementation of a decoder-only Transformer architecture that includes the entire machine learning pipeline—from EPUB extraction and text cleaning to model training and text generation.

Inspired by modern GPT models, this project was built to understand how large language models work under the hood by implementing the core components from first principles.

## Project Pipeline

EPUB Books
↓
Text Extraction
↓
Metadata Cleaning
↓
Dataset Construction
↓
Character-Level Tokenization
↓
Transformer Training
↓
Text Generation
↓
Output File Export

## Features

### Dataset Processing

* Extracts text from EPUB files
* Cleans metadata and formatting artifacts
* Combines multiple books into a single training corpus
* Generates a model-ready text dataset

### Language Model

* Decoder-only Transformer architecture
* Character-level tokenization
* Token embeddings
* Positional embeddings
* Multi-Head Self-Attention
* Feed Forward Networks
* Layer Normalization
* Residual Connections
* Autoregressive next-token prediction

### Training & Inference

* GPU acceleration with CUDA
* Training and evaluation loops
* Loss monitoring
* Text generation
* Output saving to text files

## Dataset

The training corpus is built from five books in Douglas Adams' Hitchhiker's Guide to the Galaxy series.

Processing pipeline:

1. Read EPUB files
2. Extract chapter text
3. Remove metadata and formatting artifacts
4. Merge books into a single corpus
5. Create character-level vocabulary

Dataset statistics:

* ~1.1 million characters
* ~195,000 words
* 5 books processed
* 89 unique characters

## Example Workflow

### Convert EPUBs

```bash
python epub_to_text.py
```

Produces:

```text
input.txt
```

### Train Model

```bash
python train.py
```

### Generate Text

```bash
python generate.py
```

Generated text is written to:

```text
output.txt
```

## Example Generated Text

```text
The ship drifted silently through the darkness,
its engines humming with a faint uncertainty.
Arthur looked out across the stars and wondered
whether anyone truly knew what was going on.
```

## Technologies

* Python
* PyTorch
* CUDA
* ebooklib
* BeautifulSoup

## Educational Goals

This project explores:

* Transformer architectures
* Attention mechanisms
* Language modeling
* Dataset preprocessing
* GPU training
* Text generation

## Future Improvements

* Byte Pair Encoding (BPE)
* GPT-2 tokenizer
* Checkpointing
* Mixed precision training
* Larger context windows
* Flash Attention
* RoPE embeddings
* Fine-tuning support

## License

MIT License
