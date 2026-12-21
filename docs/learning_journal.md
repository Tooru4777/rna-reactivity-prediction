# Learning Journal

## Background

I started this project as my first hands-on deep learning project applied to a
real bioinformatics problem. My prior knowledge included foundational machine
learning concepts from online courses, but I had not previously built an
end-to-end machine learning pipeline for biological sequence data.

These notes retain the original learning chronology. Early architectural and
debugging explanations are exploratory interpretations unless a controlled
comparison is recorded; they are not evidence of a biological mechanism.

## Week 1: Understanding the Problem (May 2026)

### What I studied
- Read the [Stanford Ribonanza RNA Folding](https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding) competition description and discussion forums
- Reviewed RNA biology basics: nucleotides (A, C, G, U), 5'→3' directionality, secondary structure (stems, loops, bulges)
- Understood the difference between 2A3_MaP and DMS_MaP chemical probing experiments

### Key insight
RNA chemical reactivity reports local chemical accessibility and is influenced
by structural context. It is informative about folding but is not a direct 3D
structure label.

### Challenge
The competition uses a large, wide CSV. I needed to learn memory-bounded loading,
which led me to understand PyTorch's `Dataset` and `DataLoader` abstractions.

## Week 2: Building the Pipeline

### Data preprocessing
- Implemented one-hot encoding for RNA sequences (A → [1,0,0,0], etc.)
- Learned about zero-padding and masking for variable-length sequences
- I initially forgot to mask the loss, and the early model tended toward zero
  predictions. Padded zero targets contributed to that loss; this was a
  plausible contributor rather than an isolated explanation of every prediction.

### Model architecture decisions
1. **Why CNN first?** A 1D CNN with `kernel_size=5` is a reasonable way to learn short sequence patterns; the ablation tests whether this local representation is useful.
2. **Why Bi-LSTM?** Bidirectional recurrence gives each position sequence context from both directions, although it does not explicitly encode base pairs.
3. **Why Transformer on top?** Self-attention provides direct position-to-position interactions; its value still has to be established experimentally.

The versioned model source keeps its original content and hash. Its older explanatory
docstrings should be read with the [documentation clarification](../README.md#model-design):
architectural capacity does not prove learned base pairs, and ViennaRNA states
are predictions rather than measured structure labels.

### What didn't work
- A pure Transformer performed poorly in an early exploratory run. Adding an
  LSTM improved that run, but the experiment did not isolate whether positional
  information, optimization, parameterization, or sample size caused the
  difference.

## Week 3: Training and Debugging

### Debugging prediction clipping
This was the most educational experience of the project. My training loop looked correct, the loss decreased for the first few epochs, then completely plateaued. I spent hours checking:
- Data loading (correct ✓)
- Model architecture (correct ✓)
- Learning rate (tried multiple values, no help)

I identified a gradient-flow problem in this line:
```python
preds_clipped = torch.clamp(predictions, 0.0, 1.0)
```

Clamping supplies zero derivative with respect to a prediction outside [0, 1],
so that position cannot directly correct its error through the clipped loss.
Shared parameter updates from other positions can still change that prediction;
this does not mean the entire network can never learn. The revised training
loss clamps only the targets, while evaluation clamps predictions and targets.
The old exploratory run does not isolate clipping from every other cause of
the plateau.

### What I learned
- Always check gradient flow when training stalls
- Training loss and evaluation metric don't have to be identical
- `torch.clamp` supplies zero gradient outside the retained interval, which can
  block that position's direct corrective gradient

## Reflections

### What went well
- Built a complete ML pipeline from data loading to visualisation
- Discovered and fixed a real bug through systematic debugging
- Learned to use ViennaRNA for secondary structure prediction as a feature

### What I would do differently
- Start with a simpler baseline and add complexity incrementally
- Set up proper experiment tracking (e.g., Weights & Biases) from the beginning
- Write unit tests for the data pipeline before training

### Skills developed
- PyTorch: custom Datasets, masked loss, model checkpointing
- Bioinformatics: RNA structure, chemical probing data, ViennaRNA
- ML engineering: debugging training dynamics, hyperparameter tuning
- Software engineering: modular code design, Git version control

## Current next steps

The [V18 research decision](final_test_protocol.md) now fixes the model and
evaluation design. The immediate work is to finish the
[data-version audit](data_version_audit.md), recover the complete development
exposure evidence, and keep final evaluation locked until the declared access
conditions are met. I also need to explain what the existing results establish
and what remains uncertain.

A small sequence model with and without ViennaRNA features, or an error
analysis by probe and A/C/G/U, could be a separate later exploratory project.
These ideas do not change the frozen V18 selection. GNNs, 3D equivariant models,
and attention visualisation are deferred ideas rather than necessary next steps;
attention weights alone would not demonstrate base-pairing mechanisms.

Reverse-complementing a single-stranded RNA changes its sequence and can change
its folding and chemical reactivity. Measured labels cannot simply be retained
or reversed for that new molecule.
