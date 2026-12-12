# Three small JEPAs in PyTorch

**Start with [the masked-image notebook](https://colab.research.google.com/github/build-the-future-11/Kyrlov-JEPA/blob/8013b62803f77e9afda501bdbb4e7f0a22473c84/labs/02_masked_image.ipynb).** It shows a failure you can reproduce. The first encoder reduced a set of striped images to almost one direction. A change to the training objective recovered much of the variation. Run the last cell to compare both versions with the same starting weights and minibatches.

Each notebook runs independently. Choose **Runtime → Run all** in Colab with a CPU, or use the GitHub previews to inspect the code and saved plots. No external data, API keys or GPU required.

| Experiment | Implementation | Open |
| --- | --- | --- |
| 01 · [Time series](01_temporal.ipynb) | Predict a future window, then compare a frozen frequency readout with a Fourier peak. | [Run in Colab](https://colab.research.google.com/github/build-the-future-11/Kyrlov-JEPA/blob/8013b62803f77e9afda501bdbb4e7f0a22473c84/labs/01_temporal.ipynb) |
| 02 · [Masked images](02_masked_image.ipynb) | Split before convolution, diagnose collapse and rerun the original loss. | [Run in Colab](https://colab.research.google.com/github/build-the-future-11/Kyrlov-JEPA/blob/8013b62803f77e9afda501bdbb4e7f0a22473c84/labs/02_masked_image.ipynb) |
| 03 · [Spectral dynamics](03_spectral.ipynb) | Build a batch of Hamiltonians, predict later states in embedding space and check a variational bound. | [Run in Colab](https://colab.research.google.com/github/build-the-future-11/Kyrlov-JEPA/blob/8013b62803f77e9afda501bdbb4e7f0a22473c84/labs/03_spectral.ipynb) |

## How the models learn

An online encoder maps a visible input to 16 features. A predictor uses those features to estimate the embedding of a related view. A second encoder produces the target. Its parameters move 3% toward the online encoder after each update. The optimizer never takes gradients through that target.

Three checks answer different questions.

1. **Do the pairs matter?** Compare the average cosine similarity of correct and shifted pairs on unseen examples.
2. **Did features collapse?** Inspect the effective rank of the centered embeddings. A rank near one means nearly all variation lies along one direction.
3. **Can the features solve another task?** Freeze the encoder and fit a small linear model. Compare the same labeled split against raw inputs and the original random encoder.

## Reference run

Local CPU execution with Python 3.12, PyTorch 2.6.0 and seed 17. Each row uses a different task. Compare values across a row only.

| Held-out metric | Raw inputs | Initial encoder | Trained encoder |
| --- | ---: | ---: | ---: |
| Frequency MAE, cycles/sample ↓ | 0.03739 | 0.02506 | 0.01980 |
| Orientation accuracy ↑ | 38.3% | 72.5% | 98.6% |
| Ground energy MAE ↓ | 0.000783 | 0.000611 | 0.000320 |

**Where the simple method wins.** On single sinusoids the Fourier estimate reached 0.00098 MAE. It has a strong advantage because the data follow its assumptions.

**Where the first model failed.** In lab 02 the first objective yielded an effective rank of 1.04 and 68.9% accuracy. The revised version standardized each feature across the batch and penalized redundant coordinates. Rank rose to 10.29 and accuracy reached 98.6%. Both changes were made together, so this comparison cannot identify their individual effects.

## Scope and authorship

These AI-assisted teaching examples use generated data and a single seed. They are separate from the [spectral research implementation](../spectral-krylov-jepa/src/spectral_krylov_jepa/models/krylov_jepa.py). Lab 03 uses normalized power iteration. For the original study, see the [research evidence](../spectral-krylov-jepa/CLAIMS.md).
