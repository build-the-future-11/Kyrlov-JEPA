# Spectral Krylov-JEPA

A numerical machine-learning research workspace exploring Krylov/Lanczos trajectories as self-supervised training inputs for eigenstate prediction.

## Quick start

Use Python 3.10+ in a fresh virtual environment, from the repository root:

```bash
python -m pip install -e 'spectral-krylov-jepa[dev]'
python -m pytest spectral-krylov-jepa/tests tests -q
```

For precise environment and artifact instructions, see [reproduction](spectral-krylov-jepa/REPRODUCE.md).

## Explore the code

- [Numerical physics and eigensolvers](spectral-krylov-jepa/src/spectral_krylov_jepa/physics/)
- [Predictive models](spectral-krylov-jepa/src/spectral_krylov_jepa/models/)
- [Evaluation](spectral-krylov-jepa/src/spectral_krylov_jepa/evaluation/)
- [Source history and computational guide](COMPUTATIONAL_GUIDE.md)

**Status:** Bounded engineering and control evidence; no general pretraining advantage is established. [Claim ledger](spectral-krylov-jepa/CLAIMS.md) · [AI disclosure](CJSJ_AI_DISCLOSURE.md) · [Full project reference](PROJECT_REFERENCE.md)
