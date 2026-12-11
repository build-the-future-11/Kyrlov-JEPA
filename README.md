# Spectral Krylov-JEPA

This project asks whether inexpensive Lanczos iterations provide useful training data for learning low-energy eigenstates of Schrödinger operators.

```bash
python -m pip install -e 'spectral-krylov-jepa[dev]'
python -m pytest spectral-krylov-jepa/tests tests -q
```

Browse the [eigensolvers](spectral-krylov-jepa/src/spectral_krylov_jepa/physics/), [models](spectral-krylov-jepa/src/spectral_krylov_jepa/models/) and [evaluation code](spectral-krylov-jepa/src/spectral_krylov_jepa/evaluation/).

The completed controls do not establish a general advantage for this pretraining approach.

[Reproduction](spectral-krylov-jepa/REPRODUCE.md) · [Claims](spectral-krylov-jepa/CLAIMS.md) · [Development history](COMPUTATIONAL_GUIDE.md) · [AI disclosure](CJSJ_AI_DISCLOSURE.md) · [Detailed documentation](PROJECT_REFERENCE.md)
