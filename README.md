# Spectral Krylov-JEPA

This project asks whether inexpensive Lanczos iterations provide useful training data for learning low-energy eigenstates of Schrödinger operators.

## What did the controls show?

On the retained in-distribution examples, a nine-mode Ritz solver achieved higher fidelity and a smaller physical residual than the learned Krylov model. These metrics ask different questions. Fidelity measures agreement with the reference state, while the [residual](spectral-krylov-jepa/src/spectral_krylov_jepa/evaluation/residual.py) measures how closely a prediction satisfies the eigenvalue equation.

The main experiment used one pretraining seed and three downstream seeds. The [evidence table](spectral-krylov-jepa/CLAIMS.md) explains why the transfer question remains open.

## Run the tests

Use Python 3.10 or newer from the repository root.

```bash
python -m pip install -e 'spectral-krylov-jepa[dev]'
python -m pytest spectral-krylov-jepa/tests tests -q
```

Follow the computation from the [eigensolver](spectral-krylov-jepa/src/spectral_krylov_jepa/physics/eigensolver.py) to the [Krylov model](spectral-krylov-jepa/src/spectral_krylov_jepa/models/krylov_jepa.py) and [evaluation code](spectral-krylov-jepa/src/spectral_krylov_jepa/evaluation/).

[Reproduction](spectral-krylov-jepa/REPRODUCE.md) · [Development history](COMPUTATIONAL_GUIDE.md) · [AI disclosure](CJSJ_AI_DISCLOSURE.md) · [Detailed documentation](PROJECT_REFERENCE.md)
