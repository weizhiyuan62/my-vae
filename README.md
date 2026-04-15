# VAE Introduction
- This is a repo implemented by myself to understand the logistics of VAE and foundation of Diffusion based models


## Structure (originally advised by GPT)
```
ae-vae-from-scratch/
├─ README.md
├─ pyproject.toml              # 或 requirements.txt
├─ .gitignore
├─ configs/
│  ├─ ae_mnist.yaml
│  ├─ vae_mnist.yaml
│  └─ vae_cifar.yaml
├─ data/
│  └─ .gitkeep                 # 不要把原始数据真传上去
├─ notebooks/
│  └─ exploration.ipynb        # 只放临时分析，别写主逻辑
├─ src/
│  ├─ __init__.py
│  ├─ train.py
│  ├─ evaluate.py
│  ├─ inference.py
│  ├─ data/
│  │  ├─ __init__.py
│  │  ├─ datasets.py
│  │  └─ transforms.py
│  ├─ models/
│  │  ├─ __init__.py
│  │  ├─ base.py
│  │  ├─ ae.py
│  │  ├─ vae.py
│  │  ├─ encoder.py
│  │  └─ decoder.py
│  ├─ losses/
│  │  ├─ __init__.py
│  │  ├─ reconstruction.py
│  │  └─ vae_loss.py
│  ├─ trainers/
│  │  ├─ __init__.py
│  │  └─ trainer.py
│  ├─ utils/
│  │  ├─ __init__.py
│  │  ├─ seed.py
│  │  ├─ metrics.py
│  │  ├─ logger.py
│  │  └─ visualize.py
│  └─ experiments/
│     ├─ __init__.py
│     └─ run_experiment.py
├─ tests/
│  ├─ test_models.py
│  ├─ test_losses.py
│  └─ test_shapes.py
├─ outputs/
│  ├─ checkpoints/
│  ├─ logs/
│  └─ figures/
└─ scripts/
   ├─ train_ae.sh
   └─ train_vae.sh
```

## Install & run
```zsh
uv sync
uv run python train_ae.py --epoch 10      # Autoencoder
uv run python train_vae.py --epoch 10     # VAE
```