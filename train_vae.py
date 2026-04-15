import os
import sys
import time

import argparse
import torch
import tqdm
import swanlab
from pathlib import Path
from safetensors.torch import save_file

from myvae.utils.dataloader import get_dataloader
from myvae.vae import VariationalAutoEncoder, VAE_Conv
from myvae.losses import vae_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train an VAE on MNIST dataset.")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for training.")
    parser.add_argument("--epoch", type=int, default=10, help="Number of epochs to train.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate for optimizer.")
    return parser.parse_args()


def swanlab_init(kwargs):

    swanlab.init(
        project="myvae",
        experiment_name="vae-mnist" + kwargs['time'],
        config={
            "lr": kwargs["learning_rate"],
            "batch_size": kwargs["batch_size"],
            # latent_dim = 64
        }
    )


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = get_dataloader(batch_size=args.batch_size)
    model = VAE_Conv(
        input_dim=28*28,  # MNIST images are 28x28
        hidden_dim=256,
        latent_dim=64
    ).to(device)
    lr = args.learning_rate
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = vae_loss
    num_epochs = args.epoch
    print("Start training VAE..., device:", device, "lr:", lr, "batch_size:", args.batch_size, "num_epochs:", args.epoch)
    run_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    # training loop
    swanlab_init({
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "time": run_time
    })

    save_dir = Path("./storage") / "exp" / "vae-mnist" / run_time
    save_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        total_recon_loss = 0
        total_kl_div = 0
        avg_loss = 0
        for batch_idx, (x, _) in tqdm.tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Training in epoch {epoch}"):
            optimizer.zero_grad()
            x = x.reshape(x.size(0), 1, 28, 28).to(device)  # reshape to (B, C, H, W) for conv
            x_recon, mu, logvar = model(x)
            recon_loss, kl_div = loss_fn(x_recon, x, mu, logvar)  # (B, )
            recon_loss, kl_div = recon_loss.mean(), kl_div.mean()
            loss = recon_loss + 0.003*kl_div
            loss.backward()
            optimizer.step()
            swanlab.log({"train_recon_loss(batch)": recon_loss.item()})
            swanlab.log({"train_kl_div(batch)": kl_div.item()})
            total_loss += loss.item()
        # avg_loss = total_loss / len(train_loader) no need to print, because we have already logged the recon_loss and kl_div separately, and the total_loss is just their sum
        # eval
        for batch_idx, (x, _) in tqdm.tqdm(enumerate(val_loader), total=len(val_loader), desc=f"Evaluating in epoch {epoch}"):
            x = x.reshape(x.size(0), 1, 28, 28).to(device)  # reshape to (B, C, H, W) for conv
            with torch.no_grad():
                x_recon, mu, logvar = model(x)
                recon_loss, kl_div = loss_fn(x_recon, x, mu, logvar)  # (B, )
                recon_loss, kl_div = recon_loss.mean(), kl_div.mean()
                total_recon_loss += recon_loss.item()
                total_kl_div += kl_div.item()
        avg_recon_loss = total_recon_loss / len(val_loader)
        avg_kl_div = total_kl_div / len(val_loader)
        swanlab.log({"val_loss(epoch)": avg_loss})
        swanlab.log({"val_recon_loss(epoch)": avg_recon_loss})
        swanlab.log({"val_kl_div(epoch)": avg_kl_div})
    # save the model as a checkpoint(include safetensor)
    save_path = save_dir / "model.safetensors"
    save_file(model.state_dict(), str(save_path))
    print(f"Model saved to {save_path}")
    

if __name__ == "__main__":
    main()