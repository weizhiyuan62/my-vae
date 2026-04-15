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
from myvae.autoencoder import AutoEncoder
from myvae.losses import reconstruction_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train an autoencoder on MNIST dataset.")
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
            "latent_dim": kwargs["latent_dim"],
        }
    )


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = get_dataloader(batch_size=args.batch_size)
    model = AutoEncoder(
        input_dim=28*28,
        hidden_dim=256,
        latent_dim=64
    ).to(device)
    lr = args.learning_rate
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = reconstruction_loss
    num_epochs = args.epoch
    print("Start training autoencoder..., device:", device, "lr:", lr, "batch_size:", args.batch_size, "num_epochs:", args.epoch)
    run_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    # training loop
    swanlab_init({
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "latent_dim": model.encoder.fc2.out_features,
        "time": run_time
    })

    save_dir = Path("./storage") / "exp" / "ae-mnist" / run_time
    save_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batch_idx, (x, _) in tqdm.tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Training in epoch {epoch}"):
            x = x.view(x.size(0), -1).to(device)  # flatten the images
            optimizer.zero_grad()
            x_recon = model(x)
            loss = loss_fn(x_recon, x)  # (B, )
            loss = loss.mean()  # mean over the batch
            loss.backward()
            optimizer.step()
            swanlab.log({"train_loss(batch)": loss.item()})
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        # eval
        for batch_idx, (x, _) in tqdm.tqdm(enumerate(val_loader), total=len(val_loader), desc=f"Evaluating in epoch {epoch}"):
            x = x.view(x.size(0), -1).to(device)  # flatten the images
            with torch.no_grad():
                x_recon = model(x)
                loss = loss_fn(x_recon, x)  # (B, )
                loss = loss.mean()  # mean over the batch
                total_loss += loss.item()
        avg_loss = total_loss / len(val_loader)
        swanlab.log({"val_loss(epoch)": avg_loss})
        print(f"Epoch {epoch}: train_loss={avg_loss:.4f}")
    # save the model as a checkpoint(include safetensor)
    save_path = save_dir / "model.safetensors"
    save_file(model.state_dict(), str(save_path))
    print(f"Model saved to {save_path}")
    

if __name__ == "__main__":
    main()