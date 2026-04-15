import torch

def reconstruction_loss(x_recon, x):
    # used for autoencoder(mse loss)
    # x_recon: (B, H, W, C) or (B, D)

    # flatten the images if needed
    x_recon = x_recon.view(x.size(0), -1)
    x = x.view(x.size(0), -1)
    loss = torch.mean((x_recon - x) ** 2, dim=1)  # (B, )
    return loss


def vae_loss(x_recon, x, mu, logvar):
    # used for vae (reconstruction loss + kl divergence)
    # x_recon: (B, H, W, C) or (B, D)
    # mu: (B, latent_dim)
    # logvar: (B, latent_dim)

    # flatten the images if needed
    recon_loss = reconstruction_loss(x_recon, x)  # (B, )
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)  # (B, )
    return recon_loss, kl_div