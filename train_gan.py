# train_gan.py
import torch
import torch.nn as nn
import torch.optim as optim
from helper_lib.model import DCGANGenerator, DCGANDiscriminator
from helper_lib.data_loader import get_mnist_loader
from helper_lib.trainer import train_gan
from helper_lib.checkpoints import save_checkpoint

def main(device=None, epochs=10, z_dim=100):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    G = DCGANGenerator(z_dim=z_dim)
    D = DCGANDiscriminator()

    train_loader = get_mnist_loader(train=True, batch_size=128)

    criterion = nn.BCEWithLogitsLoss()
    optim_G = optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optim_D = optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

    out = train_gan(
        model={'G': G, 'D': D},
        data_loader=train_loader,
        criterion=criterion,
        optimizer={'G': optim_G, 'D': optim_D},
        device=device,
        epochs=epochs,
        z_dim=z_dim,
    )

    # Save separate checkpoints (generator is what you’ll load for sampling)
    save_checkpoint(out['G'], optim_G, epoch=epochs, loss=0.0, accuracy=0.0, checkpoint_dir='checkpoints/gan')
    print("Saved Generator checkpoint to checkpoints/gan/epoch_{:03d}.pt".format(epochs))

if __name__ == "__main__":
    main()


#-------------bash--------------
# step 1

# export GAN_G_CKPT=checkpoints/gan/epoch_010.pt   # set to actual file
# uv run uvicorn helper_lib.api:app --reload --port 8000

# get png
# step 2

#curl 'http://127.0.0.1:8000/gan/generate?n=16&z_dim=100&nrow=4' \
#| jq -r .image_base64 | base64 --decode > samples.png

