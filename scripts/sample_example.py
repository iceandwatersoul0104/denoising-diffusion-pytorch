import sys
import torch
from pathlib import Path

from denoising_diffusion_pytorch.denoising_diffusion_pytorch import Unet, GaussianDiffusion
from torchvision.utils import save_image


def main():
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'[INFO] device: {device}', flush=True)

        print('[INFO] creating ultra-lightweight model...', flush=True)
        model = Unet(dim=8, dim_mults=(1,))
        diffusion = GaussianDiffusion(model, image_size=32, timesteps=5, sampling_timesteps=5)

        model = model.to(device)
        diffusion = diffusion.to(device)

        batch_size = 1
        print('[INFO] sampling...', flush=True)
        with torch.no_grad():
            sampled = diffusion.sample(batch_size=batch_size)

        # sampled is in [-1, 1] if auto-normalize True
        print('[INFO] unnormalizing...', flush=True)
        sampled = diffusion.unnormalize(sampled)

        out_dir = Path('results')
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / 'sample_example.png'
        
        print(f'[INFO] saving image to {out_path}...', flush=True)
        save_image(sampled, str(out_path), nrow=1)
        print(f'[SUCCESS] Saved sample to {out_path}', flush=True)
        print(f'[INFO] image shape: {sampled.shape}', flush=True)
        
    except Exception as e:
        import traceback
        print(f'[ERROR] {e}', flush=True)
        traceback.print_exc()
