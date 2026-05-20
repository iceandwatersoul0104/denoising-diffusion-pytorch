import sys
from pathlib import Path
import torch
from denoising_diffusion_pytorch import Unet, GaussianDiffusion
from torchvision.utils import save_image

print("step 0", flush=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"device: {device}", flush=True)

model = Unet(dim=8, dim_mults=(1,))
diffusion = GaussianDiffusion(model, image_size=32, timesteps=5, sampling_timesteps=5)

model = model.to(device)
diffusion = diffusion.to(device)

print("sampling...", flush=True)
with torch.no_grad():
    sampled = diffusion.sample(batch_size=1)

print("unnormalizing...", flush=True)
sampled = diffusion.unnormalize(sampled)

print(f"sampled shape: {sampled.shape}", flush=True)

out_dir = Path('results')
out_dir.mkdir(exist_ok=True)
out_path = out_dir / 'sample_example.png'

print(f"saving to {out_path}...", flush=True)
save_image(sampled, str(out_path), nrow=1)

print(f"SUCCESS! File: {out_path}", flush=True)
print(f"File exists: {out_path.exists()}", flush=True)
print(f"File size: {out_path.stat().st_size if out_path.exists() else 'N/A'}", flush=True)
