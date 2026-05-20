import sys
print("step 0", flush=True)
sys.stdout.flush()

import torch
print("step 1: torch imported", flush=True)
sys.stdout.flush()

from denoising_diffusion_pytorch import Unet, GaussianDiffusion
print("step 2: modules imported", flush=True)
sys.stdout.flush()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"step 3: device = {device}", flush=True)
sys.stdout.flush()

print("step 4: creating model...", flush=True)
sys.stdout.flush()

model = Unet(dim=8, dim_mults=(1,))
print("step 5: model created", flush=True)
sys.stdout.flush()

print("step 6: creating diffusion...", flush=True)
sys.stdout.flush()

diffusion = GaussianDiffusion(model, image_size=32, timesteps=5, sampling_timesteps=5)
print("step 7: diffusion created", flush=True)
sys.stdout.flush()

print("step 8: moving to device...", flush=True)
sys.stdout.flush()

model = model.to(device)
diffusion = diffusion.to(device)
print("step 9: on device", flush=True)
sys.stdout.flush()

print("step 10: sampling...", flush=True)
sys.stdout.flush()

with torch.no_grad():
    sampled = diffusion.sample(batch_size=1)
print("step 11: sampling done", flush=True)
sys.stdout.flush()

print("COMPLETE!")
