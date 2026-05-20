import argparse
from pathlib import Path

import torch

from denoising_diffusion_pytorch import Unet, GaussianDiffusion, Trainer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_folder', type=str, default='./CIFAR-10', help='path to training images folder')
    p.add_argument('--image_size', type=int, default=32)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--gradient_accumulate_every', type=int, default=1)
    p.add_argument('--dim', type=int, default=64, help='base Unet dimension')
    p.add_argument('--dim_mults', type=str, default='1,2,4', help='comma separated dim mults, e.g. 1,2,4')
    p.add_argument('--resume', type=str, default=None, help='milestone to resume from (e.g. latest or best or model step int)')
    p.add_argument('--num_steps', type=int, default=100000)
    p.add_argument('--save_every', type=int, default=1000)
    p.add_argument('--results_folder', type=str, default='./results')
    p.add_argument('--amp', action='store_true', help='use automatic mixed precision')
    p.add_argument('--mixed_precision_type', type=str, default='fp16', choices=['fp16','bf16','no'])
    return p.parse_args()


def main():
    args = parse_args()

    # build model from CLI params
    dim_mults = tuple(int(x) for x in args.dim_mults.split(','))
    model = Unet(dim=args.dim, dim_mults=dim_mults)
    diffusion = GaussianDiffusion(model, image_size=args.image_size, timesteps=1000, sampling_timesteps=250)

    trainer = Trainer(
        diffusion,
        args.data_folder,
        train_batch_size=args.batch_size,
        gradient_accumulate_every=args.gradient_accumulate_every,
        train_num_steps=args.num_steps,
        save_and_sample_every=args.save_every,
        results_folder=args.results_folder,
        amp=args.amp,
        mixed_precision_type=args.mixed_precision_type
    )

    # resume if requested
    if args.resume:
        try:
            trainer.load(args.resume)
        except Exception as e:
            print(f'Warning: failed to load checkpoint {args.resume}: {e}')

    trainer.train()


if __name__ == '__main__':
    main()
