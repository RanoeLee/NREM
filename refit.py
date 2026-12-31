#!/usr/bin/env python3
"""Fit ARA and REA for a trusted, frozen shared EMA on its original TRAIN cohort."""
import argparse
import json

from nrem.engine.public_release import REFERENCE_BATCH_SIZE, refit_release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/release/NREM.yaml')
    parser.add_argument('--ema', required=True, help='Shared final EMA state dict (.pt)')
    parser.add_argument('--normalizer', required=True, help='Original TRAIN median and robust_scale (.npz)')
    parser.add_argument('--train-root', required=True, help='Training-only folder')
    parser.add_argument('--train-order', required=True, help='JSON list of original relative training paths')
    parser.add_argument('--seed', type=int, required=True, help='Original initialization seed')
    parser.add_argument('--reference-batch-size', type=int, default=REFERENCE_BATCH_SIZE,
                        help='Products per reference batch (default 32, reviewer table 64)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    audit = refit_release(args.config, args.ema, args.normalizer, args.train_root,
                          args.train_order, args.out, args.seed, args.device, args.reference_batch_size)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
