#!/usr/bin/env python3
"""Train the native fixed-budget model on training-only products."""
import argparse
import json
from nrem.engine.public_release import train_release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/release/NREM.yaml')
    parser.add_argument('--train-root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, default=1177)
    parser.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    print(json.dumps(train_release(args.config, args.train_root, args.out, args.seed, args.device), indent=2))


if __name__ == '__main__':
    main()
