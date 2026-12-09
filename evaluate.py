#!/usr/bin/env python3
"""Evaluate native final-EMA models with explicit released JSON labels."""
import argparse
import json
from nrem.engine.public_release import evaluate_release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    print(json.dumps(evaluate_release(args.run, args.data_root, args.split, args.out, args.device), indent=2))


if __name__ == '__main__':
    main()
