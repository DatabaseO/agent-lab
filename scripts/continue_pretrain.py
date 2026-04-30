import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.training.continue_pretrain import train

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/continue_pretrain.yaml')
    parser.add_argument('--dry-run', action='store_true', default=True)
    parser.add_argument('--no-dry-run', dest='dry_run', action='store_false')
    args = parser.parse_args()
    train(args.config, dry_run=args.dry_run)
if __name__ == '__main__': main()
