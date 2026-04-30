import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.training.dataset_builder import build_sft_from_traces, build_continue_pretrain_corpus

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', default='data/runs')
    parser.add_argument('--out', default='data/datasets/sft_from_traces.jsonl')
    parser.add_argument('--corpus-source', default=None)
    args = parser.parse_args()
    n = build_continue_pretrain_corpus(Path(args.corpus_source), Path(args.out)) if args.corpus_source else build_sft_from_traces(Path(args.runs), Path(args.out))
    print(f'Wrote {n} examples to {args.out}')
if __name__ == '__main__': main()
