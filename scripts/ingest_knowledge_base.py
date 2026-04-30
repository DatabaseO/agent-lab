import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.config import get_settings
from app.rag.pipeline import ingest_directory

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='data/knowledge_base')
    parser.add_argument('--persist', default='data/vectorstores/default')
    parser.add_argument('--reset', action='store_true')
    args = parser.parse_args()
    print('Indexed', ingest_directory(get_settings(), args.source, args.persist, args.reset), 'chunks')
if __name__ == '__main__': main()
