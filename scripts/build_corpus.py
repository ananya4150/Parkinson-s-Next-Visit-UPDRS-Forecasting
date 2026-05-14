from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rag_app.retrieval import build_official_corpus


if __name__ == "__main__":
    rows = build_official_corpus(force=True)
    print(f"Saved {len(rows)} chunks to the local official corpus index.")
