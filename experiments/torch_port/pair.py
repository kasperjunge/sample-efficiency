"""Keep the original paired training command available."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E029.run import compare, main

__all__ = ["compare", "main"]

if __name__ == "__main__":
    main()
