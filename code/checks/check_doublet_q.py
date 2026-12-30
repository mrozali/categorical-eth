"""Letter S5.3.1 and technical note (42). The full calculation takes L = 16, 18, 20."""
import sys
from pathlib import Path
code = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(code), str(code / "fibonacci")]
from eth_gamma_doublet import main

if __name__ == "__main__":
    main("covariance")
