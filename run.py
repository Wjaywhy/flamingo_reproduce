# Backward-compatible entrypoint.
# For the V3 Flamingo migration, prefer: python run_flamingo_v3.py
from run_flamingo_v3 import main

if __name__ == "__main__":
    main()
