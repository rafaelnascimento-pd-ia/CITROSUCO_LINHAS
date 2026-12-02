# -*- coding: utf-8 -*-
"""CLI compatibility wrapper for the shared interrow generation pipeline."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.interrows import main, load_lines

if __name__ == '__main__':
    main()
