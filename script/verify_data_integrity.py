#!/usr/bin/env python3
"""
script/verify_data_integrity.py
Command-Line Interface for Crossavor Dataset Integrity Verification
"""

import sys
import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.integrity import verify_dataset_integrity

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        verify_dataset_integrity(project_root=PROJECT_ROOT)
        sys.exit(0)
    except Exception as e:
        logging.error(f"INTEGRITY CHECK FAILED: {e}")
        sys.exit(1)
