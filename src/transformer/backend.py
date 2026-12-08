import os
import tempfile
from pathlib import Path

CUDA_STORAGE_DIR = Path(r"E:\huggingface\wikipedia")
if CUDA_STORAGE_DIR.is_dir():
    CUDA_TEMP_DIR = CUDA_STORAGE_DIR / "temp"
    CUDA_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(CUDA_TEMP_DIR)
    os.environ["TMP"] = str(CUDA_TEMP_DIR)
    tempfile.tempdir = str(CUDA_TEMP_DIR)
    os.environ["CUPY_CACHE_DIR"] = str(CUDA_STORAGE_DIR / "cupy_cache")

import cupy as cp
import numpy as np
