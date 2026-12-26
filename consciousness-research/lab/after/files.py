"""Read a raw worker JSON-lines file or its byte-preserving compressed archive."""
from pathlib import Path
import gzip

def open_log(path):
    path=Path(path)
    if path.is_file():return path.open()
    return gzip.open(str(path)+'.gz','rt',encoding='utf-8')
