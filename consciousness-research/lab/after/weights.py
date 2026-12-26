"""Use the existing verified downloader plus an instruction-only Qwen 4B entry."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'boundary'))
import download

download.sources['Q']=('Qwen/Qwen3.5-4B','-Base','','1001bb4d826a52d1f399e183466143f4da7b741b','851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a')
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(download.fetch,sys.argv[1:]))
