"""Use the existing verified downloader plus an instruction-only Qwen 4B entry."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'boundary'))
import download

download.sources['Q']=('Qwen/Qwen3.5-4B','-Base','','1001bb4d826a52d1f399e183466143f4da7b741b','851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a')
download.sources['R']=('Qwen/Qwen3.5-9B',None,'',None,'c202236235762e1c871ad0ccb60c8ee5ba337b9a')
download.sources['H']=('unsloth/gemma-3-12b-',None,'it',None,'9478e665381f42974aa06177b019352fb6291876')
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(download.fetch,sys.argv[1:]))
