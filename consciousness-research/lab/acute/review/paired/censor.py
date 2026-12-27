"""Check that the incongruent tokenizer flags never matter for these sampled IDs."""
from role_math import special_ids
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from model import tokenizer,root
for m in 'RH':
    x=np.load('order_inputs/'+m+'.npz')['ids']
    original=set(tokenizer(m,1).all_special_ids)
    alternate=set(special_ids(root/(m+'1')/'tokenizer.json'))
    assert np.array_equal(np.isin(x,list(original)),np.isin(x,list(alternate)))
    print(m,'disagreement outside observed IDs',sorted(original^alternate))
