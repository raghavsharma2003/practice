"""Compare the exact independent recoding decision with the published tests."""
from pathlib import Path
import csv,json,sys,math
for file in sys.argv[1:]:
    data=json.loads(Path(file).read_text())
    m,=data
    with (Path('review/far')/m/'tests.csv').open() as f:
        raw=list(csv.DictReader(f))
    assert len(raw)==len(data[m])==2
    for r in raw:
        g=r['group']
        ref=data[m][g]
        for k,z in [('active','active'),('r','r'),('certificate','certificate'),
                    ('min_dot','minimum_projection'),('mask_adverse','adverse_mask_count'),
                    ('joint_adverse','adverse_joint_count')]:
            assert math.isclose(float(r[k]),ref[z],rel_tol=1e-12,abs_tol=1e-12),(m,g,k,r[k],ref[z])
        assert r['robust']==str(r['ordinary']=='True' and ref['adverse_pass'])
        print('PASS',m,g,'point bound and disputed draws',r['mask_adverse'],r['joint_adverse'])
