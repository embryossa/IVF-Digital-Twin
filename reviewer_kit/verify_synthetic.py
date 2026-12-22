# Copyright 2025-2026 Sergei Sergeev
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# Commercial use requires a separate license: see COMMERCIAL-LICENSE.md
"""Validate a 24-row reviewer output using Python 3.11+ (standard library only)."""
from pathlib import Path
import csv,sys,hashlib,math
HERE=Path(__file__).resolve().parent
SCENARIOS={f'SYN-{i:02}' for i in range(1,25)}
INPUT_SHA='95e33dc143a179e0ceeb2a400f48bf9a5b7b6e150ff5af779d4b74d1028b7507'
REFS={
  'packaged':('reference_output_DT71_packaged.csv','9d81a6b25d2a602aec9e0f937d967b4fd4b1b473f6b199d54859ca863b9dc732','ba9ba44937e7f02b2213f7f9f683823c78ff41f2cdd0998f13f27fa426b66040'),
  'research':('reference_output_DT71.csv','8a9d8156fd49ea7e4895755b9c4b2f4e9ee6d7b15fcd260eb49fd245e20bb530','91704e290ce300acc58ec1b1821fbabce8893a08f3ffffe70e1e9ba1aa1ce31e')}
PROBS='BEFE_per_transfer model_range_low model_range_high cycle_probability transfer_possible_share L1_L4_per_transfer uncalibrated_probability'.split()
COUNTS='oocytes MII 2PN blastocysts good euploid'.split()
EXACT='age amh afc bmi attempt reliability'.split()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):
    data={}
    with f.open(encoding='utf-8-sig',newline='') as h:
        z=csv.DictReader(h); headers=z.fieldnames or []
        if len(headers)!=len(set(headers)):raise ValueError('Duplicate column')
        for row in z:
            k=row.get('patient_id')
            if None in row or None in row.values() or k not in SCENARIOS or k in data:raise ValueError('Unexpected, malformed or duplicate synthetic row')
            data[k]=row
    if set(data)!=SCENARIOS:raise ValueError('Expected all 24 synthetic IDs')
    return data
def validate(which,candidate):
    if sha(HERE/'synthetic_batch_DT71.csv')!=INPUT_SHA:raise ValueError('The supplied synthetic input has changed')
    name,digest,fingerprint=REFS[which];f=HERE/name
    if sha(f)!=digest:raise ValueError('Reference bytes changed')
    ref=read(f); output=read(candidate)
    deviations=[];exact=0;maxp=maxcount=0
    for k,row in ref.items():
        v=output[k]
        if row.keys()!=v.keys():raise ValueError('Unexpected columns')
        if row['model_fingerprint']!=fingerprint or v['model_fingerprint']!=fingerprint:raise ValueError('Build fingerprint mismatch with '+which)
        for col,s in row.items():
            t=v[col]
            if s==t:exact+=1;continue
            if col not in PROBS+COUNTS+EXACT or not s or not t:
                deviations.append((k,col));continue
            try:a=float(s);b=float(t)
            except ValueError:raise ValueError('Invalid number in '+k+' '+col) from None
            if not math.isfinite(b) or b<0 or (col in PROBS and b>1) or (col=='reliability' and b>100):
                raise ValueError('Number out of range in '+k+' '+col)
            delta=abs(a-b)
            if col in PROBS:maxp=max(maxp,delta)
            if col in COUNTS:maxcount=max(maxcount,delta)
            tol=.01 if col in PROBS else 1 if col in COUNTS else 0
            if col=='BEFE_per_transfer' and row['no_transfer_confirmed']=='True':tol=0
            if delta>tol+1e-12:deviations.append((k,col))
        if v['model_range_low'] and float(v['model_range_low'])>float(v['model_range_high']):raise ValueError('Reversed range')
    if deviations: raise ValueError('Differences beyond limits '+str(deviations[:16]))
    return dict(build=which,rows=len(ref),fields_unchanged=exact,max_probability_difference=maxp,max_stage_difference=maxcount,byte_identical=sha(candidate)==digest)
if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in REFS:sys.exit('Usage: python verify_synthetic.py packaged|research result.csv')
    try:print('PASS',validate(sys.argv[1],Path(sys.argv[2])))
    except (OSError,ValueError,csv.Error) as ex:sys.exit('FAILED '+str(ex))
