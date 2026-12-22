# Copyright 2025-2026 Sergei Sergeev
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# Commercial use requires a separate license: see COMMERCIAL-LICENSE.md
"""Check the extracted Windows installer. Standard library only. Do not execute any installer during this test."""
from pathlib import Path
import sys,hashlib
MANIFEST='6174394e5cd3dbc91754b0b48604cd108e9d840e28c43faa5e4269e8fb559e1a'
def sha(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def check(path):
    m=path/'SHA256SUMS.txt'
    if sha(m)!=MANIFEST:raise ValueError('Manifest differs from reference')
    expected={l[64:].strip():l[:64] for l in m.read_text('utf-8-sig').splitlines() if len(l.strip())>64}
    if len(expected)!=14:raise ValueError('Expected 14 files')
    results={n:(path/n).is_file() and not (path/n).is_symlink() and sha(path/n)==s for n,s in expected.items()}
    # Text guides may be revised or renamed on extraction. They are reported but do not affect the program check.
    doc=lambda n:n.lower().endswith('.txt')
    bad=[n for n,x in results.items() if not x]
    extra=sum(1 for f in path.iterdir() if f.name not in expected and f.name!=m.name and not doc(f.name))
    return dict(manifest_sha256=MANIFEST,checked=len(expected),passed=sum(results.values()),mismatches=[n for n in bad if not doc(n)],text_guides_differ=[n for n in bad if doc(n)],extra=extra)
if __name__=='__main__':
    if len(sys.argv)!=2:sys.exit('Usage: python check_installer.py folder')
    try:
        r=check(Path(sys.argv[1]))
        print(r)
        if r['mismatches'] or r['extra']:sys.exit('FAILED. Request a clean installer folder.')
        print('PASS. All program files agree with the pinned manifest.')
    except (OSError,ValueError) as ex:sys.exit('FAILED '+str(ex))
