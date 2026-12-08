"""Verify saved Phase 3 artifacts without rerunning estimation or changing its gate."""
import csv
import hashlib
import json
import math
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree
from phase2_data import ROOT,dump


def main():
    folder=ROOT/'results/p3';manifest=json.loads((folder/'run_manifest.json').read_text())
    if manifest.get('build_status')!='COMPLETE':raise RuntimeError('Phase 3 build is incomplete.')
    for name,digest in manifest['code_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Changed builder: '+name)
    for item in manifest['inputs']:
        stat=(ROOT/item['path']).stat()
        if stat.st_size!=item['bytes'] or stat.st_mtime_ns!=item['mtime_ns']:raise RuntimeError('Changed input: '+item['path'])
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.paths=[]
        def handle_starttag(self,tag,attrs):
            if tag in ('a','img'):
                self.paths.extend(v for k,v in attrs if k in ('src','href'))
    parser=Links();parser.feed((folder/'index.html').read_text(encoding='utf-8'))
    for path in parser.paths:
        if not (folder/path).is_file():raise RuntimeError('Missing gallery file: '+path)
    figures=list(folder.glob('P3_*.svg'))
    for p in figures:ElementTree.parse(p)
    targets=list(csv.DictReader((folder/'model_free_targets.csv').open(encoding='utf-8',newline='')))
    estimates=0
    for row in targets:
        if row.get('estimate'):
            if not row.get('lower') or not row.get('upper'):raise RuntimeError('Missing interval: '+str(row))
            if float(row['lower'])>float(row['upper']):raise RuntimeError('Reversed interval.')
            if not all(math.isfinite(float(row[k])) for k in ('estimate','lower','upper')):raise RuntimeError('Nonfinite estimate.')
            estimates+=1
        if row.get('causal_use_authorized')!='False':raise RuntimeError('Unsupported causal target.')
    gate=json.loads((folder/'placebo_gate.json').read_text())
    if (manifest['status']=='PASS')!=gate['passed']:raise RuntimeError('Manifest and placebo gate disagree.')
    dump(folder/'build_smoke.json',dict(status='PASS',source_hashes_match=True,inputs_unchanged=True,
        gallery_links_valid=True,svg_figures=len(figures),target_rows=len(targets),finite_estimates_with_intervals=estimates,
        placebo_gate_passed=gate['passed'],interpretation='Artifact checks passed; this does not override the research placebo gate.'))
    print('Phase 3 saved artifacts: PASS; placebo gate remains '+str(gate['passed']))


if __name__=='__main__':main()
