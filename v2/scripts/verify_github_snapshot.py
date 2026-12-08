"""Check the staged backup includes raw LFS pointers and exact frozen source bytes."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'v2'


def git(*args, data=None):
    return subprocess.check_output(['git', *args], cwd=REPO, input=data)


def main():
    names = git('ls-files', '-z').decode().split('\0')
    names = [p for p in names if p]
    rows = git('cat-file', '--batch-check=%(objectname) %(objecttype) %(objectsize)',
               data=('\n'.join(':' + p for p in names) + '\n').encode()).decode().splitlines()
    large = [p for p, row in zip(names, rows) if int(row.rsplit(' ', 1)[-1]) >= 100 * 1024**2]
    if large:
        raise RuntimeError('Files over GitHub regular-blob size: ' + repr(large))
    patterns = [re.compile(rb'gh[pousr]_[A-Za-z0-9]{36,}'),
                re.compile(rb'github_pat_[A-Za-z0-9_]{50,}'),
                re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')]
    findings = []
    for relative in names:
        path = REPO / relative
        if not path.is_file() or path.stat().st_size > 20 * 1024**2 or path.suffix.lower() in ('.pt', '.zip', '.parquet', '.npz', '.png', '.pdf'):
            continue
        content = path.read_bytes()
        if any(pattern.search(content) for pattern in patterns):
            findings.append(relative)
    if findings:
        raise RuntimeError('Credential-like content requires inspection in: ' + repr(findings))
    raw = []
    checksums = {}
    for line in (ROOT / 'docs/raw_checksums.txt').read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        checksums[name.lstrip('*').replace('\\', '/')] = checksum
    for path in sorted((ROOT / 'data/raw').rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(REPO).as_posix()
        pointer = git('show', ':' + relative).decode()
        if not pointer.startswith('version https://git-lfs.github.com/spec/v1\n'):
            raise RuntimeError('Raw dataset is not an LFS pointer: ' + relative)
        size = int(re.search(r'^size (\d+)$', pointer, re.M)[1])
        oid = re.search(r'^oid sha256:([a-f0-9]{64})$', pointer, re.M)[1]
        if size != path.stat().st_size:
            raise RuntimeError('Raw pointer size mismatch: ' + relative)
        if oid != checksums[path.relative_to(ROOT / 'data/raw').as_posix()]:
            raise RuntimeError('Raw LFS content differs from the original checksum: ' + relative)
        raw.append(dict(path=relative, bytes=size, sha256=oid))
    sources = []
    for phase in ('p0/restart', 'p1', 'p2', 'p3', 'p4'):
        manifest = json.loads((ROOT / 'results' / phase / 'run_manifest.json').read_text())
        for relative, expected in manifest.get('code_sha256', {}).items():
            staged = git('show', ':v2/' + relative.replace('\\', '/'))
            if hashlib.sha256(staged).hexdigest() != expected:
                raise RuntimeError('Staged source hash differs from frozen manifest: ' + relative)
            sources.append(relative)
    raw_expected = json.loads((ROOT / 'results/audit_p0_p4/integrity.json').read_text())['raw_files']
    if len(raw) != len(raw_expected):
        raise RuntimeError('The staged raw file inventory differs from the audit.')
    report = dict(status='PASS', staged_files=len(names), raw_lfs_files=raw,
                  frozen_source_hash_checks=len(sources), credentials_detected=False,
                  large_regular_git_blobs=large)
    path = ROOT / 'results/audit_p0_p4/github_snapshot_check.json'
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'raw_lfs_files'}, indent=2))


if __name__ == '__main__':
    main()
