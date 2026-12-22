#!/usr/bin/env python3
"""Download, verify and unpack the four input files of the replication (Jensen, Kelly and Pedersen, 2023, public data).

    python data/download_data.py                 # download what is missing, check SHA-256, unpack, rename
    python data/download_data.py --verify-only   # only check files that are already in place

Layout created under --data-dir (default: this directory):
    raw/jkp_all_countries/all_countries_all_factors_monthly_vw_cap.zip
    raw/jkp_all_regions/all_regions_all_factors_monthly_vw_cap.zip
    raw/jkp_factor_details/Factor Details.xlsx
    raw/jkp_cluster_labels/Cluster Labels.csv
    extracted/jkp_all_countries/factors_monthly_vw_cap.csv     (single member of the first zip, renamed)
    extracted/jkp_all_regions/factors_monthly_vw_cap.csv       (single member of the second zip, renamed)
Every file is checked against the SHA-256 listed below (see SOURCES.md). A file that fails the check is not used.
"""
import argparse, hashlib, sys, urllib.request, zipfile
from pathlib import Path

RAW = [  # (path under raw/, URL, bytes, sha256)
    ('jkp_all_countries/all_countries_all_factors_monthly_vw_cap.zip',
     'https://data.jkpfactors.com/public/%5Ball_countries%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bvw_cap%5D.zip',
     45548226, 'c0c68ebfc6122a3b1f6e937fa2e55a55dd869b822e70399a1ae689c054f90d8e'),
    ('jkp_all_regions/all_regions_all_factors_monthly_vw_cap.zip',
     'https://data.jkpfactors.com/public/%5Ball_regions%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bvw_cap%5D.zip',
     5198181, 'e9c7f3149ad8f5ba1535e77d97435a92416a08574b6f55c5694170fcdf1c7038'),
    ('jkp_factor_details/Factor Details.xlsx',
     'https://raw.githubusercontent.com/bkelly-lab/ReplicationCrisis/master/Analysis/Factor%20Details.xlsx',
     39959, '21d313570153b9f6bff3417e9134cf22bf873c94e529ace381770ad194745ce7'),
    ('jkp_cluster_labels/Cluster Labels.csv',
     'https://raw.githubusercontent.com/bkelly-lab/ReplicationCrisis/master/GlobalFactors/Cluster%20Labels.csv',
     3207, '22c7fdd214218d1210ab9922efed59bf607538098cc06b6f2c5f326d2e6cf64b'),
]
EXTRACTED = [  # (zip under raw/, member name inside the zip, path under extracted/, bytes, sha256)
    ('jkp_all_countries/all_countries_all_factors_monthly_vw_cap.zip', '[all_countries]_[all_factors]_[monthly]_[vw_cap].csv',
     'jkp_all_countries/factors_monthly_vw_cap.csv', 191517509, 'd5e92bc956ab719b87e483f6cd24c80e34fd65b54efd8bc0d4194fa50d0951c0'),
    ('jkp_all_regions/all_regions_all_factors_monthly_vw_cap.zip', '[all_regions]_[all_factors]_[monthly]_[vw_cap].csv',
     'jkp_all_regions/factors_monthly_vw_cap.csv', 25887602, 'e12c7ea524be8f7d7ef8812c2259a5d86cdd1b36a4970454c75916e672079d1f'),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check(path, size, digest):
    """Returns 'ok', 'missing' or a message describing the mismatch."""
    if not path.exists(): return 'missing'
    if path.stat().st_size != size: return f'size {path.stat().st_size} != {size}'
    d = sha256(path)
    return 'ok' if d == digest else f'sha256 {d} != {digest}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default=str(Path(__file__).resolve().parent))
    ap.add_argument('--verify-only', action='store_true', help='do not download or unpack; only check files already in place')
    a = ap.parse_args()
    root = Path(a.data_dir); bad = 0
    for rel, url, size, digest in RAW:
        p = root / 'raw' / rel; st = check(p, size, digest)
        if st != 'ok' and not a.verify_only:
            if p.exists(): print(f'[replace] {rel}: {st}'); p.unlink()
            p.parent.mkdir(parents=True, exist_ok=True)
            print(f'[download] {url}')
            req = urllib.request.Request(url, headers={'User-Agent': 'replication-package-downloader'})
            with urllib.request.urlopen(req) as r, open(p, 'wb') as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk: break
                    f.write(chunk)
            st = check(p, size, digest)
        print(f'[{"ok" if st == "ok" else "FAIL"}] raw/{rel}' + ('' if st == 'ok' else f': {st}')); bad += st != 'ok'
    for zrel, member, rel, size, digest in EXTRACTED:
        p = root / 'extracted' / rel; st = check(p, size, digest)
        if st != 'ok' and not a.verify_only and check(root / 'raw' / zrel, *[x for x in next((r[2:] for r in RAW if r[0] == zrel))]) == 'ok':
            with zipfile.ZipFile(root / 'raw' / zrel) as z:
                names = z.namelist()
                if names != [member]: sys.exit(f'unexpected zip content in {zrel}: {names}')
                p.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, open(p, 'wb') as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk: break
                        dst.write(chunk)
            st = check(p, size, digest)
        print(f'[{"ok" if st == "ok" else "FAIL"}] extracted/{rel}' + ('' if st == 'ok' else f': {st}')); bad += st != 'ok'
    if bad: sys.exit(f'{bad} file(s) failed the check')
    print('all files verified')


if __name__ == '__main__':
    main()
