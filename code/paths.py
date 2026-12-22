"""Central path configuration.

FLOOR_DATA : directory holding raw/ and extracted/ (default: <package>/data)
FLOOR_OUT  : directory under which results/ and output/ are written (default: <package>)
FLOOR_PSEUDO=1 : the data are the synthetic stand-ins; assertions that only hold for the real data are skipped.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get('FLOOR_DATA', ROOT / 'data'))
OUTROOT = Path(os.environ.get('FLOOR_OUT', ROOT))
RES = OUTROOT / 'results'
TAB = OUTROOT / 'output' / 'tables'
FIG = OUTROOT / 'output' / 'figures'
PSEUDO = os.environ.get('FLOOR_PSEUDO', '0') == '1'
for _d in (RES / 'real', RES / 'sim', RES / 'tstat_inputs', TAB, FIG):
    _d.mkdir(parents=True, exist_ok=True)
