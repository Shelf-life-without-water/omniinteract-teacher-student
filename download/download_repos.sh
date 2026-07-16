#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

clone_or_update minicpmo_demo https://github.com/OpenBMB/MiniCPM-o-Demo.git main "$WORKSPACE/repos/MiniCPM-o-Demo"
clone_or_update minicpmo_family https://github.com/OpenBMB/MiniCPM-o.git main "$WORKSPACE/repos/MiniCPM-o" true
clone_or_update omniinteract https://github.com/Lucky-Lance/OmniInteract.git main "$WORKSPACE/repos/OmniInteract"
clone_or_update full_duplex_bench https://github.com/DanielLin94144/Full-Duplex-Bench.git main "$WORKSPACE/repos/Full-Duplex-Bench"
clone_or_update humdial_fdbench https://github.com/ASLP-lab/HumDial-FDBench.git main "$WORKSPACE/repos/HumDial-FDBench"
clone_or_update dave https://github.com/gorjanradevski/dave.git main "$WORKSPACE/repos/DAVE"
clone_or_update daily_omni https://github.com/Lliar-liar/Daily-Omni.git main "$WORKSPACE/repos/Daily-Omni"
clone_or_update futureomni https://github.com/OpenMOSS/FutureOmni.git main "$WORKSPACE/repos/FutureOmni" true
clone_or_update relays2s https://github.com/mailong25/relays2s.git main "$WORKSPACE/repos/RelayS2S" true
clone_or_update vllm_omni_pr3907 https://github.com/vllm-project/vllm-omni.git refs/pull/3907/head "$WORKSPACE/repos/runtime/vllm-omni-pr3907" true

python - "$WORKSPACE" <<'PY'
import json, subprocess, sys
from pathlib import Path
w=Path(sys.argv[1]); rows={}
for p in sorted((w/'repos').rglob('.git')):
    repo=p.parent
    try:
        rows[str(repo.relative_to(w))]={
            'url': subprocess.check_output(['git','-C',str(repo),'remote','get-url','origin'],text=True).strip(),
            'commit': subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
            'dirty': bool(subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()),
        }
    except Exception as e:
        rows[str(repo.relative_to(w))]={'error':repr(e)}
out=w/'provenance'/'upstream_repos.resolved.json'
out.write_text(json.dumps(rows,indent=2,sort_keys=True),encoding='utf-8')
print(out)
PY
