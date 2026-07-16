# Release checklist

- [ ] `python tools/check_no_private_paths.py .`
- [ ] `python -m ruff check src tests tools environment/verify_env.py`
- [ ] `python -m pytest`
- [ ] `python -m compileall -q src tools tests`
- [ ] all shell scripts pass `bash -n`
- [ ] no model weights, media, credentials, `.env`, `paths.local.yaml` or outputs are included
- [ ] `MANIFEST.json` and archive SHA-256 generated
- [ ] README commands match CLI `--help`
- [ ] official upstream repository revisions captured after download
- [ ] stratified25 selection sidecar and manifest SHA archived with results
- [ ] training/evaluation overlap report archived
- [ ] primary and supplementary manifests never mixed
- [ ] latency comparisons use identical hardware/protocol hash
