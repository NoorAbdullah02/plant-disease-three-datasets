# Result bundle

- `tables/`: paper-ready LaTeX tables
- `figures/`: 600-DPI PNG plus vector PDF figures
- `csv/`: machine-readable tables, split manifests, mappings, audits, and run inventory
- `preds/`: architecture predictions/logits used for paired statistics and calibration
- `logs/runs.jsonl`: signed experiment records
- `checkpoints/`: checkpoints required for Grad-CAM (plus optional architecture checkpoints)
- `protocol_metadata/`: exact PlantVillage split/leaf metadata bytes plus source URLs and SHA-256 hashes
- `experiment_setup.json`, `paper_facts.json`: exact protocol facts
- `REPORTING_GUIDE.md`: wording/interpretation constraints for the paper
- `MANIFEST.sha256`: generated only after the final audit and covers the complete result bundle
- `AUDIT_PASS.txt`: exists only after the full audit gate passes
