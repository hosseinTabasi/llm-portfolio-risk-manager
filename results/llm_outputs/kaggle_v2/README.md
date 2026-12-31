# Archived Kaggle test outputs

Contains the verified merged JSONL results and run metadata for e1-frozen-1, e2-e4-e6-frozen-1,
e4-noise-1, and e6-fomc-1. Original files under runners/kaggle were not changed.

Verify archived files from this directory: sha256sum -c SHA256SUMS

Restore a result file with gzip -dc: for example,
gzip -dc e1-frozen-1/results/e1_qwen3-8b.jsonl.gz > /tmp/e1_qwen3-8b.jsonl
manifest.json records both original and compressed SHA-256 hashes and record counts.
Duplicate session downloads and the model/data bundles are not included.
