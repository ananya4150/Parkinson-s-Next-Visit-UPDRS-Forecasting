# Private Data Policy

This project depends on private clinical source data and locally generated training artifacts.

Do not commit raw patient CSV files, processed arrays, SQLite databases, or model checkpoints to Git.

Use `local_artifacts/` for any machine-local runtime files. Keep all protected data outside the tracked source tree whenever possible.
