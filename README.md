# bassforge
AI-generated deep house and bass-test samples for the 1010music Blackbox, trained on the DGX Spark

## Training data

Licence-safe dataset tooling lives in `bassforge/dataset/` and `scripts/dataset/`; audio stays in
`~/bassforge-data` on the Spark, never in git. Every source with its licence and sha256 is in
`data/manifest.csv`, CC-BY credits in `data/CREDITS.md`. The plan and the commands are in
`docs/training-plan.md`.
