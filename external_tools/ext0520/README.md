# Benchmark and saved-result comparison

Run a current benchmark configuration through the public CLI:

```powershell
.\.venv-torch\Scripts\python -m plasma_surrogate benchmark run --config configs/foundation/benchmark_gec_table.yaml
```

Compare saved runs with `scripts/compare_selected_models.py --config compare.yaml`.
Paths in the following configuration are relative to that YAML file:

```yaml
compare:
  output_dir: comparison
  objective_metric: auto_primary
  objective_mode: auto
  require_same_input_mode: false
  rows:
    - name: condition baseline
      model_id: global_resmlp
      leaderboard_csv: runs/model_a/leaderboard.csv
    - name: spatial model
      model_id: ffno
      leaderboard_csv: runs/model_b/leaderboard.csv
```

Each leaderboard must retain its current manifest, resolved evaluation settings,
task specification and split/schema artifacts. The comparison rejects invalid or
missing required metrics and mismatched targets, units, test cases, grid, region
or score definitions. It records the checked conditions beside the ranked CSV.
Retained prediction pairs are validated and their truths/domains compared when
available. Without them, the result explicitly reports metadata-only evidence;
it does not establish that historical raw teacher bytes are unchanged.

The previous ext0520 fixture generator has been retired because its source
fixtures and configuration format are no longer supported. Existing generated
inputs and completed scientific records are retained as records. Current model
and input checks are described in [the product guide](../../README_mainline.md).

