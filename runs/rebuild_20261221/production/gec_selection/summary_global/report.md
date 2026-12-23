# GEC-CCP validation winners

Each size, model and axis uses its own lowest validation objective across seeds 411, 412 and 413.
Equal objectives prefer the smaller seed. Quality and R2 are held-out reporting metrics.
SD is the population standard deviation over the three validation values.

## interp

| Cases | Model | Seed | Effective seed | Validation | Validation mean | SD | Test quality | Test R2 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 27 | global_mlp | 412 | 413 | 0.55863 | 0.597496 | 0.030514 | 0.07278972075349883 | 0.9159381878880548 |
| 54 | global_mlp | 411 | 412 | 0.478596 | 0.558821 | 0.0576288 | 0.048456658804995334 | 0.9055159383608049 |
| 78 | global_mlp | 411 | 412 | 0.426608 | 0.488016 | 0.0455007 | 0.06984640389115764 | 0.8914792424140473 |

## extrap

| Cases | Model | Seed | Effective seed | Validation | Validation mean | SD | Test quality | Test R2 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 27 | global_mlp | 411 | 413 | 3.27333 | 3.34333 | 0.0503985 | 1.3012475135635275 | 0.364750006635856 |
| 54 | global_mlp | 412 | 414 | 3.33841 | 3.65073 | 0.257554 | 1.5029736430477352 | 0.25757032940158514 |
| 78 | global_mlp | 411 | 413 | 3.81546 | 3.87755 | 0.0573205 | 1.651725039052156 | 0.17997627578024522 |
