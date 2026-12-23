# GEC-CCP validation winners

Each size, model and axis uses its own lowest validation objective across seeds 411, 412 and 413.
Equal objectives prefer the smaller seed. Quality and R2 are held-out reporting metrics.
SD is the population standard deviation over the three validation values.

## interp

| Cases | Model | Seed | Effective seed | Validation | Validation mean | SD | Test quality | Test R2 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 27 | global_mlp | 412 | 413 | 0.55863 | 0.597496 | 0.030514 | 0.07278972075349883 | 0.9159381878880548 |
| 27 | global_resmlp | 412 | 413 | 0.324554 | 0.35183 | 0.0279699 | 0.02543679293902945 | 0.9656595292969203 |
| 27 | global_densemlp | 413 | 414 | 0.379649 | 0.474403 | 0.0851772 | 0.07230435516720415 | 0.881832388974614 |

## extrap

| Cases | Model | Seed | Effective seed | Validation | Validation mean | SD | Test quality | Test R2 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 27 | global_mlp | 411 | 413 | 3.27333 | 3.34333 | 0.0503985 | 1.3012475135635275 | 0.364750006635856 |
| 27 | global_resmlp | 411 | 413 | 3.37196 | 3.48065 | 0.138125 | 1.3910167857616518 | 0.2733399808067163 |
| 27 | global_densemlp | 413 | 415 | 3.46555 | 3.57351 | 0.0930015 | 1.4293524345421853 | 0.24863776072193225 |
