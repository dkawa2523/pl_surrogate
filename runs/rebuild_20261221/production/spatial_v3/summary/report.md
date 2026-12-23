# GEC-CCP validation winners

Each size, model and axis uses its own lowest validation objective across seeds 411, 412 and 413.
Equal objectives prefer the smaller seed. Quality and R2 are held-out reporting metrics.
SD is the population standard deviation over the three validation values.

## interp

| Cases | Model | Seed | Effective seed | Validation | Validation mean | SD | Test quality | Test R2 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 78 | global_mlp | 413 | 414 | 0.400843 | 0.462654 | 0.0448522 | 0.06213472967625422 | 0.9153639760079844 |
| 78 | deeponet_pod | 413 | 414 | 0.180098 | 0.181942 | 0.00136294 | 0.004699540798040593 | 0.9957492481318373 |
| 78 | fno | 412 | 413 | 0.0572871 | 0.0593248 | 0.00172029 | 0.001142320561448287 | 0.9987907039270518 |

## extrap

| Cases | Model | Seed | Effective seed | Validation | Validation mean | SD | Test quality | Test R2 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 78 | global_mlp | 411 | 413 | 3.41237 | 3.55609 | 0.184633 | 1.4611722425317082 | 0.3294353539972652 |
| 78 | deeponet_pod | 412 | 414 | 3.29686 | 3.3153 | 0.0188001 | 1.4328728208326114 | 0.30811060106781657 |
| 78 | fno | 413 | 415 | 3.17944 | 3.22925 | 0.0384046 | 1.430941875287487 | 0.32036683290811874 |
