# Source notes

## Question

Without adding COMSOL teacher labels or PDE residual constraints, what bold and
falsifiable change could improve individual-coil height response beyond v38/v39?

## Local evidence

- `uno_exact_source_em_bottleneck_v39/evaluation_summary.json`
- `uno_exact_source_em_bottleneck_v39/internal_metrics.csv`
- `uno_exact_source_em_bottleneck_v39/external_response_metrics.csv`
- `run_icp_exact_source_em_bottleneck_v39.py`

The controlling result is the mismatch between internal pair response gain near
one and external differential-height gain of 0.34-0.41, with direction cosine
above 0.99.

## Primary literature checked

- Chen et al., Neural Ordinary Differential Equations:
  https://arxiv.org/abs/1806.07366
- Kovachki et al., Neural Operator:
  https://www.jmlr.org/papers/v24/21-1524.html
- Li et al., Geometry-Informed Neural Operator:
  https://arxiv.org/abs/2309.00583
- Kissas et al., Learning Operators with Coupled Attention:
  https://www.jmlr.org/papers/v23/21-1521.html
- Lu et al., DeepONet:
  https://www.nature.com/articles/s42256-021-00302-5
- Liu et al., Adaptive Coordinate Transforms for Neural Operators:
  https://arxiv.org/abs/2605.06203

The proposed geometry-path and local-frame models are new combinations for this
repository; literature support establishes the component ideas, not success on
this ICP dataset.

## Chart contract

- Analytical question: did v39 improve the magnitude of unseen height response?
- Takeaway: no; all models preserve direction but reproduce less than half of
  the COMSOL change magnitude.
- Family: comparison; grouped bar.
- Data: six reviewed rows, three models by two height cases.
- Axis: model on x, response gain on y, case as the meaningful second category.
- Scale: zero baseline, ideal value described as 1.0.
- Palette: categorical two-case palette; model identity remains on the x axis.
- Delivery: native chart inside the portable HTML report.

## Report structure map

The technical report includes technical summary, visual evidence, scope and
definitions, model specifications, experimental design, limitations and
robustness, recommended next steps, and further questions. No required section
was omitted.
