# Design contract

## Purpose

Technical decision report for selecting a non-incremental v40 experiment.

## Reading path

Single-column, answer-first report: result, evidence, diagnosis, candidate
architectures, experiment matrix, limitations, recommendation, questions.

## Visual system

- White/light reader surface with shared report tokens.
- One full-width grouped bar chart with a categorical palette.
- Exact values and audit detail are kept in spacious tables.
- No custom JavaScript, CSS, chart runtime, or image-only evidence.

## Responsive behavior

All evidence blocks use the packaged report reader. The native chart and tables
must remain readable at desktop and narrow verification widths.
