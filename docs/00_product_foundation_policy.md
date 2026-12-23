# Product Foundation Policy

The foundation turns declared inputs and targets into fitted surrogates, saved-model predictions, and comparisons under the same evaluation conditions. A user must be able to choose a supported function, supply their own data and settings, and interpret and reuse the result without reconstructing internal schemas.

## Current product

The current numerical representation is a fixed two-dimensional field grid. Supported inputs include condition tables, declared spatial fields, geometry descriptors, and time/phase snapshots. Existing boundary, physics regularization, prediction postprocessing and diagnostic calculations have their own documented applicability. History-based models and new physical constraints remain future work.

A file format is an input encoding. Input representation, target meaning, grid, units, domain, available observations and evaluation support are separate concerns. Require only the data used by the selected operation. Full-grid table learning does not require a fabricated plasma domain or material coefficient.

## Ownership

- Data readers load declared values and references. Audit checks them without generating features or correcting data.
- Feature construction derives the declared inputs. A profile is a reusable recipe; ordered channels and fitted transformations govern numerical execution.
- Preprocessing owns splits, target/feature order, domains and train-fitted transformations.
- Models own numerical implementations and their model-specific saved state. `ModelSpec` describes actual capabilities and prediction inputs.
- Shared training execution owns one model on one fitted split, including resolved settings, updates, validation selection, physical held-out predictions and saved identity. Standalone training and comparisons use it.
- Inference restores the saved inputs and transformations. Evaluation consumes corresponding prediction/truth pairs. Visualization reads the saved case coordinates and domain.
- The CLI and ordered `steps` use the same operations. The `models` mapping names runs and binds each run to a kind. Benchmarking owns comparison conditions, tuning, selection and summaries.
- Dataset/device generation, tuned recipes, application-specific assimilation and publication figures belong to experiments and reports.

## User-visible behavior

Settings and metadata describe the computation actually performed. Missing data or explicitly unsupported settings produce errors with their setting and reason. A missing request never becomes invented synthetic input. Selected optional backends load when needed and report their real dependency failure.

Task failure, intentional skipping, unavailable diagnostics and the absence of feasible optimization candidates remain distinguishable. Undefined measurements are missing with a reason and valid-count information, rather than successful zero measurements or values formed by silently removing active points.

Artifacts use the current format. Load boundaries verify the identities relevant to the requested operation: schemas, transformations, coordinates/reference geometry, model state, split and metric support. Saved results identify their inputs, effective settings, physical units and reusable files. Historical run records remain evidence of their own execution and are separated from current executable recipes.

## Verification and extension

Use public entrypoints to check actual values, invalid requests, saved-model reuse and current configuration behavior. Distinguish executed behavior checks from real-data accuracy. Compare methods with the same cases, domains, units and aggregation, and use validation for selection before final test reporting.

Common processing should correspond to real reuse or prevent a concrete error. Reuse existing model/training/prediction lanes when adding a model. Add a new representation only with its real input, computation and metric. When removing a feature, update its registrations, callers, configuration generation, saved format, examples and checks together. Preserve meaningful numerical and scientific tests while replacing checks that merely pin an obsolete implementation.

Whole-foundation work must map all major areas and independent user routes. Keep a short record of inspected, executed and unverified work, and integrate independent user, implementation and scientific reviews before claiming completion. See [architecture](01_architecture.md), [extension guide](07_extension_guide.md) and [foundation review](foundation_review.md).
