"""Compare fixed training recipes or evaluate the selection procedure on development cases."""

from pathlib import Path
from tempfile import TemporaryDirectory

from . import training
from .data import CaseBuffer, FilePath, check_keys, load, partitions, save, spec_from
from .inference import Predictor, assessment_masks, assessment_reference, evaluation_inputs, validate_case
from .metrics import averaging_groups, comparison_metrics
from .observables import check_teachers
from .table import read_task


def _task(config, assignment):
    # The temporary test partition is the outer block. Original test rows never enter it.
    return dict(config, cases=[dict(row, split=assignment.get(row["id"], "train"))
                               for row in config["cases"]
                               if row["split"] != "test" and assignment.get(row["id"]) != "exclude"])


def _folds(config, plan, root):
    """Validate all assignments and label ownership before fitting the first fold."""
    check_keys(plan, {"mode", "folds", "average"}, "cv")
    if plan.get("mode") not in ("compare", "procedure"):
        raise ValueError("cv mode must be compare or procedure")
    if not isinstance(plan.get("folds"), list) or len(plan["folds"]) < 2:
        raise ValueError("cv requires at least two folds")
    if config.get("train_only"):
        raise ValueError("cv requires supervised validation, omit train_only")
    original = partitions(config, root, development=True)
    development = {r["id"]: r for r in original["train"]}
    inner_average = config.get("selection", {}).get("average", "case")
    seen, folds = set(), []
    for i, fold in enumerate(plan["folds"], 1):
        check_keys(fold, {"val", "outer", "exclude"}, f"fold {i}")
        assigned = {}
        for role in ("val", "outer", "exclude"):
            ids = fold.get(role, [])
            if not isinstance(ids, list) or (not ids and role != "exclude"):
                raise ValueError(f"fold {i}: supply {role} as case IDs")
            for key in ids:
                if not isinstance(key, str) or key not in development:
                    raise ValueError(f"fold {i}: {key} is not a development case")
                if key in assigned or (role == "outer" and key in seen):
                    raise ValueError(f"fold {i}: duplicate assignment of {key}")
                if role != "exclude" and not development[key].get("truth"):
                    raise ValueError(f"fold {i}: {role} case {key} requires truth")
                assigned[key] = "test" if role == "outer" else role
        seen.update(fold["outer"])
        split = partitions(_task(config, assigned), root)
        folds.append((assigned, averaging_groups(split["val"], inner_average)))
    groups = averaging_groups((r for k, r in development.items() if k in seen), plan.get("average", inner_average))
    return folds, groups, [r["id"] for r in original["test"]], [k for k in development if k not in seen]


def _outer_cases(predictor, features, root, rows, quantities, buffer):
    """Materialize the shared physical inputs and scoring support after inner selection."""
    selection = predictor.info["selection"]
    regions = selection.get("masks", {})
    rules = selection.get("observations", {})
    # Selection masks become "active" once. Observation masks still apply to each prediction.
    required = features | evaluation_inputs(predictor.spec, assessment_masks(rules, {}), save=False)
    extras = required | assessment_masks({}, regions)
    for row in rows:
        s = predictor.sample(row, root, share=True, extra_inputs=extras)
        if s.input_history != "new":
            raise ValueError(f"{s.id}: outer input is {s.input_history}, expected a new trajectory")
        output = s.at_outputs()
        truth, active, refs, digest = assessment_reference(predictor.spec, output, row, root, regions, rules)
        observed, later, missing = training.validation_support(
            output, truth, active, selection.get("max_rmse", {}), predictor.spec.get("teachers", {}))
        if observed != quantities.keys():
            raise ValueError(f"{s.id}: outer comparison needs observations for {sorted(quantities.keys()-observed)}")
        if buffer is not None:
            # Only narrow the inputs after matching the complete trajectory.
            s.raw = buffer.keep({k: v for k, v in s.raw.items() if k in required})
            s.domains = buffer.keep(s.domains)
            truth, active = buffer.keep(truth), buffer.keep(active)
        yield s, truth, active, refs, digest, later, missing


def _assess(run, labels, features, root, rows, quantities):
    """Reuse one outer fold for comparison. Stream rows when only one predictor is needed."""
    data = None
    incomplete, forecasts = [], set()
    for index, (name, label) in enumerate(labels.items()):
        predictor = Predictor(run, label)
        if data is None:
            buffer = CaseBuffer() if len(labels) > 1 else None
            data = _outer_cases(predictor, features, root, rows, quantities, buffer)
            if buffer is not None:
                data = list(data)
        rules = predictor.info["selection"].get("observations", {})
        cases = {}
        for s, truth, active, refs, digest, later, missing in data:
            if index == 0:
                forecasts.update(later)
                incomplete.extend(missing)
            else:
                s = predictor._view(s)
            entry = validate_case(predictor.model, s, predictor.spec, predictor.stats, truth, rules,
                                  regions=active, references=refs)
            cases[s.id] = dict(entry, reference_digest=digest)
        gaps = training.prediction_gaps(predictor.model.options, quantities, forecasts)
        del predictor
        yield name, cases, incomplete + gaps


def _run(source, plan, folder):
    config, root = read_task(source), Path(source).parent
    selection = config.get("selection", {})
    if not isinstance(selection, dict):
        raise ValueError("selection: expected object")
    folds, groups, reserved, unassessed = _folds(config, plan, root)
    quantities = check_teachers(spec_from(config))
    scales = selection.get("scales", {})
    if not scales and len(quantities) == 1:
        scales = dict.fromkeys(quantities, 1.)
    if not isinstance(scales, dict) or scales.keys() != quantities.keys():
        raise ValueError("set common selection.scales for all CV quantities")
    compare = plan["mode"] == "compare"
    pooled, unmet = {}, {}
    summaries = []
    for number, (assignment, inner_groups) in enumerate(folds, 1):
        # Fitted options, statistics, RNG initialization and selection belong to this fold only.
        experiment = training.prepare_experiment(_task(config, assignment), root, groups=inner_groups)
        if experiment.repeated:
            raise ValueError(f"fold {number}: repeated validation inputs {experiment.repeated}")
        split = experiment.split
        with TemporaryDirectory(dir=folder) as tmp:
            run = Path(tmp)
            fit = training.fit_experiment(source, experiment, run)
            del experiment
            record = dict(train=[r["id"] for r in split["train"]], val=[r["id"] for r in split["val"]],
                          outer=[r["id"] for r in split["test"]], exclude=plan["folds"][number-1].get("exclude", []),
                          selected=fit["selected"], file=f"fold-{number}.json")
            details, labels, features = {}, {}, set()
            for name in (fit["models"] if compare else ["procedure"]):
                unmet.setdefault(name, [])
                pooled.setdefault(name, {})
                label = name if compare else fit["selected"]
                if label is None or fit["models"][label]["unmet"]:
                    unmet[name].append(f"fold {number}: no eligible checkpoint")
                    continue
                labels[name] = label
                features.update(fit["models"][label]["features"])
            for name, cases, missing in _assess(run, labels, features, root, split["test"], quantities):
                unmet[name].extend(f"fold {number}: {reason}" for reason in missing)
                pooled[name].update(cases)
                details[name] = dict(model=labels[name], cases=cases, **comparison_metrics(cases, groups=groups))
            save(folder / record["file"], dict(inner=fit, outer=details))
            summaries.append(record)
    results = {}
    expected = sum(len(f["outer"]) for f in summaries)
    for name, cases in pooled.items():
        result = training.selection_result(
            cases, scales, selection, unmet[name], groups=groups, expected_cases=expected
        )
        results[name] = dict(result, assessed_cases=len(cases))
    summary = dict(stage="cross_validation", mode=plan["mode"], average="group" if groups else "case",
                   selection=selection, selection_scales=scales, seed=config.get("seed", 0),
                   candidates=config["models"], holdout=config.get("holdout", []), reserved=reserved,
                   unassessed=unassessed, folds=summaries, results=results)
    if groups:
        summary["groups"] = groups
    if compare:
        eligible = (name for name, entry in results.items() if not entry["unmet"])
        summary["recommended"] = min(eligible, key=lambda name: training.selection_rank(results[name]), default=None)
    return summary


def cross_validate(source: FilePath, plan: FilePath, out: FilePath):
    """Assess explicit folds without opening the original test labels or publishing a fitted model."""
    destination = Path(out)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "cv"
        folder.mkdir()
        summary = _run(source, load(plan), folder)
        save(folder / "summary.json", summary)
        folder.rename(destination)
    return summary
