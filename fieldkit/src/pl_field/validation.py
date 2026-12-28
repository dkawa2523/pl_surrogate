"""Compare fixed training recipes or evaluate the selection procedure on development cases."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import check_keys, load, partitions, save, spec_from
from .inference import Predictor, assess_prediction, assessment_masks, evaluation_inputs
from .metrics import comparison_metrics
from .observables import check_teachers
from .table import read_task
from .training import _fit_experiment, _prepare_experiment, _selection, _validation_support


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
    if plan.get("average", "case") not in ("case", "group"):
        raise ValueError("average must be case or group")
    if not isinstance(plan.get("folds"), list) or len(plan["folds"]) < 2:
        raise ValueError("cv requires at least two folds")
    if config.get("train_only"):
        raise ValueError("cv requires supervised validation, omit train_only")
    original = partitions(config, root, development=True)
    development = {r["id"]: r for r in original["train"]}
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
        partitions(_task(config, assigned), root)
        folds.append(assigned)
    groups = None
    if plan.get("average") == "group":
        if any("group" not in development[k] for k in seen):
            raise ValueError("group averaging requires group on every outer case")
        groups = {k: row["group"] for k, row in development.items() if k in seen}
    return folds, groups, [r["id"] for r in original["test"]], [k for k in development if k not in seen]


def _assess(run, label, root, rows, quantities):
    """Open outer references only after the candidate and snapshot are fixed."""
    predictor = Predictor(run, label)
    selection = predictor.info["selection"]
    regions = selection.get("masks", {})
    rules = selection.get("observations", {})
    extras = evaluation_inputs(predictor.spec, assessment_masks(rules, regions), save=False)
    cases, incomplete = {}, []
    for row in rows:
        s = predictor.sample(row, root, share=True, extra_inputs=extras)
        if s.input_history != "new":
            raise ValueError(f"{s.id}: outer input is {s.input_history}, expected a new trajectory")
        fields, meta = predictor.forward(s)
        s = s.at_outputs()
        entry, truth, active = assess_prediction(predictor.spec, s, fields, row, root, rules, regions)
        observed, missing = _validation_support(s, truth, active, selection.get("max_rmse", {}))
        if observed != quantities.keys():
            raise ValueError(f"{s.id}: outer comparison needs observations for {sorted(quantities.keys()-observed)}")
        incomplete.extend(missing)
        cases[s.id] = dict(entry, physics=meta["physics"])
    return cases, incomplete


def _run(source, plan, folder):
    config, root = read_task(source), Path(source).parent
    folds, groups, reserved, unassessed = _folds(config, plan, root)
    quantities = check_teachers(spec_from(config))
    selection = config.get("selection", {})
    scales = selection.get("scales", {}) if isinstance(selection, dict) else {}
    if not scales and len(quantities) == 1:
        scales = dict.fromkeys(quantities, 1.)
    if not isinstance(scales, dict) or scales.keys() != quantities.keys():
        raise ValueError("set common selection.scales for all CV quantities")
    compare = plan["mode"] == "compare"
    pooled, unmet = {}, {}
    summaries = []
    for number, assignment in enumerate(folds, 1):
        # Fitted options, statistics, RNG initialization and selection belong to this fold only.
        task = _task(config, assignment)
        task.update(models=deepcopy(config.get("models")), selection=deepcopy(selection))
        experiment = _prepare_experiment(task, root)
        repeated = experiment.split_summary()["repeated_validation_inputs"]
        if repeated:
            raise ValueError(f"fold {number}: repeated validation inputs {repeated}")
        split = experiment.split
        with TemporaryDirectory(dir=folder) as tmp:
            run = Path(tmp)
            fit = _fit_experiment(source, experiment, run)
            del experiment
            record = dict(train=[r["id"] for r in split["train"]], val=[r["id"] for r in split["val"]],
                          outer=[r["id"] for r in split["test"]], exclude=plan["folds"][number-1].get("exclude", []),
                          selected=fit["selected"], file=f"fold-{number}.json")
            details = {}
            for name in (fit["models"] if compare else ["procedure"]):
                unmet.setdefault(name, [])
                pooled.setdefault(name, {})
                label = name if compare else fit["selected"]
                if label is None or fit["models"][label]["unmet"]:
                    unmet[name].append(f"fold {number}: no eligible checkpoint")
                    continue
                cases, missing = _assess(run, label, root, split["test"], quantities)
                unmet[name].extend(missing)
                pooled[name].update(cases)
                order = [groups[k] for k in cases] if groups else None
                details[name] = dict(model=label, cases=cases, **comparison_metrics(cases.values(), groups=order))
            save(folder / record["file"], dict(inner=fit, outer=details))
            summaries.append(record)
    results = {}
    expected = sum(len(f["outer"]) for f in summaries)
    for name, cases in pooled.items():
        order = [groups[k] for k in cases] if groups is not None else None
        result = _selection(cases, scales, selection, unmet[name], groups=order, expected_cases=expected)
        results[name] = dict(result, assessed_cases=len(cases))
    summary = dict(stage="cross_validation", mode=plan["mode"], average=plan.get("average", "case"),
                   selection=selection, selection_scales=scales, seed=config.get("seed", 0),
                   candidates=config["models"], holdout=config.get("holdout", []), reserved=reserved,
                   unassessed=unassessed, folds=summaries, results=results)
    if groups:
        summary["groups"] = groups
    if compare:
        eligible = [name for name, entry in results.items() if not entry["unmet"]]
        summary["recommended"] = min(eligible, key=lambda name: results[name]["score"], default=None)
    return summary


def cross_validate(source, plan, out):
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
