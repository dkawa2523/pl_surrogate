"""Optional, read-only preparation of evidence for a user-chosen adviser."""

from copy import deepcopy
from math import isfinite

from .design import can_rank_designs


def _label(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty label or question")
    return value


def _unit(value):
    return None if value is None else _label(value)


def _number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("expected a finite summary statistic")
    return value


def _candidate(model, default_features=None):
    item = {
        "kind": _label(model["kind"]),
        "features": [_label(k) for k in model.get("features", default_features)],
    }
    if "training" in model:
        item["training"] = _label(model["training"])
    if "epoch" in model:
        item["epoch"] = _number(model["epoch"])
    return item


def _training(summary):
    if summary["train_only"] is not True or summary["selected"] is not None:
        raise ValueError("expected training without validation or selection")
    return {
        "train_only": True,
        "selected": None,
        "counts": {"train": _number(summary["counts"]["train"])},
        "models": {_label(k): _candidate(v) for k, v in summary["models"].items()},
        "interpretation": "訓練のみ。検証と選定は未実施で、反復学習の epoch は最終時点。精度や優劣は不明。",
        "next": "候補名を指定して予測し、訓練と独立した参照が届いたら score で誤差を確かめる。",
    }


def _validation(summary):
    selected = summary["selected"]
    if selected is not None:
        _label(selected)
    models = {}
    measurements = {}
    for name, model in summary["models"].items():
        metrics = {}
        for target, values in model["metrics"].items():
            metrics[_label(target)] = {
                "unit": _unit(values["unit"]),
                **{k: _number(values[k]) for k in ("rmse", "mae", "max_abs")},
                **{k: _number(values[k]) for k in ("coverage", "count", "expected", "omitted_cases", "missing_cases")
                   if values.get(k) is not None},
            }
        measurements[name] = metrics
        models[_label(name)] = {
            **_candidate(model, summary["features"]),
            "score": _number(model["score"]),
            "metrics": metrics,
            "unmet": [_label(k) for k in model.get("unmet", [])],
        }
        if "selection_metrics" in model:
            models[name]["selection_rmse"] = {
                _label(k): _number(v["rmse"]) for k, v in model["selection_metrics"].items()
            }
        if "selection_scales" in model:
            models[name]["selection_scales"] = {
                _label(k): _number(v) for k, v in model["selection_scales"].items()
            }
        if "observation_errors" in model:
            models[name]["observation_errors"] = {
                _label(k): {
                    "unit": _unit(v["unit"]),
                    "max_abs": None if v["max_abs"] is None else _number(v["max_abs"]),
                    "incomplete": _number(v["incomplete"]),
                    "limit": _number(summary["selection"]["observations"][k]["max_abs"]),
                }
                for k, v in model["observation_errors"].items()
            }

    masks = {
        _label(k): {"truth": _label(v["truth"])} if isinstance(v, dict) else _label(v)
        for k, v in summary.get("selection", {}).get("masks", {}).items()
    }
    average = summary.get("selection", {}).get("average", "case")
    if average not in ("case", "group"):
        raise ValueError("invalid validation average")
    scope = ""
    if summary.get("selection_inputs") == "new":
        scope = ("selection_rmse、score、RMSE 上限は訓練にない検証入力の採点域のみ。"
                 "metrics と個別の欠測・観測・物理残差の確認は検証全件。")
    if selected is None:
        withheld = summary.get("selection_withheld")
        return {
            "selected": None,
            "average": average,
            "models": models,
            "selection_masks": masks,
            "interpretation": ("訓練にない入力で検証できていない量があるため、自動選定を保留。" if withheld else
                               "検証基準を満たす候補なし。") + scope,
            "next": ("各選定量に訓練にない入力の参照を用意し、保留データを選定に使わない。" if withheld else
                     "基準を満たさない物理量と領域を検討し、保留データを選定に使わない。"),
        }
    # A low aggregate score can hide larger errors in one physical field.
    chosen = measurements[selected]
    units = {k: m["unit"] for k, m in chosen.items()}
    for metrics in measurements.values():
        if {k: m["unit"] for k, m in metrics.items()} != units:
            raise ValueError("models must share validation targets and units")
    tradeoffs = []
    for key, values in chosen.items():
        for metric in ("rmse", "max_abs"):
            scores = {name: _number(row[key][metric]) for name, row in measurements.items()}
            best = min(scores, key=scores.__getitem__)
            if scores[best] < scores[selected]:
                tradeoffs.append(
                    {
                        "target": key,
                        "unit": values["unit"],
                        "metric": metric,
                        "alternative": best,
                        "selected": scores[selected],
                        "alternative_value": scores[best],
                    }
                )
    return {
        "selected": selected,
        "average": average,
        "selection_masks": masks,
        "counts": {k: _number(summary["counts"][k]) for k in ("train", "val")},
        "features": [_label(k) for k in summary["features"]],
        "models": models,
        "tradeoffs": tradeoffs,
        "interpretation": ("metrics と tradeoffs は各教師の有効な検証域。線上の教師なら線上の精度。"
                           "score は selection_rmse があればその領域の値を使い、量別 RMSE を選定尺度で割った平均。") + scope,
        "next": (
            "選定モデルが個別指標で劣る量を特定し、その量に必要な許容差と比較する。"
            if tradeoffs
            else "選定法の差と特徴の寄与を区別する対照試験を組む。"
        )
        + "同じ分割と計算予算で一要因だけ変える。保留の結果を選定に使わない。",
    }


def _design(summary):
    # Compare margins within each constraint. Different limits can use unrelated units.
    counts = {}
    nearest = {}
    examples = {}
    outside_example = None
    partial = None
    source: dict[str, str | bool | None] = {}
    if "model" in summary:
        source["model"] = _label(summary["model"])
    if "selected" in summary:
        selected = summary["selected"]
        source["selected"] = None if selected is None else _label(selected)
    for key in ("train_only", "physics_skipped"):
        if key in summary:
            if type(summary[key]) is not bool:
                raise ValueError(f"expected a boolean for {key}")
            source[key] = summary[key]
    ranked = can_rank_designs(summary)
    best = _label(summary["best"]) if ranked and summary.get("best") is not None else None
    front = [_label(k) for k in summary["front"]] if ranked else []
    focus = set(front[:5]) | {best}
    for row in summary["candidates"]:
        status = _label(row["status"])
        counts[status] = counts.get(status, 0) + 1
        cid = _label(row["id"])
        item = {
            "id": cid,
            "status": status,
            "complete": row.get("score") is not None and not row.get("reasons"),
            "objectives": [_number(v) for v in row.get("objectives", [])],
            "margins": {_label(k): _number(v) for k, v in row.get("margins", {}).items()},
            "outside": [_label(k) for k in row.get("outside", [])],
            "worst": {
                _label(k): {"value": _number(v["value"]), "unit": _unit(v["unit"])}
                for k, v in row.get("worst", {}).items()
            },
        }
        if "feasibility" in row:
            item["feasibility"] = _label(row["feasibility"])
        if status == "unvalidated" and counts[status] == 1:
            focus.add(cid)
        if row.get("individual_unavailable"):
            # Keep design paths and raw error messages out of the briefing.
            item["individual_unavailable_count"] = len(row["individual_unavailable"])
            for key in ("joint_input_changed", "identifiable"):
                if row.get(key) is not None and type(row[key]) is not bool:
                    raise ValueError(f"expected a boolean or null for {key}")
                item[key] = row.get(key)
        for k, point in row.get("worst", {}).items():
            if "margin_upper_bound" in point:
                item["worst"][k]["margin_upper_bound"] = _number(point["margin_upper_bound"])
                item["margins"].pop(k, None)
        if row.get("reasons") and (
            partial is None or (status == "infeasible" and partial[1]["status"] != status)
        ):
            partial = cid, item
        if item["outside"] and outside_example is None:
            outside_example = cid
            focus.add(cid)
        if cid in focus:
            examples[cid] = item
        for key, margin in item["margins"].items():
            if key not in nearest or abs(margin) < abs(nearest[key]["margins"][key]):
                nearest[key] = item

    for item in nearest.values():
        examples[item["id"]] = item
    if partial is not None:
        cid, item = partial
        examples[cid] = item
    notes = ""
    if source.get("train_only"):
        notes += "使用モデルの検証と選定は未実施。予測順位は付けず、制約適否は feasibility を参照。"
    elif not ranked:
        notes += "選定モデルによる探索を確認できないため、予測順位は使用しない。"
    if source.get("physics_skipped"):
        notes += "探索時の物理残差の検算は省略。"
    if any("joint_input_changed" in item for item in examples.values()):
        notes += ("joint_input_changed は単独比較不能な変更を組で戻したときの入力差の有無。"
                  "null は判別不能。組で入力差があっても個々の寄与は不明。")
    return {
        **source,
        "best": best,
        "front_count": len(front),
        "outside_example": outside_example,
        "partial_example": partial[0] if partial else None,
        "first_front_ids": front[:5],
        "counts": counts,
        "examples": examples,
        "near_limit": {k: r["id"] for k, r in nearest.items()},
        "interpretation": "設計候補は予測上の結果。selected がなければ選定不明、null または model と異なれば調査用。"
                          "objectives は最小化向けに換算した値、worst は実単位。余裕の上限でも負なら違反。"
                          "方向と尺度は探索時の plan.json、再採点時は request.criteria で照合。" + notes,
        "next": (
            "基準案・候補・境界近傍を同一条件で独立に再計算し、外挿と制約違反を確認する。"
            if front or best or not ranked
            else "採用できない理由を入力の識別、外挿、計算不能、制約違反に分け、必要な再計算を絞る。"
        ),
    }


def briefing(summary: dict, question: str) -> dict:
    """Extract only approved aggregate columns from fit or search summary.json."""
    try:
        stage = summary["stage"]
        if stage == "training":
            evidence = _training(summary)
        elif stage == "validation":
            evidence = _validation(summary)
        elif stage == "design":
            evidence = _design(summary)
        else:
            raise ValueError("expected a training, validation or design summary")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("expected an intact fit or search summary.json") from exc
    return {
        "question": _label(question),
        "stage": stage,
        "evidence": evidence,
        "request": "根拠のある事実、仮説、不足情報を区別する。次の比較案に固定条件・変更点・判定根拠を示す。",
    }


def advise(summary: dict, question: str, ask) -> dict:
    """Call the supplied adviser once. Its text never becomes executable input."""
    packet = briefing(summary, question)
    proposal = ask(deepcopy(packet))
    if not isinstance(proposal, str) or not proposal.strip():
        raise ValueError("ask must return a nonempty proposal as text")
    return {"briefing": packet, "proposal": proposal}
