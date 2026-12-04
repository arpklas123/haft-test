"""Read-only validation of exported experiment artifacts and paired descriptive analysis."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
from pathlib import Path
from statistics import mean

import numpy as np


METHODS = ["M0", "M1", "M2", "M3", "M4_HAFT", "HAFT_no_history", "reference", "reference_ft"]
MODES = ["cnn", "knn", "combined"]
PARTITIONS = ["forget", "retain", "validation"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def source_html(source):
    label = html.escape(source["file"])
    if source.get("published") is False:
        linked = label + " (release artifact)"
    else:
        href = source.get("href") or Path(source["file"]).as_uri()
        linked = f"<a href='{html.escape(href, quote=True)}'>{label}</a>"
    return f"<li>{linked} · {source['bytes']:,} bytes · SHA-256 <code>{source['sha256']}</code></li>"


def describe(values):
    values = [float(v) for v in values]
    return {"n": len(values), "mean": mean(values), "min": min(values), "max": max(values)}


def independent_metrics(p, labels, reference):
    ce = -np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-12))
    return {"accuracy": float(np.mean(p.argmax(1) == labels)), "cross_entropy": float(ce.mean()),
            "gap": float((0.5 * np.abs(p - reference).sum(1)).mean())}


def auc(member, nonmember):
    differences = member[:, None] - nonmember[None, :]
    return float(((differences > 0).astype(np.float64) + 0.5 * (differences == 0)).mean())


def analyze(root, output, stage="validation"):
    if stage not in ("validation", "public"):
        raise ValueError("Unknown evaluation stage")
    partitions = ["forget", "retain", stage]
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(root.rglob("metrics.csv"))
    expected = {f"{d}-{s}-{scenario}" for d in ["cifar10", "svhn"]
                for s in [21, 42] for scenario in ["S1", "S2"]}
    names = [p.parent.name for p in paths]
    if set(names) != expected or len(names) != 8:
        raise ValueError(f"Expected exactly eight unique jobs, found {names}")
    records, audit, timing_records, policies, sources = [], [], [], [], []
    recomputed_rows = 0
    for path in paths:
        folder = path.parent
        cfg = read_json(folder / "method_config.json")
        env = read_json(folder / "environment.json")
        summary = read_json(folder / "summary.json")
        schedule = read_json(folder / "batch_schedule.json")
        assert not cfg["synthetic_smoke_only"] and not summary["synthetic_smoke_only"]
        assert cfg["evaluation"] == stage and env["device"] == "cuda"
        rows = read_csv(path)
        index = {(r["timing"], r["method"], r["prediction"], r["partition"]): r for r in rows}
        assert len(rows) == len(index) == 144
        assert set(index) == {(t, m, p, part) for t in ["early", "late"]
                              for m in METHODS for p in MODES for part in partitions}
        requested = read_csv(folder / "forget_requests.csv")
        forget = np.array([int(r["row"]) for r in requested])
        assert len(forget) == len(set(forget)) == 500
        base = np.setdiff1d(np.arange(10000), forget)
        forget_set = set(forget)
        assert len(base) == 9500
        assert len(schedule["base"]) == 950 and len(schedule["fine_tuning"]) == 50
        assert sum(map(len, schedule["base"])) == 47500
        assert set(i for b in schedule["base"] + schedule["fine_tuning"] for i in b).issubset(set(base))
        assert schedule["early"][:40] == schedule["late"][160:]
        assert schedule["early"][40:] == schedule["late"][:160]
        assert schedule["reference_early"][:40] == schedule["reference_late"][160:]
        assert schedule["reference_early"][40:] == schedule["early"][40:]
        assert schedule["reference_late"][:160] == schedule["late"][:160]
        for name in ("reference_early", "reference_late"):
            assert not set(forget) & set(i for b in schedule[name] for i in b)
        actual_history = read_csv(folder / "exposure_log.csv")
        for timing in ("early", "late"):
            counts = Counter(i for batch in schedule[timing] for i in batch if i in forget_set)
            assert set(counts.values()) == {4} and set(counts) == set(forget)
            saved_history = {int(r["row"]): r for r in actual_history if r["timing"] == timing}
            assert len(saved_history) == 500
            for i in forget:
                steps = [step for step, batch in enumerate(schedule[timing]) if int(i) in batch]
                saved = saved_history[int(i)]
                assert int(saved["count"]) == 4
                assert int(saved["first_step"]) == steps[0] and int(saved["last_step"]) == steps[-1]
            checks = read_json(folder / f"{timing}_checks.json")
            assert checks["rollback_max_probability_error"] <= 1e-6
            assert checks["episode_exposures_per_sample"] == 4
            assert checks["memory_remaining"] == 1000
            assert checks["M1_cnn_unchanged"] and checks["no_history_matches_M2"]
            policy = read_json(folder / f"{timing}_policies.json")["M4_HAFT"]
            policies.append({"job": folder.name, "timing": timing, **policy})
            archive = folder / f"{timing}_predictions.npz"
            with np.load(archive, allow_pickle=False) as stored_arrays:
                arrays = {key: stored_arrays[key] for key in stored_arrays.files}
                ids, labels = arrays["query_ids"], arrays["labels"]
                assert np.array_equal(ids, np.arange(12000))
                assert labels.shape == (12000,)
                assert np.array_equal(np.bincount(labels[:10000]), np.full(10, 1000))
                assert np.array_equal(np.bincount(labels[10000:]), np.full(10, 200))
                distribution = Counter(labels[forget].tolist())
                assert distribution == (Counter({c: 50 for c in range(10)}) if cfg["scenario"] == "S1"
                                        else Counter({3: 500}))
                parts = {"forget": forget, "retain": base, stage: np.arange(10000, 12000)}
                mia = read_json(folder / f"{timing}_mia_ids.json")
                mi, ni = np.array(mia["member"]), np.array(mia["nonmember"])
                size = 500 if cfg["scenario"] == "S1" else 200
                assert len(mi) == len(ni) == size
                assert len(set(mi)) == len(set(ni)) == size
                assert set(mi).issubset(set(forget)) and np.all((ni >= 10000) & (ni < 12000))
                assert Counter(labels[mi]) == Counter(labels[ni])
                assert mia["validation_proxy"] == (stage == "validation") and mia["nonmember_split"] == stage
                assert np.array_equal(arrays["M0__cnn"], arrays["M1__cnn"])
                assert np.array_equal(arrays["M2__cnn"], arrays["HAFT_no_history__cnn"])
                error = float(np.abs(arrays["M3__cnn"] - arrays["reference__cnn"]).max())
                assert error <= 1e-6
                for method in METHODS:
                    for mode in MODES:
                        p = arrays[f"{method}__{mode}"]
                        ref = arrays[f"reference__{mode}"]
                        assert p.shape == (12000, 10) and np.isfinite(p).all()
                        assert np.all(p >= 0) and np.allclose(p.sum(1), 1, atol=2e-6)
                        expected_combined = 0.8 * arrays[f"{method}__cnn"] + 0.2 * arrays[f"{method}__knn"]
                        if mode == "combined":
                            assert np.array_equal(p, expected_combined)
                        score = np.log(np.maximum(p[np.arange(12000), labels], 1e-12))
                        recomputed_auc = auc(score[mi], score[ni])
                        saved = summary["results"][f"{timing}/{method}/{mode}"]
                        assert abs(recomputed_auc - saved["mia_auc"]) < 1e-9
                        reference_auc = summary["results"][f"{timing}/reference/{mode}"]["mia_auc"]
                        for part, indices in parts.items():
                            recalculated = independent_metrics(p[indices], labels[indices], ref[indices])
                            r = index[(timing, method, mode, part)]
                            for name, value in recalculated.items():
                                assert abs(value - float(r[name])) < 2e-6, (folder.name, timing, method, mode, part, name)
                            class_acc = json.loads(r["class_accuracy"])
                            for c, saved_acc in class_acc.items():
                                selected = labels[indices] == int(c)
                                assert abs(float((p[indices][selected].argmax(1) == int(c)).mean()) - saved_acc) < 1e-6
                            before = independent_metrics(arrays[f"M0__{mode}"][indices], labels[indices], ref[indices])["gap"]
                            assert abs((before - recalculated["gap"]) - float(r["gap_reduction"])) < 2e-6
                            recomputed_rows += 1
                            records.append({"job": folder.name, "dataset": cfg["dataset"], "seed": cfg["seed"],
                                "scenario": cfg["scenario"], "timing": timing, "method": method, "prediction": mode,
                                "partition": part, **recalculated, "seconds": float(r["seconds"]),
                                "updates": int(r["updates"]), "mia_auc": recomputed_auc,
                                "mia_distance_to_reference": abs(recomputed_auc - reference_auc)})
                audit.append({"job": folder.name, "timing": timing, "rows_recomputed": 72,
                              "rollback_max_error": error, "episode_count": 500, "exposures_per_sample": 4,
                              "memory_remaining": checks["memory_remaining"], "prediction_archive_verified": True})
            timing_records.append({"job": folder.name, "timing": timing,
                "base_seconds": summary["base_seconds"], "evaluation_seconds": checks["evaluation_seconds"],
                "original_training_seconds": checks["original_additional_training_seconds"],
                "reference_training_seconds": checks["reference_training_seconds"]})
        used = [path, folder / "summary.json", folder / "method_config.json", folder / "environment.json",
                folder / "batch_schedule.json", folder / "forget_requests.csv", folder / "exposure_log.csv"]
        used.extend(folder / f"{t}_{suffix}" for t in ("early", "late")
                    for suffix in ("checks.json", "policies.json", "predictions.npz", "mia_ids.json"))
        for p in used:
            sources.append({"file": str(p.resolve()), "bytes": p.stat().st_size,
                            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        print(f"Verified {folder.name}: 144 metric rows and 2 prediction archives", flush=True)
    idx = {(r["job"], r["timing"], r["method"], r["prediction"], r["partition"]): r for r in records}
    comparisons = []
    for job in sorted(expected):
        for timing in ("early", "late"):
            for mode in MODES:
                baseline = idx[(job, timing, "M2", mode, "forget")]
                proposed = idx[(job, timing, "M4_HAFT", mode, "forget")]
                bval = idx[(job, timing, "M2", mode, stage)]
                pval = idx[(job, timing, "M4_HAFT", mode, stage)]
                bretain = idx[(job, timing, "M2", mode, "retain")]
                pretain = idx[(job, timing, "M4_HAFT", mode, "retain")]
                comparisons.append({"job": job, "dataset": baseline["dataset"], "seed": baseline["seed"],
                    "scenario": baseline["scenario"], "timing": timing, "prediction": mode,
                    "M2_gap": baseline["gap"], "M4_gap": proposed["gap"],
                    "gap_difference_M4_minus_M2": proposed["gap"] - baseline["gap"],
                    "relative_gap_reduction_pct": 100 * (baseline["gap"] - proposed["gap"]) / baseline["gap"] if baseline["gap"] else None,
                    f"{stage}_accuracy_difference_pp": 100 * (pval["accuracy"] - bval["accuracy"]),
                    "evaluation_accuracy_difference_pp": 100 * (pval["accuracy"] - bval["accuracy"]),
                    "M2_evaluation_accuracy": bval["accuracy"], "M4_evaluation_accuracy": pval["accuracy"],
                    "M2_evaluation_gap": bval["gap"], "M4_evaluation_gap": pval["gap"],
                    "evaluation_gap_difference": pval["gap"] - bval["gap"],
                    "retain_accuracy_difference_pp": 100 * (pretain["accuracy"] - bretain["accuracy"]),
                    "M2_seconds": baseline["seconds"], "M4_seconds": proposed["seconds"],
                    "M2_mia_auc": baseline["mia_auc"], "M4_mia_auc": proposed["mia_auc"],
                    "mia_distance_difference": proposed["mia_distance_to_reference"] - baseline["mia_distance_to_reference"]})
    groups = []
    for dataset in ("cifar10", "svhn"):
        for scenario in ("S1", "S2"):
            for timing in ("early", "late"):
                for mode in MODES:
                    subset = [r for r in comparisons if (r["dataset"], r["scenario"], r["timing"], r["prediction"]) == (dataset, scenario, timing, mode)]
                    groups.append({"dataset": dataset, "scenario": scenario, "timing": timing, "prediction": mode,
                        "seeds": 2, "M2_gap": mean(r["M2_gap"] for r in subset), "M4_gap": mean(r["M4_gap"] for r in subset),
                        "gap_difference": describe(r["gap_difference_M4_minus_M2"] for r in subset),
                        f"{stage}_difference_pp": describe(r["evaluation_accuracy_difference_pp"] for r in subset),
                        "evaluation_difference_pp": describe(r["evaluation_accuracy_difference_pp"] for r in subset),
                        "M2_evaluation_accuracy": mean(r["M2_evaluation_accuracy"] for r in subset),
                        "M4_evaluation_accuracy": mean(r["M4_evaluation_accuracy"] for r in subset),
                        "M2_evaluation_gap": mean(r["M2_evaluation_gap"] for r in subset),
                        "M4_evaluation_gap": mean(r["M4_evaluation_gap"] for r in subset),
                        "evaluation_gap_difference": describe(r["evaluation_gap_difference"] for r in subset),
                        "M4_gap_wins": sum(r["gap_difference_M4_minus_M2"] < -1e-7 for r in subset)})
    batch_files = list(root.rglob("public_status.json" if stage == "public" else "batch_status.json"))
    assert len(batch_files) == 1
    batch = read_json(batch_files[0])
    sources.append({"file": str(batch_files[0].resolve()), "bytes": batch_files[0].stat().st_size,
                    "sha256": hashlib.sha256(batch_files[0].read_bytes()).hexdigest()})
    assert batch["status"] == "completed" and all(j["status"] == "completed" for j in batch["jobs"])
    wall = batch["completed" if stage == "public" else "updated"] - batch["started"]
    job_times = [{"job": j["id"], "seconds": j["completed"] - j["started"]} for j in batch["jobs"]]
    aggregates = {}
    for mode in MODES:
        for timing in ("early", "late", "all"):
            values = [r for r in comparisons if r["prediction"] == mode and (timing == "all" or r["timing"] == timing)]
            aggregates[f"{mode}/{timing}"] = {
                "conditions": len(values), "gap_wins": sum(r["gap_difference_M4_minus_M2"] < -1e-7 for r in values),
                "M2_gap": mean(r["M2_gap"] for r in values), "M4_gap": mean(r["M4_gap"] for r in values),
                f"{stage}_difference_pp": describe(r["evaluation_accuracy_difference_pp"] for r in values),
                "evaluation_difference_pp": describe(r["evaluation_accuracy_difference_pp"] for r in values),
                "evaluation_gap_wins": sum(r["evaluation_gap_difference"] < -1e-7 for r in values),
                "evaluation_accuracy_wins": sum(r["evaluation_accuracy_difference_pp"] > 1e-7 for r in values),
                "M2_evaluation_accuracy": mean(r["M2_evaluation_accuracy"] for r in values),
                "M4_evaluation_accuracy": mean(r["M4_evaluation_accuracy"] for r in values),
                "M2_evaluation_gap": mean(r["M2_evaluation_gap"] for r in values),
                "M4_evaluation_gap": mean(r["M4_evaluation_gap"] for r in values),
                "M2_seconds": describe(r["M2_seconds"] for r in values),
                "M4_seconds": describe(r["M4_seconds"] for r in values)}
    report = {"stage": stage, "jobs": 8, "conditions": 16, "seeds": [21, 42],
        "rows_recomputed": recomputed_rows, "prediction_archives_verified": 16,
        "gpu": "NVIDIA GeForce RTX 3070", "wall_seconds_including_preparation": wall,
        "job_wall_times": job_times, "aggregates": aggregates, "groups": groups,
        "comparisons": comparisons, "records": records, "audit": audit, "timing_components": timing_records,
        "policies": policies,
        "limitations": [("Public Test evaluated with frozen v1 settings; Holdout and Aegis not evaluated." if stage == "public"
                         else "Validation only; Public Test, Holdout and Aegis not evaluated."),
            "Only two seeds; condition counts are descriptive and not independent replications.",
            "Single timing observation per method; no reliable speedup or uncertainty estimate.",
            "HAFT hyperparameters are proposed defaults, not a completed validation search.",
            "No equally tuned fixed-LR baseline yet; learning-rate choice and history use remain confounded.",
            "Raw dataset split manifests are not part of this result transfer; original-index split separation not independently rechecked.",
            "Zero rollback gap verifies replay implementation in this controlled setup, not universal erasure or privacy."],
        "source_files": sources}
    write_json(output / "analysis.json", report)
    make_plot(report, output)
    make_html(report, output)
    print(json.dumps({"wall_seconds": wall, "aggregates": aggregates}, ensure_ascii=False, indent=2))
    return report


def make_plot(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [g for g in report["groups"] if g["prediction"] == "combined"]
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 8), sharex=True, layout="constrained")
    public = report["stage"] == "public"
    for ax, key, ylabel in [(axes[0], "evaluation_gap_difference" if public else "gap_difference_M4_minus_M2",
                             ("Public Test Gap" if public else "Forget Gap") + ": HAFT - M2 (lower is better)"),
                             (axes[1], "public_accuracy_difference_pp" if public else "validation_accuracy_difference_pp",
                              ("Public Test" if public else "Validation") + " accuracy: HAFT - M2 (percentage points)")]:
        ax.axhline(0, color="#697586", linewidth=1)
        for i, group in enumerate(groups):
            pairs = [r for r in report["comparisons"] if r["prediction"] == "combined" and
                     (r["dataset"], r["scenario"], r["timing"]) == (group["dataset"], group["scenario"], group["timing"])]
            color = "#2266ad" if group["timing"] == "early" else "#b85418"
            values = [p[key] for p in pairs]
            ax.plot([i, i], [min(values), max(values)], color=color, linewidth=2)
            ax.scatter([i - .06, i + .06], values, s=40, color=color, zorder=3)
            ax.plot([i - .19, i + .19], [mean(values)] * 2, color=color, linewidth=3)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("HAFT-v1 versus fixed fine-tuning: paired " + ("Public Test" if public else "Validation") + " results", loc="left", fontsize=15)
    axes[1].set_xticks(range(len(groups)), [f"{g['dataset'].upper()}\n{g['scenario']} / {g['timing'].title()}" for g in groups], fontsize=9)
    fig.supxlabel("Dots: seeds 21 and 42; line: seed range; horizontal marker: mean. These are not confidence intervals.", fontsize=10)
    fig.savefig(output / "paired-effects.png", dpi=170)
    fig.savefig(output / "paired-effects.svg")
    plt.close(fig)


def make_html(report, output):
    if report["stage"] == "public":
        from .public_report import make_public_html
        return make_public_html(report, output)
    def table(headers, rows):
        return "<div class='scroll'><table><thead><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in headers) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows) + "</tbody></table></div>"
    primary = report["aggregates"]["combined/all"]
    group_rows = []
    for g in report["groups"]:
        if g["prediction"] == "combined":
            group_rows.append([g["dataset"], g["scenario"], g["timing"], f"{g['M2_gap']:.5f}",
                f"{g['M4_gap']:.5f}", f"{g['gap_difference']['mean']:+.5f}",
                f"{g['validation_difference_pp']['mean']:+.3f}", f"{g['M4_gap_wins']}/2"])
    all_rows = []
    for c in report["comparisons"]:
        if c["prediction"] == "combined":
            all_rows.append([c["job"], c["timing"], f"{c['M2_gap']:.5f}", f"{c['M4_gap']:.5f}",
                f"{c['relative_gap_reduction_pct']:+.2f}%", f"{c['validation_accuracy_difference_pp']:+.2f}",
                f"{c['M2_mia_auc']:.4f}", f"{c['M4_mia_auc']:.4f}", f"{c['M2_seconds']:.3f}", f"{c['M4_seconds']:.3f}"])
    method_rows = []
    for timing in ("early", "late"):
        for method in METHODS:
            r = [r for r in report["records"] if r["timing"] == timing and r["method"] == method and r["prediction"] == "combined"]
            f = [x for x in r if x["partition"] == "forget"]
            v = [x for x in r if x["partition"] == "validation"]
            keep = [x for x in r if x["partition"] == "retain"]
            method_rows.append([timing, method, f"{mean(x['gap'] for x in f):.5f}",
                f"{100*mean(x['accuracy'] for x in f):.2f}%",
                f"{100*mean(x['accuracy'] for x in v):.2f}%", f"{100*mean(x['accuracy'] for x in keep):.2f}%",
                f"{mean(x['mia_auc'] for x in f):.4f}", f"{mean(x['seconds'] for x in f):.3f}", f[0]["updates"]])
    cnn_rows = [[k, v["gap_wins"], v["conditions"], f"{v['M2_gap']:.5f}", f"{v['M4_gap']:.5f}",
                 f"{v['validation_difference_pp']['mean']:+.3f}"] for k, v in report["aggregates"].items() if not k.startswith("knn")]
    sources = "".join(source_html(s) for s in report["source_files"])
    result = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>HAFT v1 Validation 분석</title><style>
body{{font:16px/1.7 system-ui,sans-serif;color:#202b3d;background:#f5f7fb;margin:0}}main{{max-width:1250px;margin:auto;padding:40px 28px}}h1{{font-size:32px}}h2{{margin-top:36px}}.box{{background:white;border:1px solid #d9e2ef;padding:22px;border-radius:12px;margin:18px 0}}.muted{{color:#53657c}}table{{border-collapse:collapse;width:100%;font-size:14px;background:white}}th,td{{padding:10px 12px;border-bottom:1px solid #d9e2ef;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th{{background:#eaf0f8}}.scroll{{overflow:auto}}code{{overflow-wrap:anywhere}}li{{margin:7px 0}}details{{margin-top:24px}}a{{color:#174eaa}}@media print{{body{{background:white}}main{{padding:0}}.scroll{{overflow:visible}}table{{font-size:10px}}}}</style></head><body><main>
<p class='muted'>Project 6 · RTX 3070 · CIFAR-10 / SVHN · seeds 21,42 · Validation</p><h1>HAFT v1 실험 결과 분석</h1>
<div class='box'><b>결합 예측 기준, HAFT의 Forget Gap 개선: {primary['gap_wins']} / 16조건.</b><br>전체 평균 Gap: M2 {primary['M2_gap']:.5f}, HAFT {primary['M4_gap']:.5f}. Validation 정확도 차이 평균: {primary['validation_difference_pp']['mean']:+.3f} percentage points.<br><span class='muted'>전체 평균만으로 우열을 단정하지 않고 Early/Late 및 데이터셋별 결과를 함께 해석한다.</span></div>
<p>8개 작업, 16개 학습 이력 조건, 1,152개 지표 행을 예측 확률에서 독립 재계산했다. 16개 예측 파일의 확률 정규화, MIA, 결합 확률, M0/M1 CNN 동일성, M2/이력 제거 동일성, 배치 이력과 삭제 대상 구성을 검증했다. Rollback 최대 확률 오차: {max(a['rollback_max_error'] for a in report['audit']):.3g}.</p>
<div class='box'><b>핵심 해석</b><ul><li>가장 큰 이득은 클래스 3을 집중 삭제하는 S2의 Late 조건이다. CIFAR-10과 SVHN에서 두 시드 모두 Gap과 Validation 정확도가 개선됐다.</li><li>CIFAR-10 S1 Late는 두 시드 모두 Gap이 악화됐고, SVHN S2 Early도 두 시드 모두 Gap과 Validation 정확도가 악화됐다. HAFT가 모든 조건에서 더 좋다는 결론은 아니다.</li><li>Early 전체는 Gap 평균이 조금 개선됐지만 결합 예측 Validation 정확도 평균은 소폭 하락했다. 전체 평균의 이득은 특정 조건의 큰 효과에 영향을 받는다.</li><li>MIA AUC 변화는 작고 방향이 섞여 있다. 삭제 대상의 membership 위험이 전반적으로 줄었다는 결론은 보류한다.</li><li>다음 검증은 동일 50 step에서 고정 학습률을 같은 탐색 예산으로 튜닝한 대조군과 비교하는 것이다. 현재 결과만으로 학습 이력의 고유 효과를 분리할 수 없다.</li></ul></div>
<h2>학습 시점·데이터별 HAFT와 M2 비교</h2><p>두 시드 평균. ΔGap = HAFT − M2이므로 음수가 개선이다. ΔValidation은 percentage points이며 양수가 개선이다. 승수는 두 시드 중 Gap이 감소한 수다.</p>
<img src='paired-effects.png' alt='Seed별 HAFT와 M2의 Gap 및 Validation 정확도 차이' style='width:100%;height:auto'>
{table(['Dataset','Scenario','Timing','M2 Gap','HAFT Gap','ΔGap','ΔVal (pp)','Wins'],group_rows)}
<h2>M0~M4와 기준 모델</h2><p>결합 예측, 각 시점의 8개 데이터·시나리오·시드 조합을 동일 가중 평균. 시간은 한 번 측정한 학습 루프 중심 값이다. 서로 다른 데이터셋의 평균 accuracy는 참고용이다.</p>
{table(['Timing','Method','Forget Gap','Forget Acc','Validation Acc','Retain Acc','MIA AUC','Seconds','Updates'],method_rows)}
<h2>CNN 단독과 결합 예측</h2>{table(['Prediction/Timing','Gap wins','Conditions','M2 Gap','HAFT Gap','ΔVal (pp)'],cnn_rows)}
<h2>16조건별 원래 비교값</h2><p>Gap 감소율 = 100 × (M2 Gap − HAFT Gap) / M2 Gap. 양수면 HAFT 개선. AUC는 Validation non-member를 사용하는 개발용 proxy이며 0.5 근처라는 사실만으로 개인정보 삭제를 보장하지 않는다.</p>
{table(['Job','Timing','M2 Gap','HAFT Gap','Gap 감소율','ΔVal (pp)','M2 AUC','HAFT AUC','M2 sec','HAFT sec'],all_rows)}
<h2>실제 소요 시간</h2><p>전체 큐 실행: <b>{report['wall_seconds_including_preparation']/60:.2f}분</b>. 데이터 준비·다운로드·프로세스 시작·평가·저장을 포함하고 Python/PyTorch 설치는 제외한다. 아래 작업 시간은 준비부터 완료까지다.</p>
{table(['Job','Wall seconds'],[[j['job'],f"{j['seconds']:.2f}"] for j in report['job_wall_times']])}
<h2>해석의 한계와 다음 단계</h2><ul><li>현재는 Validation 결과다. Public Test·Holdout·Aegis 결과가 아니다.</li><li>시드가 두 개뿐이고 조건들은 데이터를 공유한다. 유의성이나 일반적 우월성을 주장하지 않는다.</li><li>현재 HAFT는 Early에서 약 0.0000692, Late에서 약 0.0001919의 학습률을 쓰며 M2는 0.0001이다. 양쪽 모두 50 step이다.</li><li>이력 제거 조건은 M2와 동일하므로 새로운 독립 Baseline으로 세지 않는다.</li><li>동일 탐색 예산으로 튜닝한 고정 학습률과의 비교가 남아 있다. 이력 활용 효과와 단순 학습률 선택 효과를 아직 분리하지 못했다.</li><li>Rollback Gap 0은 지정한 Reference 재현 검증이다. 모든 상황의 완전 삭제를 증명하지 않는다.</li><li>방법별 시간은 반복 측정이 없어 작은 차이를 속도 향상으로 해석하지 않는다. 메타데이터 정책 계산·모델 복제 등 준비 비용은 별도다.</li><li>이번에 복사한 결과에는 원본 데이터 split manifest가 없어 원본 인덱스 기준 분할 중복은 독립 재검증하지 못했다.</li><li>Validation에서 후속 비교와 설정 선택을 마친 뒤 코드·설정을 동결하고 최종 평가를 수행한다.</li></ul>
<details><summary>원자료 파일과 SHA-256</summary><ul>{sources}</ul></details><p class='muted'>분석은 원자료를 수정하거나 모델을 다시 학습하지 않는다. 기계 판독용 상세 결과는 analysis.json에 보존했다.</p>
</main></body></html>"""
    (output / "report.html").write_text(result, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=["validation", "public"], default="validation")
    args = parser.parse_args()
    source = args.source or Path("runs") / ("gpu-public-v1" if args.stage == "public" else "gpu-validation-v1")
    output = args.output or Path("output") / ("public-analysis" if args.stage == "public" else "analysis")
    analyze(source, output, args.stage)
