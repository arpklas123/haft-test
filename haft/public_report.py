"""Report rendering and cross-stage identity checks; never changes evaluation inputs."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
from statistics import mean

from .analyze import METHODS, read_json, source_html, write_json


def verify_cross_stage(public_root, validation_root, report, validation_analysis):
    public_folders = {p.parent.name: p.parent for p in public_root.rglob("metrics.csv")}
    validation_folders = {p.parent.name: p.parent for p in validation_root.rglob("metrics.csv")}
    assert public_folders.keys() == validation_folders.keys() and len(public_folders) == 8
    frozen_paths = list(public_root.rglob("frozen.json"))
    assert len(frozen_paths) == 1
    frozen = read_json(frozen_paths[0])
    extra_sources = [frozen_paths[0], validation_analysis]
    model_pairs, metadata, weights_fallback = [], [], []
    for job, public in public_folders.items():
        validation = validation_folders[job]
        pc, vc = read_json(public / "method_config.json"), read_json(validation / "method_config.json")
        assert pc["frozen_provenance"] == vc["frozen_provenance"] == frozen
        assert pc["dataset_sha256"] == vc["dataset_sha256"]
        assert pc["settings"] == vc["settings"] and pc["effective_haft"] == vc["effective_haft"]
        identity = read_json(public / "public_model_identity.json")
        extra_sources.append(public / "public_model_identity.json")
        assert identity["models_identical_to_validation"] == 16 and identity["frozen"] == frozen
        for name in ("batch_schedule.json", "forget_requests.csv", "exposure_log.csv"):
            assert (public / name).read_bytes() == (validation / name).read_bytes()
        for timing in ("early", "late"):
            for method in METHODS:
                filename = f"{timing}_{method}_model.pt"
                a, b = public / filename, validation / filename
                ah = hashlib.sha256(a.read_bytes()).hexdigest()
                bh = hashlib.sha256(b.read_bytes()).hexdigest()
                if ah != bh:
                    weights_fallback.append((a, b))
                model_pairs.append({"job": job, "timing": timing, "method": method,
                    "public_file": str(a.resolve()), "validation_file": str(b.resolve()),
                    "public_sha256": ah, "validation_sha256": bh, "file_bytes_identical": ah == bh})
        metadata.append({"job": job, "settings_identical": True, "data_archive_hash_identical": True,
                         "schedules_and_deletion_request_identical": True})
    if weights_fallback:
        import torch
        for a, b in weights_fallback:
            x, y = torch.load(a, map_location="cpu", weights_only=True), torch.load(b, map_location="cpu", weights_only=True)
            assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
    previous = read_json(validation_analysis)
    assert previous["stage"] == "validation"
    # Validate the source metric files used by the earlier aggregate before comparison.
    for source in previous["source_files"]:
        path = Path(source["file"])
        if path.name == "metrics.csv":
            assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
    old = {(c["job"], c["timing"], c["prediction"]): c for c in previous["comparisons"]}
    stage_comparison = []
    for c in report["comparisons"]:
        before = old[c["job"], c["timing"], c["prediction"]]
        # Forget is the same training subset evaluated on the same fixed model.
        assert abs(c["M2_gap"] - before["M2_gap"]) < 1e-7
        assert abs(c["M4_gap"] - before["M4_gap"]) < 1e-7
        stage_comparison.append({"job": c["job"], "timing": c["timing"], "prediction": c["prediction"],
            "validation_accuracy_difference_pp": before["validation_accuracy_difference_pp"],
            "public_accuracy_difference_pp": c["public_accuracy_difference_pp"],
            "forget_gap_unchanged_by_construction": True})
    report["cross_stage_verification"] = {"model_pairs_verified": len(model_pairs),
        "byte_identical_model_pairs": sum(r["file_bytes_identical"] for r in model_pairs),
        "tensor_compared_model_pairs": len(weights_fallback), "jobs": metadata, "models": model_pairs,
        "frozen": frozen, "validation_analysis": str(validation_analysis.resolve())}
    report["validation_public_comparison"] = stage_comparison
    for source in extra_sources:
        report["source_files"].append({"file": str(source.resolve()), "bytes": source.stat().st_size,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    return report


def make_public_html(report, output):
    def table(headers, rows):
        return "<div class='scroll'><table><thead><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in headers) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows) + "</tbody></table></div>"
    summary = report["aggregates"]["combined/all"]
    groups = [g for g in report["groups"] if g["prediction"] == "combined"]
    group_rows = [[g["dataset"], g["scenario"], g["timing"], f"{100*g['M2_evaluation_accuracy']:.3f}%",
        f"{100*g['M4_evaluation_accuracy']:.3f}%", f"{g['public_difference_pp']['mean']:+.3f}",
        f"{g['M2_evaluation_gap']:.5f}", f"{g['M4_evaluation_gap']:.5f}",
        f"{g['evaluation_gap_difference']['mean']:+.5f}"] for g in groups]
    method_rows = []
    for timing in ("early", "late"):
        for method in METHODS:
            rows = [r for r in report["records"] if r["timing"] == timing and r["method"] == method and r["prediction"] == "combined"]
            test = [r for r in rows if r["partition"] == "public"]
            forget = [r for r in rows if r["partition"] == "forget"]
            retain = [r for r in rows if r["partition"] == "retain"]
            method_rows.append([timing, method, f"{100*mean(r['accuracy'] for r in test):.3f}%",
                f"{mean(r['gap'] for r in test):.5f}", f"{mean(r['gap'] for r in forget):.5f}",
                f"{100*mean(r['accuracy'] for r in retain):.3f}%", f"{mean(r['mia_auc'] for r in test):.4f}",
                f"{mean(r['mia_distance_to_reference'] for r in test):.4f}", f"{mean(r['seconds'] for r in test):.3f}", test[0]["updates"]])
    condition_rows = [[c["job"], c["timing"], f"{100*c['M2_evaluation_accuracy']:.2f}%",
        f"{100*c['M4_evaluation_accuracy']:.2f}%", f"{c['public_accuracy_difference_pp']:+.2f}",
        f"{c['M2_evaluation_gap']:.5f}", f"{c['M4_evaluation_gap']:.5f}",
        f"{c['M2_mia_auc']:.4f}", f"{c['M4_mia_auc']:.4f}"]
        for c in report["comparisons"] if c["prediction"] == "combined"]
    cross_rows = [[g["dataset"], g["scenario"], g["timing"],
        f"{mean(c['validation_accuracy_difference_pp'] for c in report.get('validation_public_comparison',[]) if c['prediction']=='combined' and c['timing']==g['timing'] and c['job'].startswith(g['dataset']+'-') and c['job'].endswith(g['scenario'])):+.3f}",
        f"{g['public_difference_pp']['mean']:+.3f}"] for g in groups] if report.get("validation_public_comparison") else []
    identity = report.get("cross_stage_verification", {})
    source_rows = "".join(source_html(s) for s in report["source_files"])
    content = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>HAFT v1 Public Test 분석</title><style>body{{font:16px/1.7 system-ui,sans-serif;background:#f5f7fb;color:#202b3d;margin:0}}main{{max-width:1320px;padding:36px 24px;margin:auto}}h1{{font-size:32px}}h2{{margin-top:34px}}.box{{background:#fff;border:1px solid #d6e1ee;border-radius:12px;padding:22px;margin:20px 0}}.muted{{color:#52647a}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;background:white}}th,td{{padding:10px;border-bottom:1px solid #dae3ef;text-align:right;white-space:nowrap}}th{{background:#e9f0f8}}td:first-child,th:first-child{{text-align:left}}li{{margin:8px 0}}code{{overflow-wrap:anywhere}}a{{color:#174eaa}}img{{width:100%;height:auto}}</style></head><body><main>
<p class='muted'>Project 6 · RTX 3070 · CIFAR-10 / SVHN · S1 / S2 · seeds 21,42 · Frozen v1</p><h1>Public Test 결과 분석</h1>
<div class='box'><b>결합 예측에서 HAFT의 Public Test 정확도 개선: {summary['evaluation_accuracy_wins']}/16조건. Public Test Gap 개선: {summary['evaluation_gap_wins']}/16조건.</b><br>같은 조건들의 정확도 평균: M2 {100*summary['M2_evaluation_accuracy']:.3f}% → HAFT {100*summary['M4_evaluation_accuracy']:.3f}% ({summary['public_difference_pp']['mean']:+.3f} percentage points).<br>Public Test Gap 평균: {summary['M2_evaluation_gap']:.5f} → {summary['M4_evaluation_gap']:.5f}. 평균은 각 조건을 동일 가중한 기술통계이며 독립 표본 검정이 아니다.</div>
<p>8개 작업 / 16개 학습 이력 조건의 1,152개 지표 행과 MIA를 저장된 확률에서 독립 재계산했다. 원격 실행 검증 외에 Validation/Public 모델 파일 <b>{identity.get('model_pairs_verified','검증 중')}쌍</b>을 로컬에서 비교했다. byte-identical 파일 {identity.get('byte_identical_model_pairs','—')}쌍, 나머지는 안전한 가중치 로딩 후 tensor 비교를 수행했다. 코드·설정·학습 배치·삭제 대상도 일치한다.</p>
<div class='box'><b>핵심 해석</b><ul><li>S2 Late의 큰 성능 회복이 별도 Public Test에서도 두 시드 모두 유지됐다. CIFAR-10 정확도 차이는 평균 +9.15 pp, SVHN은 +6.85 pp다.</li><li>Early 전체 평균 정확도 차이는 +0.0125 pp로 사실상 비슷하다. CIFAR-10 S1 Late는 Test Gap이 두 시드 모두 악화됐다. 전체 평균만으로 일반적 우월성을 주장하지 않는다.</li><li>방법 선택에서는 M3도 중요하다. Late의 M3는 40 update로 Reference를 정확히 재현하며 HAFT는 50 update를 사용하고 잔여 Gap이 있다. 따라서 Late에서 HAFT가 비용과 효과 모두 우월하다는 주장은 성립하지 않는다. Early는 M3 200 update 대 HAFT 50 update의 비용·효과 절충이다.</li><li>Forget Gap은 같은 학습 이미지에 같은 모델을 적용한 값이어서 Validation 단계와 같다. 이를 새로운 Test 재현 증거로 중복 계산하지 않는다. 새 독립 평가값은 Public Test 정확도·Public Test Gap과 Public non-member MIA다.</li><li>MIA의 Reference 대비 차이는 일부 줄었지만 AUC 자체가 일관되게 0.5에 가까워지지는 않았다. 완전 삭제나 개인정보 보호가 입증됐다고 해석하지 않는다.</li><li>Test 결과를 보고 학습률·규칙을 변경하지 않는다. Holdout은 아직 평가하지 않았다.</li></ul></div>
<h2>데이터·시나리오·학습 시점별 결과</h2><p>각 행은 두 시드 평균. ΔAcc 양수는 개선, ΔGap 음수는 Reference에 더 가까워짐을 뜻한다. 모든 표의 예측 방식은 CNN 0.8 + Memory 0.2다.</p>
{table(['Dataset','Scenario','Timing','M2 Test Acc','HAFT Test Acc','ΔAcc (pp)','M2 Test Gap','HAFT Test Gap','ΔTest Gap'],group_rows)}
<img src='paired-effects.png' alt='Public Test의 시드별 HAFT-M2 정확도 및 Gap 차이'>
<h2>M0~M4 및 Reference</h2><p>각 시점에서 8개 조합을 동일 가중 평균. Reference는 해당 시점의 기준 모델이다. 이력 제거는 M2와 동일한 계산이므로 독립적인 새 방법으로 세지 않는다.</p>
{table(['Timing','Method','Test Acc','Test Gap','Forget Gap','Retain Acc','MIA AUC','|AUC−Ref|','Seconds','Updates'],method_rows)}
<h2>Validation에서 Public Test로 유지된 효과</h2><p>HAFT − M2 정확도 차이, 단위 percentage points. 두 시드 평균이다. 평가 데이터가 달라 절대 정확도나 작은 부호 변화는 달라질 수 있다.</p>
{table(['Dataset','Scenario','Timing','Validation ΔAcc','Public ΔAcc'],cross_rows)}
<h2>16조건별 Public 결과</h2>{table(['Job','Timing','M2 Test Acc','HAFT Test Acc','ΔAcc (pp)','M2 Test Gap','HAFT Test Gap','M2 MIA','HAFT MIA'],condition_rows)}
<h2>소요 시간</h2><p>전체 큐: {report['wall_seconds_including_preparation']:.2f}초 ({report['wall_seconds_including_preparation']/60:.2f}분). 재학습·언러닝 재현·Public 평가·모델 동일성 검사를 포함한다. 큰 데이터 다운로드는 재수행하지 않았다. 각 방법 시간은 학습 루프 중심 단일 측정값이어서 미세한 차이를 속도 개선으로 해석하지 않는다.</p>
<h2>한계</h2><ul><li>시드는 2개이고 조건들은 데이터를 공유한다. 신뢰구간이나 통계적 유의성을 주장하지 않는다.</li><li>HAFT는 현재 고정 Fine-tuning 대비 비교다. 같은 탐색 예산으로 튜닝한 고정 학습률 대비 이력 자체의 기여는 분리하지 못했다.</li><li>M3와 Reference의 Gap 0은 이 통제된 Replay 구현의 정확성 검증이다.</li><li>원본 split manifest는 결과 전송에 포함되지 않아 원본 인덱스 분할 분리는 로컬에서 독립 재검증하지 못했다. 데이터 archive 해시가 Validation 때와 동일함은 확인했다.</li><li>이번 모델은 기본 소형 CNN이다. 모델 개선 B0~B3, Holdout, Aegis 응용까지 완료됐다는 뜻은 아니다.</li></ul>
<details><summary>원자료와 SHA-256</summary><ul>{source_rows}</ul></details><p class='muted'>원자료는 수정하지 않았다. 전체 수치, 검증, 모델 비교 해시는 analysis.json에 보존했다.</p></main></body></html>"""
    (output / "report.html").write_text(content, encoding="utf-8")
