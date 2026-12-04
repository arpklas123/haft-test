# Project 6: HAFT-v1

이 저장소의 HAFT는 Project 6의 선택지 A를 구체화한 **팀 자체 설계**다. 특정 출판 논문의 구현이나 검증된 성능 향상을 뜻하지 않는다. CNN/Memory Bank 실험 엔진과 HAFT, Flask 상태 대시보드와 순차 실행 큐를 포함한다.

## 공동연구자가 볼 자료

- [공동연구·설치·데이터 재생성 안내](docs/COLLABORATION.md)
- [실험 행렬과 고정 규격](experiments/matrix-v1.json)
- [Validation 원자료와 실행 이력](results/validation/) / [Public Test 원자료와 실행 이력](results/public/)
- [Validation 분석](reports/validation/report.html) / [Public Test 분석](reports/public/report.html)
- [모델·체크포인트·예측 확률 전체 다운로드](https://github.com/arpklas123/haft-test/releases)

보고서는 파일을 내려받아 브라우저로 열면 표와 그래프를 함께 볼 수 있다. 저장소에는 이미지 데이터와 가상환경 대신 분할 생성 코드, 시드, 삭제 대상 ID, 배치 일정, 노출 로그, 환경, 모델 설정, 수치와 검증 해시를 보존한다. 원본 이미지 데이터는 공식 배포처에서 `prepare` 명령으로 재생성한다.

실험 파일은 항상 `runs/gpu-validation-v1/`와 `runs/gpu-public-v1/`에 둔다. 압축 해제 후 같은 이름이 여러 번 중첩된 폴더도 다음 명령으로 가져올 수 있다.

```powershell
python -m scripts.import_results ./gpu-public-v1.zip --stage public
```

기존 목적 폴더를 덮어쓰지 않는다. 공개용 자료의 개인 PC 절대 경로와 호스트명만 정리하며, 로컬 실험 원본과 수치는 보존한다.

## 기록된 v1 결과

RTX 3070에서 두 데이터셋 × 두 시드 × 두 삭제 시나리오를 실행했다. 각 작업에 Early/Late와 M0~M4가 포함된다. Public Test에서 Validation 모델 128개와 동일한 파일을 사용했는지 검증했고, 평가 확률에서 지표 1,152개를 재계산했다.

결합 예측의 S2·Late 정확도, 두 시드 평균:

| 데이터 | M2 Fine-tuning | M3 Rollback | M4 HAFT |
| --- | ---: | ---: | ---: |
| CIFAR-10 | 50.625% | 61.425% | 59.775% |
| SVHN | 74.850% | 81.725% | 81.700% |

HAFT는 M2 대비 Public 정확도가 16조건 중 10조건, Public Prediction Gap이 12조건에서 개선됐다. Early 정확도 평균 차이는 거의 없었으며, CIFAR-10 S1 Late에서는 Gap이 악화됐다. Late의 M3는 40 update로 Reference를 재현하고 HAFT는 50 update를 사용한다. 따라서 HAFT의 보편적 우월성이나 완전 삭제를 주장하지 않는다. 동일 탐색 예산으로 튜닝한 고정 학습률 대조군, Holdout, Aegis 평가는 남아 있다.

## GPU PC에서 한 번 실행

압축을 완전히 풀고 `START_GPU.cmd`를 실행한다. Windows에 Python 3.11~3.13과 NVIDIA 드라이버가 필요하다. 설치 도중에는 실행 창을 닫지 않는다. CUDA용 torch/torchvision이 이미 맞게 설치되어 있으면 재사용하고, 그렇지 않으면 프로젝트 `.gpu-venv`에 torch 2.8.0 / torchvision 0.23.0 CUDA 12.8 버전을 설치한다. 조합은 [PyTorch 공식 설치 문서](https://pytorch.org/get-started/previous-versions/#v2-8-0)를 따랐다. GPU 연산 점검에 실패하면 CPU로 바꾸지 않고 중단한다.

시작기는 테스트 통과 후 대시보드와 GPU 큐를 백그라운드 프로세스로 실행하고 `http://127.0.0.1:8765`를 연다. 브라우저를 닫아도 작업은 계속된다. 최초 설치/다운로드는 시간이 걸릴 수 있고, 오류는 `bootstrap_error.txt`, `runs/dashboard.log`에 남는다. 기존 전역 Python 설치나 방화벽/SSH 설정은 변경하지 않는다.

대시보드는 **실행 중인 해당 PC의 로컬 브라우저**에서 연다. 원격 데스크톱에서는 GPU PC의 브라우저로 이 주소를 열어야 한다. 노트북의 같은 주소는 노트북의 서버다. 현재 인터페이스는 읽기 전용이며 인터넷에 공개하지 않는다.

큐는 CIFAR-10 / seed 21 / S1을 첫 파일럿으로 수행한다. 성공하면 나머지 조합을 순차 실행한다. 전체 8개 작업 × Early/Late = 16개 조건이고 각 조건에서 M0~M4, 이력 제거, Reference와 Reference+FT를 계산한다. 실패 시 큐를 멈춰 잘못된 결과가 다음 작업으로 이어지지 않게 한다. 완료된 작업은 재실행하지 않고, 불완전한 작업을 재시도할 때에는 별도 retry 폴더를 쓴다. OS 잠금으로 동시에 두 GPU 큐가 실행되는 것을 차단한다. 이번 일괄 실행은 **Validation 단계**이며 Public Test/Holdout 평가나 방법 선택을 자동으로 수행하지 않는다.

개발용 CPU 대시보드 점검:

```powershell
python -m haft.dashboard --smoke --device cpu --auto-run --open --output runs/dashboard-smoke
```

서버: `haft/dashboard.py`, 실행 큐: `haft/batch.py`, 화면: `web/index.html`. 현재 UI는 작업별 단계/step/loss 로그, GPU 상태, M0~M4 결과 표와 Prediction Gap 그래프를 보여준다. 샘플 갤러리/데이터 관리/최종 Holdout UI까지 완성된 과제 웹 전체는 아니다.

## 설계

삭제 요청의 각 이미지 i에 대해 `age_i = 추가학습 전체 step 수 - 1 - 마지막 노출 step`을 계산한다. step 번호는 0부터 시작한다.

```text
r = mean_i exp(-age_i / tau)
lr_HAFT = lr_base * (low + (high - low) * r)
```

기본 후보는 `tau=80, low=0.5, high=2, lr_base=0.0001`이다. 업데이트 수는 M2와 동일한 **50 step**, batch size 50으로 고정한다. Adam은 M2/HAFT 모두 새로 초기화한다. 최근에 삭제 데이터를 학습했을수록 높은 학습률로 Retain 학습을 수행하면 Reference와의 차이를 더 줄일 수 있다는 가설이다. 최근성만으로 실제 파라미터 영향도를 알 수는 없으므로 실험에서 반증될 수 있다.

- 정책 입력: 삭제 대상의 최초/마지막 노출 및 노출 횟수를 검증한 로그. 실제 제어 신호는 마지막 노출 시점뿐이다.
- 정책에 Reference, 삭제 데이터의 loss/gradient, Public Test, Holdout을 제공하지 않는다.
- 현재 프로토콜은 각 이미지를 4회 노출하므로 노출 횟수 자체의 효과를 주장하지 않는다.
- 이력 제거 조건은 multiplier=1이며 **M2와 동일**하다. 별개 알고리즘인 것처럼 중복 성과를 주장하지 않는다. 저장된 두 결과가 실제로 같은지 자동 검증한다.
- 동일 budget은 gradient update 수 기준이다. 실행 시간과 메타데이터 처리 비용까지 같다는 뜻은 아니다.
- 기본 설정은 아직 Validation으로 선택한 값이 아니다. 같은 작은 후보 수로 고정 학습률 방법도 튜닝해, 기본 학습률 선택 효과와 이력 효과를 구분해야 한다.

Validation에서는 이력 유무의 동일-step 비교, `tau`, multiplier 범위를 사전에 정한 소수 후보로 탐색한다. 예: tau {40,80,160}, 범위 {(0.5,1.5),(0.5,2)}; 고정 학습률도 같은 6개 후보 {0.00005,0.000075,0.0001,0.000125,0.00015,0.0002}를 비교한다. 두 시드와 두 학습 시점의 Validation Gap 및 accuracy 변화를 함께 검토하고 선택 규칙을 결과 확인 전에 고정한다. 구체적인 허용 accuracy 감소량은 팀이 사전 결정한다. Public Test 결과로 규칙을 다시 바꾸지 않는다.

## 실행

Python 3.11~3.13을 사용한다. GPU 장비에는 해당 드라이버에 맞는 CUDA용 PyTorch/torchvision을 설치해야 한다. CPU 테스트 환경은 Python 3.13, torch 2.8.0 CPU, numpy 2.2.4였다. requirements의 범위는 새 환경의 정확한 재현을 보장하지 않으며, 실험마다 실제 버전을 environment.json에 저장한다. 분석 그래프까지 생성하려면 `requirements-dev.txt`를 설치한다.

```powershell
python -m unittest discover -s tests -v
python -m haft.run run --dataset synthetic --scenario S1 --output runs/smoke-s1
python -m haft.run run --dataset synthetic --scenario S2 --output runs/smoke-s2
```

모의 실행은 작은 난수 데이터, 1 epoch, 12 추가학습 step, Fine-tuning 3 step이다. 과제 결과나 GPU 성능 측정으로 사용하지 않는다. 실제 데이터 실행은 과제의 5 epoch/200 step/50 step을 사용한다.

```powershell
python -m haft.run prepare --dataset cifar10 --seed 21 --output data/cifar10-21
python -m haft.run run --dataset cifar10 --data data/cifar10-21/dataset.npz --seed 21 --scenario S1 --device cuda --output runs/cifar10-21-s1-validation
```

`prepare`는 torchvision으로 공식 원본을 다운로드한다. Train/Validation은 공식 Train에서, Public/Holdout은 공식 Test에서 클래스별로 서로 겹치지 않게 추출한다. 원본 source/index와 행 번호를 split_manifest.csv에 기록한다. 두 데이터셋, 두 시드, S1/S2를 반복한다. Early/Late는 한 실행에서 모두 수행한다. S2는 클래스 3에서 삭제하며 Base에 해당 클래스 500장이 남는다.

Validation을 완료한 뒤 설정과 코드를 동결하고 최종 Public Test를 실행한다.

```powershell
python -m haft.run freeze --config configs/haft-v1.json --output runs/frozen.json
python -m haft.run run --dataset cifar10 --data data/cifar10-21/dataset.npz --seed 21 --scenario S1 --device cuda --evaluation public --lock runs/frozen.json --output runs/cifar10-21-s1-final
```

동결 후 코드나 설정을 변경하면 실행을 거부한다. 이 장치는 절차를 보조할 뿐 재동결을 통한 수동 튜닝까지 막지는 않는다. 최종 실행 전에 모든 비교 설정을 확정해야 한다. Holdout 라벨은 별도 파일이고 실험 엔진은 읽지 않는다. **최종 Holdout 예측/평가 CLI, Aegis 응용, B0~B3 모델 개선, 웹은 후속 범위**다.

## 측정 및 저장

- M0/M1/M2/M3/M4/이력 제거 및 Reference/Reference+FT를 실행한다.
- Reference는 Early/Late에 각각 대응한다. M2의 원래 Reference 대비 Gap을 주 지표로 유지하고, 동일 Fine-tuning을 수행한 Reference와의 Gap도 별도로 기록한다.
- Memory Bank 항목과 query 모두 고정된 Base 특징 추출기를 사용한다. self-ID를 제외하고 cosine k-NN(k=5), 결합 확률 0.8 CNN + 0.2 k-NN을 계산한다.
- Forget/Retain/Validation(또는 Public)의 accuracy, CE, class accuracy, Prediction Gap/Gap Reduction을 저장한다.
- 최종 MIA는 S1 각 500개, S2 클래스 3 각 200개를 고정 시드로 선택한다. 점수는 음의 CE이며 동점은 0.5로 계산한다. Validation 실행에서는 validation non-member를 쓰는 **개발용 proxy**이고 최종 MIA와 구분한다. Reference AUC도 함께 저장한다.
- 모델/Adam/난수/step을 복원해 Early 200 step, Late 40 step replay 결과와 Reference의 최대 확률 오차가 1e-6 이하인지 검사한다.
- 체크포인트 0/40/100/160/200과 각 시점의 validation 지표를 저장한다. CPU/GPU 간 bitwise 일치는 보장하지 않으며 같은 환경의 replay 검증만 한다.
- `metrics.csv`, `summary.json`, 정책 JSON, 노출 로그, 배치 일정, loss 이력, 메모리/모델/중간 체크포인트, 모든 샘플의 클래스 확률 NPZ를 보존한다. 원래 이미지 ID는 split_manifest의 row와 연결한다.

시간은 CUDA 동기화 후 측정한다. M0의 삭제 시간/업데이트는 0이다. Fine-tuning 시간은 학습 루프+메모리 삭제 기준이고 optimizer/model 복제 준비는 제외한다. Replay 시간은 메모리 내 복원+학습+메모리 삭제다. 정책 계산 시간은 두 정책 합계로 별도 기록한다. 체크포인트 파일 저장이 발생하는 초기 200-step 시간은 저장 비용을 포함하며 삭제 시간과 별도로 저장한다. 따라서 서로 다른 단계의 시간을 직접 합쳐 순수 GPU 시간이라고 주장하지 않는다. GPU 실측 보고 전 동일 체크포인트에서 각 방법을 반복하고 중앙값/범위, 준비/삭제/평가/파일 I/O 시간을 분리하는 측정 작업이 추가로 필요하다. 모의 실행의 시간은 성능 결론에 사용하지 않는다.

참고 원문: 사용자가 제공한 Project 6.pdf 6~10절, 11절의 80%/100% 프로토콜. 외부 공개 코드는 아직 가져오지 않았고, 공개 Baseline 재현 결과를 대체하지 않는다.
