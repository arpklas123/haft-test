# 공동연구자 실행 안내

저장소에는 실험 엔진, 고정 설정, 8개 조합의 Validation/Public 결과와 실험 이력이 들어 있다. 다운로드한 ZIP에서 같은 폴더 이름이 반복돼도 importer가 실제 결과 루트를 찾아 표준 위치에 넣는다.

## 폴더 규칙

| 경로 | 내용 |
| --- | --- |
| `configs/haft-v1.json` | 실제 사용한 HAFT 설정 |
| `experiments/matrix-v1.json` | 데이터셋·시드·삭제 시나리오·실험 규격 |
| `results/validation/<job>/` | Validation CSV·JSON·로그·삭제 ID·배치 일정 |
| `results/public/<job>/` | Public CSV·JSON·로그·삭제 ID·배치 일정 |
| `reports/validation/` | 검증된 Validation 집계와 그래프 |
| `reports/public/` | 검증된 Public 집계와 그래프 |
| `runs/gpu-validation-v1/` | 로컬 전체 Validation 모델·확률·체크포인트 |
| `runs/gpu-public-v1/` | 로컬 전체 Public 모델·확률·체크포인트 |
| `data/<dataset>-<seed>/` | 재생성한 데이터·분할 manifest·별도 Holdout 정답 |

`job` 예: `cifar10-21-S1`. 각 작업 안에서 Early/Late 및 M0~M4를 모두 계산한다. `metrics.csv`는 방법·시점·예측 방식·평가 집합별 행을 가진다. 시드를 독립 표본 수 이상으로 부풀리지 않으며, `HAFT_no_history`는 M2와 같은 조건이다.

## 설치 및 데이터 재생성

Python 3.11~3.13을 사용한다. GPU 실험은 Windows RTX 3070, Python 3.13, torch 2.8.0 / torchvision 0.23.0 CUDA 12.8, NumPy 2.2.4로 수행했다. 세부 실제 버전은 각 작업의 `environment.json`이 기준이다.

```powershell
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

GPU용 torch/torchvision은 [PyTorch 공식 안내](https://pytorch.org/get-started/previous-versions/#v2-8-0)에 맞게 설치한다. 원본 이미지 데이터셋은 각 배포처에서 직접 다운로드하며, 다른 데이터셋의 사용 조건을 이 저장소가 대체하지 않는다.

```powershell
python -m haft.run prepare --dataset cifar10 --seed 21 --output data/cifar10-21
python -m haft.run prepare --dataset cifar10 --seed 42 --output data/cifar10-42
python -m haft.run prepare --dataset svhn --seed 21 --output data/svhn-21
python -m haft.run prepare --dataset svhn --seed 42 --output data/svhn-42
```

각 명령은 `dataset.npz`, `split_manifest.csv`, `dataset_manifest.json`, `holdout_inputs.npz`, `holdout_labels.npz`를 생성한다. 원본 이미지 ID와 분할을 검증하려면 이 manifest를 사용한다. 최초 노드에서 생성한 data 폴더는 이번 결과 수집에 포함되지 않았다. 저장소의 행 ID·시드·분할 코드는 보존했지만, 원본 인덱스 기준 분할 중복 검증을 이미 독립 완료했다고 주장하지 않는다. Holdout 정답은 학습·설정 선택에서 읽지 않는다.

## 전체 모델과 확률 파일 받기

[Releases](https://github.com/arpklas123/haft-test/releases)에서 두 artifact ZIP과 SHA-256 파일을 받는다. `.pt` 모델·체크포인트와 `.npz` 예측 원자료는 Git 이력 대신 Release asset으로 공유한다. 각 ZIP 안의 `release_manifest.json`은 공개 파일과 원본 파일의 해시를 기록한다. 개인 PC 경로·호스트명만 공개용 metadata에서 정리했으며 수치·배치·시드·가중치는 유지했다.

ZIP은 `runs/` 아래에 풀거나 다음 importer를 사용한다. 목적 폴더가 이미 있으면 덮어쓰지 않고 중단한다.

```powershell
python -m scripts.import_results ./gpu-validation-v1-artifacts.zip --stage validation
python -m scripts.import_results ./gpu-public-v1-artifacts.zip --stage public
```

전체 artifact는 원본 모델 pickle을 포함한다. 해당 연구에서 직접 만든 신뢰 가능한 체크포인트만 로드하며, 최종 모델 비교에서는 `weights_only=True`를 사용한다.

## 결과 재계산

```powershell
python -m haft.analyze --source runs/gpu-validation-v1 --output output/analysis --stage validation
python -m haft.analyze --source runs/gpu-public-v1 --output output/public-analysis --stage public
```

분석은 `metrics.csv`를 바꾸지 않고 저장된 확률에서 Accuracy·CE·Prediction Gap·MIA를 다시 계산한다. 공개 보고서는 raw 절대 경로 대신 저장소 상대 경로를 사용한다. Release를 받은 뒤 분석을 다시 만들면 그 작업 공간의 로컬 경로로 별도 보고서가 생성된다.

## 새 실험과 최종 평가

Validation은 `START_GPU.cmd`, Public은 프로젝트 루트의 `START_PUBLIC_TEST.cmd`로 실행한다. Public runner는 Validation과 코드·설정 해시가 같아야 실행되며, 모델 128개가 Validation 모델과 같은지 검사한다. 설정이 바뀐 새 연구는 별도 실험 버전·출력 디렉터리를 사용한다. 이미 본 Public 결과를 이용해 v1을 재튜닝하지 않는다.

현재 공유된 결과는 Validation과 Public 단계다. Holdout, Aegis 및 모델 개선 B0~B3까지 완료된 과제 전체를 의미하지 않는다.
