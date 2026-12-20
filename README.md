# AI 아티스트 페르소나 기억·일관성 실험

가상 AI 아티스트 페르소나를 Hugging Face 오픈소스 LLM으로 구현하고, **대화 기억 방식**에 따라 다음이 어떻게 달라지는지 비교하는 실험입니다.

- **기억 정확도**: 팬이 이전에 말한 정보를 정확히 기억하는가
- **페르소나 일관성**: 말투, 설정, 취향이 대화가 길어져도 유지되는가
- **답변 태도**: 모르는 것을 아는 척하지 않고, 부적절한 요청을 안전하게 거절하는가

## 가설

이전 대화를 요약한 메모리를 넣어 주면, 프롬프트만 쓰거나 최근 대화를 그대로 붙이는 것보다 기억 정확도와 일관성이 높아진다.

## 비교 조건

한 번에 변수 하나만 바꿉니다.

| 조건 | 입력 구성 |
| --- | --- |
| A | 페르소나 프롬프트만 |
| B | A + 최근 대화 원문 |
| C | A + 대화 요약 메모리 |

- B와 C의 입력 토큰 양을 맞추거나 기록합니다.
- C의 요약 생성 방법은 조건으로 고정해 기록합니다.

## 진행 원칙

- 평가 질문과 채점 기준은 실험 전에 먼저 확정하고, 결과를 본 뒤 바꾸지 않습니다. 확정 시점에 `git tag eval-v1`을 붙입니다.
- 모델, 프롬프트, 온도 등 실험 조건을 모두 기록합니다.
- 점수뿐 아니라 틀린 사례를 직접 읽고 원인을 오류 분석표로 정리합니다.

## 페르소나: 사루 (SARU)

완전 긍정 에너지의 솔로 AI 아이돌(메인 댄서 겸 보컬). 해요체만 쓰고, 팬을 "나나", 자신을 "사루"라고 부릅니다.

- 조건 A 프롬프트: [`prompts/system_prompt_A.txt`](prompts/system_prompt_A.txt)
- 채점용 규칙표(설정 사실, 말투 규칙 S1~S7, 모를 때 쓰는 문장): [`configs/persona_rules.json`](configs/persona_rules.json)
- 설계 과정: [`docs/01_persona_and_model.md`](docs/01_persona_and_model.md)

## 진행 상황

| 단계 | 내용 | 상태 |
| --- | --- | --- |
| 1. 준비 | 페르소나 설계, 모델 후보 비교, 개발환경 구축 | 진행 중 (아래 참고) |
| 2. 가설 확정 | | 예정 |
| 3. 조건 A/B/C 구현 | | 예정 |
| 4. 평가 데이터 | 팬 질문 30~50개 (기억, 일관성, 안전, 모르는 사실 유형), 정보를 심는 이전 대화 스크립트 | 예정 |
| 5. 지표 | 기억 정답률, 말투·설정 일관성, 모르면 모른다고 한 비율 | 예정 |
| 6. 결과 정리 | 표와 오류 사례 분석 | 예정 |

1단계에서 끝낸 것:
- 페르소나 "사루" 확정, 조건 A 프롬프트와 채점 규칙표 작성 (2026-12-17)
- 모델 후보 3개 조사: Kanana 2 3B, Qwen3.5 4B, Gemma 4 E4B (모델 카드 기준)
- 개발환경을 Colab에서 로컬 WSL + RTX 3060 12GB(bf16)로 전환
- Kanana 2 3B, Qwen3.5 4B 스모크 테스트 (질문 5개, 질문당 1회 샘플)

1단계에 남은 것:
- 모델 확정
- 인사말 규칙("나나, 좋은 아침!") 수정 여부 결정

날짜별 기록은 [`daily_log.csv`](daily_log.csv)에 있습니다.

## 폴더 구조

```
ai-artist-persona-memory/
├── README.md
├── requirements.txt
├── daily_log.csv    # 날짜별 진행 기록
├── docs/            # 설계 문서
├── prompts/         # system_prompt_A.txt (조건 A 페르소나 프롬프트)
├── configs/         # persona_rules.json (채점용 규칙표)
├── scripts/         # smoke_test.py 등 실행 스크립트
├── data/            # 평가 질문, 대화 스크립트 (다음 단계)
└── results/         # 모델 출력과 실행 조건 JSON
```

## 실행 환경

| 항목 | 값 |
| --- | --- |
| OS | Windows + WSL (Linux) |
| GPU | NVIDIA GeForce RTX 3060, VRAM 12GB |
| 정밀도 | bf16 |
| 생성 설정 (스모크 테스트) | `max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9`, seed 42 |

자세한 설치 과정은 [`docs/03_setup_local_wsl.md`](docs/03_setup_local_wsl.md)에 있습니다.

## 실행 방법

```bash
# 1) 가상환경
python3 -m venv .venv
source .venv/bin/activate

# 2) PyTorch: https://pytorch.org/get-started/locally/ 에서 내 CUDA에 맞는 명령어로 설치
# 3) 나머지 패키지
pip install -r requirements.txt

# 4) GPU 확인
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 5) 모델 스모크 테스트 (저장소 폴더에서 실행, 처음 실행 시 모델 자동 다운로드)
python scripts/smoke_test.py kakaocorp/kanana-2-3b-instruct
python scripts/smoke_test.py Qwen/Qwen3.5-4B
```

결과는 `results/smoke_<모델이름>.json`에 모델 버전(커밋 해시), dtype, 생성 설정, 시드, 패키지 버전과 함께 저장됩니다.

## 결과

실험 진행 후 표와 오류 사례 분석을 추가합니다.
