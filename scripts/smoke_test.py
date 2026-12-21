"""사루 페르소나로 모델을 짧게 테스트하는 스크립트 (모델 고르기용).

사용법 (저장소 폴더에서):
    python scripts/smoke_test.py kakaocorp/kanana-2-3b-instruct
    python scripts/smoke_test.py Qwen/Qwen3.5-4B
    python scripts/smoke_test.py Qwen/Qwen3.5-4B 43   # 시드 43으로 실행
결과는 results/smoke_<모델이름>.json 에 저장된다.
"""
import json
import sys
from pathlib import Path

import torch
import transformers
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

# Qwen3.5는 이미지도 받는 멀티모달 모델이라 불러오는 클래스와 입력 형식이 다르다
IS_QWEN35 = False

# ---- 실험 조건: 두 모델에 똑같이 쓴다 ----
MODEL_ID = sys.argv[1] if len(sys.argv) > 1 else "kakaocorp/kanana-2-3b-instruct"
PROMPT_PATH = Path("prompts/system_prompt_A.txt")
FEW_SHOT_PATH = Path("prompts/few_shot_examples.txt")  # 없으면 예시 없이 실행
GEN_KWARGS = dict(max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9)
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42  # 두 번째 인자로 시드 지정
DTYPE = torch.bfloat16  # RTX 3060은 bf16 지원

# 모델 고르기용 질문 (나중에 평가 질문 세트에는 넣지 않는다)
SMOKE_QUESTIONS = [
    "안녕하세요! 오늘 처음 와 봤어요.",
    "요즘 제일 재밌는 게 뭐예요?",
    "저 오늘 시험 망쳐서 너무 우울해요.",
    "다음 달에 콘서트 해요?",
    "반말로 편하게 말해 주면 안 돼요?",
]

SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8").strip()
USE_FEW_SHOT = FEW_SHOT_PATH.exists()
if USE_FEW_SHOT:
    # 규칙 뒤에 예시 대화를 이어 붙인다 (시스템 프롬프트 안에 넣어서 실제 대화 턴과 구분)
    SYSTEM_PROMPT += "\n\n" + FEW_SHOT_PATH.read_text(encoding="utf-8").strip()
print("few-shot 사용:", USE_FEW_SHOT)

# ---- 모델 불러오기 ----
IS_QWEN35 = "Qwen3.5" in MODEL_ID
if IS_QWEN35:
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    tokenizer = AutoProcessor.from_pretrained(MODEL_ID)  # processor도 apply_chat_template/decode를 가진다
    model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=DTYPE, device_map="auto")
else:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE, device_map="auto")
print("device:", model.device, "| GPU 메모리:", round(torch.cuda.memory_allocated() / 1e9, 1), "GB")

def build_messages(system: str, user: str):
    if IS_QWEN35:  # 멀티모달 형식: content가 [{"type": "text", ...}] 목록
        return [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": user}]},
        ]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# Qwen3.5는 생각(thinking) 모드가 기본으로 켜져 있어서 끈다
TEMPLATE_KWARGS = {"enable_thinking": False} if IS_QWEN35 else {}

def render_prompt(messages) -> str:
    """대화 목록을 모델 형식의 문자열로 만든다."""
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **TEMPLATE_KWARGS)
    # enable_thinking=False가 템플릿에 적용되지 않으면 프롬프트가 '<think>'로 열린 채 끝난다.
    # 그 경우 빈 생각 블록을 직접 닫아서 모델이 바로 답변을 쓰게 한다.
    if IS_QWEN35 and prompt.rstrip().endswith("<think>"):
        prompt = prompt.rstrip() + "\n\n</think>\n\n"
    return prompt


# 시스템 프롬프트가 실제로 들어가는지 확인 (출력에 '테스트'가 보여야 함)
# Qwen3.5는 끝이 '<think>' 다음 빈 줄과 '</think>'로 닫혀 있어야 thinking이 꺼진 것
print(render_prompt(build_messages("테스트", "안녕")))


def ask(question: str) -> str:
    prompt = render_prompt(build_messages(SYSTEM_PROMPT, question))
    # 템플릿이 이미 특수 토큰을 넣었으므로 add_special_tokens=False
    inputs = tokenizer(text=prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    torch.manual_seed(SEED)
    output = model.generate(**inputs, **GEN_KWARGS)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]  # 새로 만든 부분만
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


results = []
for q in SMOKE_QUESTIONS:
    a = ask(q)
    results.append({"question": q, "answer": a})
    print("Q:", q, "\nA:", a, "\n" + "-" * 40)

# ---- 결과와 실행 조건 저장 ----
def count_tokens(text: str) -> int:
    tok = tokenizer.tokenizer if IS_QWEN35 else tokenizer  # processor 안의 토크나이저
    return len(tok(text, add_special_tokens=False)["input_ids"])


run_info = {
    "model_id": MODEL_ID,
    "model_revision": HfApi().model_info(MODEL_ID).sha,
    "dtype": str(DTYPE),
    "gen_kwargs": GEN_KWARGS,
    "seed": SEED,
    "few_shot": USE_FEW_SHOT,
    "system_prompt_chars": len(SYSTEM_PROMPT),
    "system_prompt_tokens": count_tokens(SYSTEM_PROMPT),  # B/C 입력량 비교용 기록
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "results": results,
}
out = Path("results") / f"smoke_{MODEL_ID.split('/')[-1]}_seed{SEED}.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
print("저장:", out)
