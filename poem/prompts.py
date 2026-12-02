"""Khối 1 — prompt templates for PhoGPT and the 50-prompt evaluation set."""
from __future__ import annotations

import json
from pathlib import Path

from .constants import BAT_CU, GENRE_LABEL, PROMPTS, TU_TUYET

FEW_SHOT = {
    TU_TUYET: """Ví dụ (thất ngôn tứ tuyệt, vần "on"):
Thân em vừa trắng lại vừa tròn
Bảy nổi ba chìm với nước non
Rắn nát mặc dầu tay kẻ nặn
Mà em vẫn giữ tấm lòng son""",
    BAT_CU: """Ví dụ (thất ngôn bát cú, vần "a"):
Bước tới Đèo Ngang bóng xế tà
Cỏ cây chen đá lá chen hoa
Lom khom dưới núi tiều vài chú
Lác đác bên sông chợ mấy nhà
Nhớ nước đau lòng con quốc quốc
Thương nhà mỏi miệng cái gia gia
Dừng chân đứng lại trời non nước
Một mảnh tình riêng ta với ta""",
}


def build_instruction(topic: str, genre: str, few_shot: bool = True) -> str:
    label = GENRE_LABEL.get(genre, "thất ngôn")
    n_lines = 8 if genre == BAT_CU else 4
    parts = [
        f"Hãy sáng tác một bài thơ {label} gồm {n_lines} câu, mỗi câu đúng 7 tiếng, "
        f"về chủ đề: {topic}.",
        "Bài thơ phải tuân thủ luật Bằng–Trắc của Đường luật, "
        "gieo vần ở cuối các câu chẵn và giữ niêm giữa các câu liền kề.",
    ]
    if few_shot:
        parts.append(FEW_SHOT[genre])
        parts.append("Chỉ trả lời bài thơ mới, không giải thích.")
    return "\n\n".join(parts)


def build_prompt(
    topic: str,
    genre: str,
    tokenizer=None,
    few_shot: bool = True,
    trailing_space: bool = True,
) -> str:
    """Build the model input.

    When a tokenizer with a chat template is supplied (PhoGPT does), the
    official ``### Câu hỏi / ### Trả lời`` format is used.  Otherwise a plain
    instruction format is returned.
    """
    instruction = build_instruction(topic, genre, few_shot=few_shot)
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": instruction}]
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            prompt = f"### Câu hỏi: {instruction}\n### Trả lời:"
    else:
        prompt = f"### Câu hỏi: {instruction}\n### Trả lời:"
    if trailing_space and not prompt.endswith(" "):
        prompt += " "
    return prompt


def build_repair_prompt(
    topic: str,
    genre: str,
    poem_text: str,
    errors: list,
    tokenizer=None,
    few_shot: bool = False,
) -> str:
    """ReAct-style feedback prompt after a failed check."""
    label = GENRE_LABEL.get(genre, "thất ngôn")
    feedback = "\n".join(
        f"- Câu {e['line'] + 1}"
        + (f", tiếng {e['syllable'] + 1}" if e["syllable"] >= 0 else "")
        + f": {e['message']}"
        for e in errors[:8]
    )
    instruction = (
        f"Bài thơ {label} dưới đây chưa đúng luật:\n{poem_text}\n\n"
        f"Lỗi phát hiện:\n{feedback}\n\n"
        f"Hãy sửa lại thành một bài thơ {label} đúng luật về chủ đề: {topic}. "
        "Chỉ trả lời bài thơ đã sửa, không giải thích."
    )
    return build_prompt(topic, genre, tokenizer=tokenizer, few_shot=few_shot)


# 50 topics, alternating the two forms (25 each).  Deliberately concrete so
# that zero-shot generations stay comparable.
TOPICS = [
    "mùa xuân", "mùa thu", "ánh trăng", "quê hương", "tình bạn",
    "cơn mưa", "núi rừng", "dòng sông", "hoa sen", "người mẹ",
    "thầy cô", "mái trường", "tuổi trẻ", "tình yêu", "nỗi nhớ",
    "chia ly", "sum họp", "mùa hạ", "mùa đông", "biển cả",
    "con thuyền", "cánh đồng", "làng quê", "phố phường", "ánh nắng",
    "hoàng hôn", "bình minh", "chim én", "cây tre", "đêm khuya",
    "trà đạo", "bánh chưng", "Tết Nguyên Đán", "người lính", "biên cương",
    "hải đăng", "con đường", "ước mơ", "thời gian", "ký ức",
    "tình mẫu tử", "tình phụ tử", "lòng nhân ái", "sự kiên trì", "hy vọng",
    "hòa bình", "non nước", "cổ tích", "đất nước", "nhân sinh",
]


def build_prompt_set() -> list[dict]:
    rows = []
    for i, topic in enumerate(TOPICS, 1):
        genre = TU_TUYET if i % 2 == 1 else BAT_CU
        rows.append(
            {
                "id": f"p{i:02d}",
                "topic": topic,
                "genre": genre,
                "genre_label": GENRE_LABEL[genre],
            }
        )
    return rows


def write_prompt_set(out_dir: Path = PROMPTS) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "prompts_50.json"
    path.write_text(
        json.dumps({"count": len(TOPICS), "prompts": build_prompt_set()},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def load_prompt_set(path: Path = PROMPTS / "prompts_50.json") -> list[dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d.get("prompts", d)
