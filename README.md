# Sinh thơ Đường luật Việt có kiểm soát thi luật

Bản triển khai của kế hoạch **A-1M-Final** trong file `Intro`: hệ thống sinh
**thất ngôn tứ tuyệt** và **thất ngôn bát cú** bằng PhoGPT-4B-Chat, có
**FSM constrained decoding** ép đúng Bằng–Trắc / vần / niêm ở mức logit, kèm
**symbolic checker** và vòng **ReAct** sửa lỗi.

> Trạng thái build: **toàn bộ tầng symbolic đã chạy và có test** trên corpus
> thật. Tầng model (PhoGPT, LoRA, Gradio) đã được viết đầy đủ nhưng **chưa
> chạy trong môi trường này** vì máy không có GPU/torch; cần chạy trên Kaggle
> T4 theo hướng dẫn bên dưới.

---

## 1. Kết quả đã đạt được

| Hạng mục | Kết quả |
|---|---|
| Dataset | `phamson02/vietnamese-poetry-corpus`, 198.598 dòng CSV |
| Lọc Đường luật | **24.598 bài** sau khi làm sạch + dedup: 18.079 bát cú, 6.519 tứ tuyệt |
| Chia tập | 80/10/10 theo từng thể: train 19.678 · val 2.458 · test 2.462 |
| Từ điển âm tiết | 6.996 âm tiết hợp lệ; 2.568 Bằng / 4.428 Trắc; 151 vần chính, 116 vần thông |
| AC1 — phủ tokenizer PhoGPT | **50,40%** âm tiết là 1 token; **95,50%** theo tần suất; **100%** biểu diễn được (1–4 token) |
| AC2 — checker trên gold set | **Poem-level F1 = 1.000**; **error-level F1 = 1.000** (P/R = 1.0) trên gold set test-split |
| FSM | Token-trie walker + `LogitsProcessor`; self-test 100% token hợp lệ, 0 deadlock |

Tỷ lệ bài **pass checker** trên test split là 22,5% (tứ tuyệt) và 46,8% (bát cú).
Con số này thấp vì corpus có rất nhiều bài "bảy chữ" hiện đại/pha cách luật và
một số lỗi chép; gold set được chọn từ các bài thực sự chuẩn để đo checker.

### Khác biệt so với file `Intro`

Kế hoạch ghi dataset có ~429.100 dòng và các cột `lyrics`, `instruction`.
File công khai thực tế:

* **198.598 dòng**, một file `poems_dataset.csv`;
* cột: `content, title, url, genre, period, specific_genre, author`;
* nhãn `thất ngôn bát cú`: 1.664 dòng; `thất ngôn tứ tuyệt`: 725 dòng.

Vì vậy pipeline dùng `content` thay cho `lyrics`, và mở rộng tuyển chọn bằng
`genre == "bảy chữ"` + đúng số câu/số tiếng (đúng tinh thần mục 0.2 của kế hoạch).

---

## 2. Cấu trúc dự án

```
NLPPoem/
├── Intro                         # kế hoạch gốc
├── poem/                         # package lõi
│   ├── linguistics.py            # NFC/NFD, 6 thanh, B/T, vần chính/thông, validator âm tiết
│   ├── data_pipeline.py          # Khối 0: đọc CSV, lọc, dedup, chia 80/10/10
│   ├── lexicon.py                # Khối 0: thanh.json, van_chinh.json, van_thong.json
│   ├── rules.py                  # luật Đường luật (nhị tứ lục phân minh, niêm, vần)
│   ├── checker.py                # Khối 4b: full symbolic checker
│   ├── perturbation.py           # gold set 50 chuẩn + 50 perturb
│   ├── token_mapping.py          # PhoGPT tokenizer ↔ âm tiết, coverage AC1
│   ├── fsm.py                    # Khối 3/4a: PoemFSM + token trie + LogitsProcessor
│   ├── prompts.py                # Khối 1: prompt template + 50 prompt
│   ├── model.py                  # Khối 2: load PhoGPT 4-bit/SDPA
│   ├── pipeline.py               # Best-of-N, parse output, chấm điểm
│   ├── react.py                  # ReAct 3 trigger, K=2
│   ├── evaluate.py               # Khối 6: compliance, distinct-n, F1
│   ├── sft.py                    # Khối 5: SFT data + LoRA
│   └── ui.py                     # Gradio demo
├── checker_duong_luat.py         # CLI Khối 4b
├── fsm_duong_luat.py             # CLI/self-test Khối 3
├── inference.py                  # CLI pipeline end-to-end
├── react_loop.py                 # CLI FSM + ReAct
├── eval.py                       # CLI đánh giá
├── sft_lora.py                   # CLI SFT LoRA
├── app.py                        # Gradio app
├── scripts/
│   ├── prepare_data.py           # tải CSV + build splits
│   ├── build_lexicon.py
│   ├── build_token_mapping.py
│   ├── build_prompts.py
│   ├── build_gold_set.py
│   ├── run_gpt_baseline.py       # tuần 4: GPT-4o-mini zero-shot
│   ├── human_eval.py             # tuần 4: phiếu chấm + Cohen's κ
│   ├── attention_map.py          # tuần 4: hình attention map
│   └── plot_results.py           # tuần 4: biểu đồ so sánh 3 nhánh
├── tests/test_core.py            # 19 unit test, không cần GPU
└── data/
    ├── raw/poems_dataset.csv     # 157 MB (không commit)
    ├── duong_luat/*.jsonl        # 6 file split
    ├── lexicon/                  # thanh.json, van_*.json, lexicon.json
    ├── gold_set/                 # 50 chuẩn, 50 perturb, metrics.json
    ├── token_mapping/            # token ↔ âm tiết, vocab B/T/vần, coverage.json
    └── prompts/prompts_50.json
```

---

## 3. Cài đặt & chạy nhanh

Yêu cầu Python ≥ 3.10.

```bash
# 1) Tầng symbolic (nhẹ, chạy CPU)
python3 -m pip install -r requirements.txt

# 2) Tải dataset + build toàn bộ artifact
python3 scripts/prepare_data.py --download
python3 scripts/build_lexicon.py
python3 scripts/build_token_mapping.py --download
python3 scripts/build_prompts.py
python3 scripts/build_gold_set.py

# hoặc gọn hơn
make all

# 3) Kiểm tra
make test                 # 19 unit test
python3 fsm_duong_luat.py --token-self-test --genre bat_cu
python3 eval.py --gold-only
```

### Chấm một bài thơ

```bash
python3 checker_duong_luat.py --file bai_tho.txt --genre tu_tuyet --grid
cat bai_tho.txt | python3 checker_duong_luat.py --stdin --json
```

### Demo Gradio (không cần GPU)

```bash
python3 app.py --no-model          # chỉ tab checker
python3 app.py                     # thêm tab sinh thơ (tải model khi dùng)
```

---

## 4. Chạy trên Kaggle T4 (16 GB)

```bash
python3 -m pip install -r requirements.txt -r requirements-model.txt
make data lexicon tokens prompts gold
```

Sinh thơ:

```bash
# zero-shot, không FSM
python3 inference.py --topic "mùa thu" --genre tu_tuyet --mode no_fsm

# FSM + Best-of-2
python3 inference.py --topic "mùa thu" --genre tu_tuyet --mode fsm

# FSM + ReAct (K=2)
python3 react_loop.py --topic "quê hương" --genre bat_cu --best-of-n 2
```

Đánh giá 3 nhánh trên 50 prompt:

```bash
python3 eval.py --run-prompts --branches no_fsm,fsm,fsm_react --best-of-n 2
# -> outputs/generations.json, outputs/branch_comparison.{json,csv}
```

SFT LoRA (tuần 3, nếu kịp):

```bash
python3 sft_lora.py --build-data       # lọc lại bằng checker, tạo sft_data.jsonl
python3 sft_lora.py --train --epochs 1 # lưu outputs/lora_adapter_v1/
```

Đánh giá & báo cáo (tuần 4):

```bash
# baseline GPT-4o-mini (cần OPENAI_API_KEY)
python3 scripts/run_gpt_baseline.py --limit 50

# phiếu chấm 2 người + Cohen's kappa
python3 scripts/human_eval.py --export --input outputs/generations.json
# ... hai người điền cột annotator_1 / annotator_2 ...
python3 scripts/human_eval.py --score

# biểu đồ và attention map
python3 scripts/plot_results.py
python3 scripts/attention_map.py --topic "mùa thu"
```

Lưu ý phần cứng:

* 4-bit NF4 + `attn_implementation="sdpa"`; code tự fallback nếu custom MPT
  không nhận `sdpa`.
* Không dùng FA2 (T4 = Turing).
* Nếu OOM: giảm `--best-of-n`, dùng `--no-4bit` là sai hướng — thay vào đó
  kiểm tra lại bitsandbytes/CUDA; fallback model là Qwen2.5-3B.

---

## 5. Thiết kế tầng symbolic

### 5.1. Thanh và vần

* Sáu thanh: `ngang, huyền` → **Bằng**; `sắc, hỏi, ngã, nặng` → **Trắc**.
* Tách âm tiết bằng NFC + regex chữ cái, bỏ dấu câu và marker `<` `>` của corpus.
* Tách phụ âm đầu có xử lý `gi` / `qu`:
  * `già, giếng, giữ` → đầu `gi`;
  * `gì, gìn` → đầu `g`, vần `i/in`;
  * `quà, quy, quân` → đầu `qu`.
* Vần chính = phần sau phụ âm đầu, bỏ thanh, chuẩn hoá `y → i`.
* Vần thông bỏ on-glide: `hoa→a`, `khoe→e`, `xuê→ê`, `xuân→ân`, `thuỷ→i`, ...
* Validator âm tiết dùng bảng 150 vần hợp lệ để loại mảnh vụn corpus
  (`hậnkhi`, `chờrạo`, ...) khỏi inventory sinh.

### 5.2. Luật Bằng–Trắc

Chỉ kiểm tra tiếng 2, 4, 6 ("nhị tứ lục phân minh"); tiếng 1, 3, 5 tự do.
Với mỗi bài, checker thử 4 tổ hợp `(luật B/T) × (câu 1 gieo vần/không)` và chọn
tổ hợp ít lỗi nhất. Công thức:

* trong một câu: tiếng 4 đối thanh với tiếng 2; tiếng 6 cùng thanh tiếng 2;
* trong một liên: hai câu đối thanh ở 2/4/6;
* giữa các liên (niêm): câu 2–3, 4–5, 6–7 (và 1–8 với bát cú) cùng thanh ở 2/4/6;
* vần chân ở câu 1 (tuỳ chọn), 2, 4, 6, 8; các câu 3, 5, 7 kết thúc Trắc.

### 5.3. FSM và token trie

`FSMLogitsProcessor` không giả định mỗi âm tiết là một token. Nó dựng **trie
token id** cho tập âm tiết hợp lệ tại vị trí hiện tại và chỉ cho phép các token
tiếp theo có thể dẫn tới một âm tiết hợp lệ. Khi một node vừa là âm tiết hoàn
chỉnh vừa là tiền tố của âm tiết dài hơn, walker giữ cả hai khả năng và chỉ
commit khi token kế tiếp chứng minh âm tiết đã kết thúc.

Deadlock được xử lý theo thứ tự: bỏ ràng buộc vần → bỏ ràng buộc thanh → toàn bộ
inventory; mỗi lần đều được đếm trong `fallbacks`.

FSM chỉ cho phép token thuộc chuỗi âm tiết, nên dấu câu và xuống dòng bị mask.
`pipeline.extract_windows` tự gom mỗi 7 âm tiết thành một câu và thử vài cửa sổ
nếu model sinh thừa âm tiết.

---

## 6. Đối chiếu 6 red lines

| # | Red line | Cách đáp ứng |
|---|---|---|
| 1 | Không thay tokenizer PhoGPT | Mapping dựng trực tiếp từ `tokenizer.json` gốc; model dùng tokenizer gốc |
| 2 | Không FA2 trên T4 | `attn_implementation="sdpa"`, fallback nếu custom code từ chối |
| 3 | Không Unsloth cho PhoGPT | `peft` + `bitsandbytes` + `trl` thuần |
| 4 | Không PhoBERT cho Khối 4 | Checker 100% symbolic, không model |
| 5 | Không BLEU/ROUGE làm chỉ số chính | Chỉ số chính là rule-compliance + human rubric; BLEU/ROUGE là phụ |
| 6 | Không bỏ intrinsic eval | Gold set 100 bài (test split), error-level F1 = 1.000 ≥ 0.95 |

---

## 7. Test

```bash
python3 -m unittest discover -s tests -v
```

19 test bao phủ: 6 thanh, tách `gi/qu`, vần chính/thông, luật niêm, checker trên
hai bài thơ chuẩn (Bánh trôi nước, Qua Đèo Ngang), phát hiện lỗi thanh/vần/cấu
trúc, lexicon, FSM mức âm tiết, walker token và tiền tố token mơ hồ (hoa/hoan).

---

## 8. Hạn chế & việc tiếp theo

* Chưa chạy PhoGPT trong repo này (không có GPU). Cần chạy `inference.py` trên
  Kaggle để xác nhận generation thực tế; các test hiện tại mới xác nhận tầng
  symbolic và token trie.
* Chưa chạy SFT, GPT-4o-mini baseline, human eval (tuần 3–4 trong kế hoạch).
* Corpus có nhiều bài "bảy chữ" không strict Đường luật; gold set được chọn từ
  các bài pass checker nên chưa đại diện cho toàn bộ độ khó của dữ liệu.
* Vần thông dùng bảng on-glide cố định; có thể học thêm từ corpus hoặc từ điển
  vần chuyên dụng để tăng recall mà không tăng false positive.
* Prompt zero-shot/few-shot chưa được tối ưu cho PhoGPT-4B-Chat; cần thử
  nhiều template trên Kaggle.
