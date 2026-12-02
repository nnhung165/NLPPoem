PY ?= python3
DATA := data/duong_luat
LEX := data/lexicon/lexicon.json
TOK := data/token_mapping/phogpt_syllables.json
GOLD := data/gold_set/duong_luat_chuan_50.json

.PHONY: help setup setup-model data lexicon tokens prompts gold all test check simulate demo eval clean

help:
	@echo "make setup        # core deps (pandas, tokenizers)"
	@echo "make setup-model  # torch/transformers/peft/trl/gradio (GPU)"
	@echo "make data         # download CSV + build 80/10/10 splits"
	@echo "make lexicon      # tone/rhyme lexicons"
	@echo "make tokens       # PhoGPT token <-> syllable mapping + AC1 coverage"
	@echo "make prompts      # 50-prompt evaluation set"
	@echo "make gold         # 50 clean + 50 perturbed gold set + F1"
	@echo "make all          # data -> lexicon -> tokens -> prompts -> gold"
	@echo "make test         # unit tests (no GPU)"
	@echo "make check        # FSM token-trie self-test"
	@echo "make simulate     # sample 3 poems from the symbolic FSM"
	@echo "make eval         # gold-set metrics"
	@echo "make demo         # Gradio app"

setup:
	$(PY) -m pip install -r requirements.txt

setup-model:
	$(PY) -m pip install -r requirements.txt -r requirements-model.txt

data:
	$(PY) scripts/prepare_data.py --download

lexicon:
	$(PY) scripts/build_lexicon.py

tokens:
	$(PY) scripts/build_token_mapping.py --download

prompts:
	$(PY) scripts/build_prompts.py

gold:
	$(PY) scripts/build_gold_set.py

all: data lexicon tokens prompts gold

test:
	$(PY) -m unittest discover -s tests -v

check:
	$(PY) fsm_duong_luat.py --token-self-test --genre tu_tuyet
	$(PY) fsm_duong_luat.py --token-self-test --genre bat_cu

simulate:
	$(PY) fsm_duong_luat.py --simulate 3 --genre tu_tuyet

eval:
	$(PY) eval.py --gold-only

demo:
	$(PY) app.py

clean:
	rm -rf outputs/* __pycache__ poem/__pycache__ scripts/__pycache__ tests/__pycache__
