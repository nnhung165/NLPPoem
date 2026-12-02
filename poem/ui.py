"""Gradio demo (Khối 6 deliverable).

Two modes:

* ``checker`` — paste a poem, see the symbolic verdict with per-syllable
  tone/rhyme diagnostics.  No GPU or model required.
* ``generate`` — prompt PhoGPT and optionally constrain it with the FSM.
"""
from __future__ import annotations

from pathlib import Path

from .checker import check_poem, format_tone_grid
from .constants import BAT_CU, GENRE_LABEL, LEXICON, TOKEN_MAPPING, TU_TUYET
from .lexicon import RhymeLexicon
from .pipeline import checker_only, generate_poem
from .schema import Poem
from .token_mapping import TokenMap


def _load_assets(need_model: bool):
    bundle = None
    lexicon = None
    token_map = None
    if Path(LEXICON / "lexicon.json").exists():
        lexicon = RhymeLexicon.load()
    if Path(TOKEN_MAPPING / "phogpt_syllables.json").exists():
        token_map = TokenMap.from_json()
    if need_model:
        from .model import load_model_and_tokenizer

        bundle = load_model_and_tokenizer()
    return bundle, lexicon, token_map


def _error_rows(result) -> list[list]:
    return [
        [
            e.line + 1,
            (e.syllable + 1) if e.syllable >= 0 else "-",
            e.type,
            e.expected,
            e.actual,
            e.message,
        ]
        for e in result.errors
    ]


def launch(
    share: bool = False,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    enable_generation: bool = True,
):
    try:
        import gradio as gr
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("gradio is not installed: pip install gradio") from exc

    state = {"bundle": None, "token_map": None, "lexicon": None}

    def ensure_assets(model_needed: bool):
        if model_needed and state["bundle"] is None:
            bundle, lexicon, token_map = _load_assets(need_model=True)
            state.update(bundle=bundle, lexicon=lexicon, token_map=token_map)
        elif state["lexicon"] is None:
            _, lexicon, token_map = _load_assets(need_model=False)
            state.update(lexicon=lexicon, token_map=token_map)

    def do_check(poem_text, genre_label, allow_thong):
        genre = TU_TUYET if genre_label == GENRE_LABEL[TU_TUYET] else BAT_CU
        gen = checker_only(poem_text, genre=genre, allow_thong=allow_thong)
        res = gen.result
        return (
            gen.text,
            f"{'PASS' if res.passed else 'FAIL'} — score {res.score:.3f}",
            format_tone_grid(gen.lines, res),
            _error_rows(res),
        )

    def do_generate(topic, genre_label, mode, best_of_n, temperature, seed):
        genre = TU_TUYET if genre_label == GENRE_LABEL[TU_TUYET] else BAT_CU
        ensure_assets(model_needed=True)
        use_fsm = mode in ("FSM", "FSM + ReAct")
        if mode == "FSM + ReAct":
            from .react import generate_with_react

            out = generate_with_react(
                state["bundle"], topic, genre,
                lexicon=state["lexicon"], token_map=state["token_map"],
                use_fsm=True, best_of_n=int(best_of_n),
                temperature=float(temperature), seed=int(seed),
            )
            gen = out.generation
        else:
            gen = generate_poem(
                state["bundle"], topic, genre,
                lexicon=state["lexicon"], token_map=state["token_map"],
                use_fsm=use_fsm, best_of_n=int(best_of_n),
                temperature=float(temperature), seed=int(seed),
            )
        res = gen.result
        return (
            gen.text,
            f"{'PASS' if res.passed else 'FAIL'} — score {res.score:.3f} "
            f"(mode: {mode})",
            format_tone_grid(gen.lines, res),
            _error_rows(res),
        )

    with gr.Blocks(title="Sinh thơ Đường luật Việt") as demo:
        gr.Markdown("# Sinh thơ Đường luật Việt có kiểm soát thi luật")
        with gr.Tab("Kiểm tra bài thơ"):
            poem_in = gr.Textbox(label="Dán bài thơ (mỗi câu một dòng)", lines=9)
            with gr.Row():
                g1 = gr.Dropdown(
                    [GENRE_LABEL[TU_TUYET], GENRE_LABEL[BAT_CU]],
                    value=GENRE_LABEL[TU_TUYET], label="Thể thơ",
                )
                thong = gr.Checkbox(value=True, label="Chấp nhận vần thông")
            check_btn = gr.Button("Kiểm tra", variant="primary")
            poem_out = gr.Textbox(label="Bài thơ đã tách tiếng", lines=9)
            verdict = gr.Textbox(label="Kết luận")
            grid = gr.Textbox(label="Bằng–Trắc (thực tế / mong đợi)", lines=12)
            errs = gr.Dataframe(
                headers=["Câu", "Tiếng", "Loại", "Mong", "Nhận", "Thông báo"],
                label="Lỗi chi tiết",
            )
            check_btn.click(
                do_check, [poem_in, g1, thong],
                [poem_out, verdict, grid, errs],
            )

        if enable_generation:
            with gr.Tab("Sinh bài mới"):
                with gr.Row():
                    topic = gr.Textbox(label="Chủ đề", value="mùa thu")
                    g2 = gr.Dropdown(
                        [GENRE_LABEL[TU_TUYET], GENRE_LABEL[BAT_CU]],
                        value=GENRE_LABEL[TU_TUYET], label="Thể thơ",
                    )
                    mode = gr.Dropdown(
                        ["Không FSM", "FSM", "FSM + ReAct"], value="FSM", label="Chế độ"
                    )
                with gr.Row():
                    best_n = gr.Slider(1, 4, value=2, step=1, label="Best-of-N")
                    temp = gr.Slider(0.1, 1.2, value=0.7, step=0.1, label="Temperature")
                    seed = gr.Number(value=20241202, label="Seed", precision=0)
                gen_btn = gr.Button("Sinh thơ", variant="primary")
                poem_out2 = gr.Textbox(label="Bài thơ", lines=9)
                verdict2 = gr.Textbox(label="Kết luận")
                grid2 = gr.Textbox(label="Bằng–Trắc", lines=12)
                errs2 = gr.Dataframe(
                    headers=["Câu", "Tiếng", "Loại", "Mong", "Nhận", "Thông báo"],
                    label="Lỗi chi tiết",
                )
                gen_btn.click(
                    do_generate, [topic, g2, mode, best_n, temp, seed],
                    [poem_out2, verdict2, grid2, errs2],
                )

    demo.launch(server_name=server_name, server_port=server_port, share=share)
    return demo
