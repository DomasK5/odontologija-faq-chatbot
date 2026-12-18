import json
import sys
import time
from datetime import datetime
from pathlib import Path

import openpyxl
from src.rag_bot import DentalRAGChatbot

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


TEMPLATE_PATH = Path("FAQ_Benchmark_LT.xlsx")
QUESTIONS_PATH = Path("data/benchmark_questions.json")
OUTPUT_XLSX = Path("results/FAQ_Benchmark_LT_filled.xlsx")
OUTPUT_JSON = Path("results/benchmark_raw_log.json")


def run_benchmark() -> None:
    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(
            f"Nerastas šablonas {TEMPLATE_PATH}. Įkelkite FAQ_Benchmark_LT.xlsx į projekto šakninį aplanką."
        )
    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Nerastas testinių klausimų failas {QUESTIONS_PATH}."
        )

    OUTPUT_XLSX.parent.mkdir(parents=True, exist_ok=True)

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    if len(questions) != 20:
        raise ValueError(f"Tikėtasi lygiai 20 benchmarko klausimų, rasta: {len(questions)}")

    bot = DentalRAGChatbot(language="lt")
    wb = openpyxl.load_workbook(TEMPLATE_PATH)

    # 1. Užpildome metaduomenis lape „Rezultatai“ (tikslūs geltoni langeliai C12, C13, C14)
    ws_res = wb["Rezultatai"]
    ws_res["C12"] = (
        "Customer Service Chatbot – Odontologijos klinika „Šypsenos studija“ "
        "(Generative model + Hybrid RAG)"
    )
    ws_res["C13"] = (
        f"Kodas: v1.5 | Hybrid Retriever: {bot.EMBEDDING_MODEL_NAME} + Char TF-IDF(3-5, klausimai) | "
        f"Generator: {bot.GEN_MODEL_NAME} ({bot.dtype_used}, CPU) | "
        f"Duomenys: {bot.metadata['data_version']} ({len(bot.faqs)} DUK)"
    )
    ws_res["C14"] = (
        f"{datetime.now().strftime('%Y-%m-%d %H:%M')} | "
        f"threshold={bot.similarity_threshold}, top_k={bot.top_k}, "
        f"temp=0.2, top_p=0.8, top_k_gen=20, rep_penalty=1.05, seed=42, "
        f"max_new_tokens={bot.max_new_tokens}, enable_thinking=False"
    )

    # 2. Vykdome 20 klausimų visiškai izoliuotai (use_history=False) ir pildome lapą „Bandymas“ (eilutės 6–25)
    ws_test = wb["Bandymas"]
    raw_log = []

    print("Pradedamas 20 klausimų benchmarkas (izoliuotas režimas, LT)...\n")
    total_start = time.time()

    for idx, item in enumerate(questions):
        row = 6 + idx  # D1 -> 6 eilutė, ..., N5 -> 25 eilutė
        q_id = item["id"]
        question = item["question"]
        expected = item["expected"]

        t0 = time.time()
        res = bot.answer(question, use_history=False)
        elapsed = round(time.time() - t0, 2)

        # Pildome C (klausimas), D (laukiamas), E (tikras atsakymas), G (diagnostika / šaltinis)
        # Stulpelį F (Balas 0 / 1) paliekame tuščią sąžiningam rankiniam įvertinimui
        ws_test.cell(row=row, column=3, value=question)
        ws_test.cell(row=row, column=4, value=expected)
        ws_test.cell(row=row, column=5, value=res["answer"])
        ws_test.cell(
            row=row,
            column=7,
            value=(
                f"Status: {res['status']} | Panašumas: {res['top_score']} | "
                f"Rasti faktai: {', '.join(res['matched_ids'])} | Laikas: {elapsed}s"
            ),
        )

        raw_log.append(
            {
                "id": q_id,
                "group": item["group"],
                "question": question,
                "expected": expected,
                "actual": res["answer"],
                "status": res["status"],
                "top_score": res["top_score"],
                "matched_ids": res["matched_ids"],
                "elapsed_sec": elapsed,
            }
        )

        print(f"[{idx+1:02d}/20] {q_id} ({elapsed}s | score={res['top_score']} | {res['status']})")
        print(f"   K: {question}")
        print(f"   A: {res['answer']}\n")

    wb.save(OUTPUT_XLSX)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(raw_log, f, ensure_ascii=False, indent=2)

    total_time = round(time.time() - total_start, 1)
    print("=" * 68)
    print(f"Baigta per {total_time} s!")
    print(f"Excel rezultatai išsaugoti: {OUTPUT_XLSX}")
    print(f"Pilnas JSON žurnalas:       {OUTPUT_JSON}")
    print("Kitas žingsnis: peržiūrėkite atsakymus, įrašykite 0/1 į F6:F25 ir užpildykite klaidų analizę lape „Rezultatai“.")


if __name__ == "__main__":
    run_benchmark()