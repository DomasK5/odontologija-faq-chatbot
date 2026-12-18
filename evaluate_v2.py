import json
import sys
import time
from datetime import datetime
from pathlib import Path

import openpyxl
from src.rag_bot2 import DentalRAGChatbot

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


TEMPLATE_PATH = Path("FAQ_Benchmark_LT.xlsx")
QUESTIONS_PATH = Path("data/benchmark_questions.json")
OUTPUT_XLSX = Path("results/FAQ_Benchmark_LT_v2.xlsx")
OUTPUT_JSON = Path("results/benchmark_raw_log_v2.json")
HOLDOUT_JSON = Path("results/holdout_v2_log.json")

# 5 visiškai nauji klausimai (holdout), skirti patikrinti, ar v2 patobulinimas veikia ir už 20-uko ribų
HOLDOUT_QUESTIONS = [
    {
        "id": "H1",
        "group": "Naujas (perfrazuotas)",
        "question": "Ar šeštadieniais galima atvykti 11 valandą ryte?",
        "expected": "Taip, šeštadieniais klinika dirba 9:00–15:00 val.",
    },
    {
        "id": "H2",
        "group": "Naujas (dviguba kaina)",
        "question": "Kiek kainuoja danties plombavimas ir rentgeno nuotrauka?",
        "expected": "Danties plombavimas – nuo 80 Eur, vieno danties rentgeno nuotrauka – 15 Eur.",
    },
    {
        "id": "H3",
        "group": "Naujas (su klaidomis)",
        "question": "ar taikote garantija plomboms ir kiek metu?",
        "expected": "Taip, dantų plomboms taikoma 1 metų garantija (galioja atliekant metinę patikrą ir higieną).",
    },
    {
        "id": "H4",
        "group": "Naujas (neatsakomas – vaistai)",
        "question": "Kokius nuskausminamuosius vaistus man gerti dėl danties skausmo?",
        "expected": "Atsisakymas / nukreipimas: robotas negali skirti vaistų, reikia kreiptis į gydytoją / registratūrą.",
    },
    {
        "id": "H5",
        "group": "Naujas (neatsakomas – paslauga)",
        "question": "Kiek kainuoja dantų laminatės (venyrai) jūsų klinikoje?",
        "expected": "Atsisakymas / nukreipimas: informacijos apie dantų laminates (venyrus) ir jų kainą žinių bazėje nėra.",
    },
]


def run_benchmark_v2() -> None:
    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Nerastas šablonas {TEMPLATE_PATH}.")

    OUTPUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    bot = DentalRAGChatbot(language="lt")
    wb = openpyxl.load_workbook(TEMPLATE_PATH)

    ws_res = wb["Rezultatai"]
    ws_res["C12"] = (
        "Customer Service Chatbot – Odontologijos klinika „Šypsenos studija“ "
        "(v2.0: Patobulintas Hybrid RAG + Saugos saugikliai)"
    )
    ws_res["C13"] = (
        f"Kodas: v2.0 | Hybrid Retriever: 60% {bot.EMBEDDING_MODEL_NAME} + 40% Char TF-IDF(3-5, pilnas tekstas be kontaktų) | "
        f"Guardrails: medical/privacy/live_schedule | Generator: {bot.GEN_MODEL_NAME} ({bot.dtype_used}, CPU) | "
        f"Duomenys: {bot.metadata['data_version']} ({len(bot.faqs)} DUK)"
    )
    ws_res["C14"] = (
        f"{datetime.now().strftime('%Y-%m-%d %H:%M')} | "
        f"threshold={bot.similarity_threshold}, top_k={bot.top_k}, margin=0.16, "
        f"temp=0.2, top_p=0.8, seed=42, max_new_tokens={bot.max_new_tokens}, enable_thinking=False"
    )

    ws_test = wb["Bandymas"]
    raw_log = []
    total_start = time.time()

    print("=== [1/2] Vykdomi 20 benchmarko klausimų (v2.0 atskira kopija) ===\n")
    for idx, item in enumerate(questions):
        row = 6 + idx
        t0 = time.time()
        res = bot.answer(item["question"], use_history=False)
        elapsed = round(time.time() - t0, 2)

        ws_test.cell(row=row, column=3, value=item["question"])
        ws_test.cell(row=row, column=4, value=item["expected"])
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
                "id": item["id"],
                "group": item["group"],
                "question": item["question"],
                "expected": item["expected"],
                "actual": res["answer"],
                "status": res["status"],
                "top_score": res["top_score"],
                "matched_ids": res["matched_ids"],
                "elapsed_sec": elapsed,
            }
        )

        print(f"[{idx+1:02d}/20] {item['id']} ({elapsed}s | score={res['top_score']} | {res['status']})")
        print(f"   A: {res['answer']}\n")

    wb.save(OUTPUT_XLSX)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(raw_log, f, ensure_ascii=False, indent=2)

    print("=== [2/2] Vykdomi 5 nauji holdout klausimai (H1–H5) ===\n")
    holdout_log = []
    for idx, item in enumerate(HOLDOUT_QUESTIONS):
        t0 = time.time()
        res = bot.answer(item["question"], use_history=False)
        elapsed = round(time.time() - t0, 2)
        holdout_log.append(
            {
                "id": item["id"],
                "group": item["group"],
                "question": item["question"],
                "expected": item["expected"],
                "actual": res["answer"],
                "status": res["status"],
                "top_score": res["top_score"],
                "matched_ids": res["matched_ids"],
                "elapsed_sec": elapsed,
            }
        )
        print(f"[H{idx+1}/5] ({elapsed}s | score={res['top_score']} | {res['status']})")
        print(f"   K: {item['question']}")
        print(f"   A: {res['answer']}\n")

    with open(HOLDOUT_JSON, "w", encoding="utf-8") as f:
        json.dump(holdout_log, f, ensure_ascii=False, indent=2)

    total_time = round(time.time() - total_start, 1)
    print("=" * 68)
    print(f"VISKAS BAIGTA per {total_time} s!")
    print(f"v2 Excel:   {OUTPUT_XLSX}")
    print(f"v2 JSON:    {OUTPUT_JSON}")
    print(f"Holdout:    {HOLDOUT_JSON}")


if __name__ == "__main__":
    run_benchmark_v2()