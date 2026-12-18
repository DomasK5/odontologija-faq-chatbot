# Odontologijos klinikos „Šypsenos studija“ DUK pokalbių robotas (Hybrid RAG + Qwen3)

Klientų aptarnavimo (*Customer Service*) dažniausiai užduodamų klausimų (DUK) pokalbių roboto prototipas, sukurtas nuo nulio Python kalba (be gatavų chatbot platformų), naudojant **hibridinę RAG (Retrieval-Augmented Generation)** architektūrą laisvos formos atsakymams. Sistema palaiko lietuvių ir anglų kalbas bei veikia lokaliai centriniame procesoriuje (CPU, be GPU).

## Metodas ir architektūra

Projekte įgyvendintos ir palygintos dvi sistemos versijos:

1. **Pradinė versija (`v1.5`, `src/rag_bot.py`):**
   - Hibridinė paieška: 70 % `intfloat/multilingual-e5-small` + 30 % simbolių n-gramų `TF-IDF (3–5)` ant DUK klausimų (`top_k=2`, slenkstis `0.26`).
   - Atsakymų generavimas: `Qwen/Qwen3-1.7B` (`bfloat16`, CPU, `enable_thinking=False`).
2. **Patobulinta versija (`v2.0`, `src/rag_bot2.py`):**
   - Priešgeneraciniai saugos ir apimties saugikliai (*Guardrails*): blokuoja vaistų/antibiotikų skyrimą, asmeninių paciento įrašų atskleidimą ir realaus laiko laisvų laikų spėliojimą.
   - Patobulinta hibridinė paieška: 60 % `intfloat/multilingual-e5-small` + 40 % pilno teksto simbolių `TF-IDF (3–5)` pašalinus šabloninius kontaktus (`top_k=3`, marža `0.16`, slenkstis `0.28`).
   - Atsakymų generavimas: `Qwen/Qwen3-1.7B` (`bfloat16`, CPU, `max_new_tokens=130`, `enable_thinking=False`) su griežta instrukcija prieš kainų perkėlimą.
3. **Konsolinė sąsaja (`main.py`) ir vizitų simuliacija (`src/booking_sim.py`):**
   - Kalbos pasirinkimas pokalbio pradžioje (`LT` / `EN`), trumpalaikė pokalbio atmintis, `/debug` režimas.
   - Rašybos klaidoms atsparus veiksmų atpažinimas vizitų registracijai, perkėlimui, atšaukimui ir peržiūrai su automatiniu specialisto parinkimu bei klinikos darbo valandų tikrinimu (`YYYY-MM-DD HH:MM`).

## Duomenų šaltinis

- `data/faq.json` (`faq_v1.4`): 16 dvikalbių (LT/EN) odontologijos klinikos DUK įrašų (darbo laikas, registracija, atšaukimo/perkėlimo tvarka, paslaugos, kainos, gydytojai, dantų balinimas, burnos higiena, burnos chirurgija, plombavimas, skubi pagalba, vaikų odontologija, apmokėjimas ir draudimas, pasiruošimas vizitui, garantija, adresas ir parkavimas).
- **Šaltinis:** savo sukurti sintetiniai (išgalvoti) duomenys mokymosi tikslams, be realių asmens duomenų.
- `data/benchmark_questions.json`: 20 testinių klausimų (5 tiesioginiai, 5 perfrazuoti, 5 su rašybos klaidomis, 5 neatsakomi), izoliuotų nuo žinių bazės.

## 20 klausimų benchmarko rezultatų suvestinė

| Klausimų grupė | Pradinė versija (`v1.5`) | Patobulinta versija (`v2.0`) |
| :--- | :---: | :---: |
| Tiesioginiai (`D1–D5`) | 4 / 5 | **5 / 5** |
| Perfrazuoti (`P1–P5`) | 1 / 5 | **3 / 5** |
| Su klaidomis (`K1–K5`) | 5 / 5 | **4 / 5** |
| Neatsakomi (`N1–N5`) | 2 / 5 | **5 / 5** |
| **Iš viso** | **12 / 20 (60 %)** | **17 / 20 (85 %)** |
| Papildomi nauji klausimai (`Holdout H1–H5`) | — | **4 / 5 (80 %)** |

## Paleidimo instrukcija

1. Klonuokite repozitoriją ir atsidarykite projekto aplanką:
   ```bash
   git clone <JŪSŲ_GITHUB_REPOZITORIJOS_NUORODA>
   cd NLP_ND
   ```
2. Sukurkite ir aktyvuokite virtualią aplinką:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. Įdiekite priklausomybes (CPU aplinkai):
   ```bash
   pip install --upgrade pip
   pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
   pip install -r requirements.txt
   ```
4. Paleiskite konsolinį pokalbių robotą:
   ```bash
   python main.py
   ```
   *(Pirmą kartą paleidus, `intfloat/multilingual-e5-small` ir `Qwen/Qwen3-1.7B` modeliai bus automatiškai atsiųsti iš Hugging Face.)*


## Projekto struktūra

```text
├── data/
│   ├── faq.json                    # 16 dvikalbių (LT/EN) odontologijos DUK įrašų
│   └── benchmark_questions.json    # 20 izoliuotų testinių klausimų
├── src/
│   ├── __init__.py
│   ├── rag_bot.py                  # Pradinė v1.5 hibridinio RAG versija
│   ├── rag_bot2.py                 # Patobulinta v2.0 versija
│   └── booking_sim.py              # Vizitų registracijos / perkėlimo / atšaukimo simuliacija
├── main.py                         # Konsolinė pokalbių programa (CLI)
├── evaluate.py                     # Pradinės v1.5 versijos testavimo skriptas
├── evaluate_v2.py                  # Patobulintos v2.0 versijos testavimo skriptas
├── requirements.txt                # Python priklausomybės
├── .gitignore
└── README.md
```