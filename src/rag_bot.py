import difflib
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer


def strip_diacritics(text: str) -> str:
    """Pašalina lietuviškus diakritikus (ąčęėįšųūž -> aceeisuuz)."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _has_fuzzy_word(words: List[str], targets: List[str], cutoff: float = 0.78) -> bool:
    """Patikrina ar bent vienas sakinio žodis yra labai panašus į tikslinį (atsparu rašybos klaidoms)."""
    for w in words:
        if len(w) < 4:
            continue
        if difflib.get_close_matches(w, targets, n=1, cutoff=cutoff):
            return True
    return False


class DentalRAGChatbot:
    """
    Odontologijos klinikos DUK pokalbių robotas (Hibridinis RAG + Qwen3-1.7B):
    1. Hibridinė paieška: intfloat/multilingual-e5-small + Character n-gram TF-IDF (3-5) ant klausimų.
    2. Slenkstinis filtras akivaizdžiai neteminiams klausimams (threshold=0.26).
    3. Laisvos formos atsakymo generavimas su Qwen/Qwen3-1.7B (enable_thinking=False).
    4. Rašybos klaidoms atsparus deterministinis CLI veiksmų ir paslaugos parinkimas.
    """

    EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
    GEN_MODEL_NAME = "Qwen/Qwen3-1.7B"

    GREETING_PATTERNS = [
        r"^(labas|labadiena|laba diena|labas rytas|labas vakaras|sveiki|sveikas|sveika|sveikuciai|alio|hallo|hi|hello|hey|good morning|good afternoon|good evening)\b"
    ]
    THANKS_PATTERNS = [
        r"^(ok\s+|gerai\s+|nu\s+|tai\s+)?(aciu|labai aciu|dekui|thanks|thank you)\b"
    ]
    ACK_PATTERNS = [
        r"^(gerai|ok|okay|supratau|aisku|puiku|super|got it|alright|sure)\b"
    ]
    MORE_INFO_PATTERNS = [
        r"^(pateik|papasakok|detaliau|daugiau|taip|tell me more|more details|details|yes please)\b"
    ]

    SERVICE_RULES = [
        (1, r"\b(higien\w*|akmen\w*|apnas\w*|kraujuo\w*|bleed\w*|tartar|plaque|hygien\w*|cleaning)\b"),
        (3, r"\b(balin\w*|gelton\w*|pagelton\w*|balt\w*\s+dant\w*|dant\w*\s+balt\w*|whiten\w*|yellow\w*|white\s+teeth)\b"),
        (4, r"\b(chirurg\w*|trauk\w*|salin\w*|klib\w*|protin\w*|implant\w*|surg\w*|extract\w*|pull\w*|loose\s+tooth|wisdom)\b"),
        (2, r"\b(plomb\w*|karies\w*|skyl\w*|nuskil\w*|filling\w*|cavit\w*|chipped)\b"),
        (5, r"\b(vaik\w*|maz\w*\s+vaik\w*|pediatr\w*|child\w*|kid\w*)\b"),
        (0, r"\b(skaud\w*|skub\w*|konsultac\w*|apziur\w*|ach\w*|pain\w*|hurt\w*|urgent|emergenc\w*|consult\w*|check[\s-]?up)\b"),
    ]
    FAQ_TO_SERVICE = {
        "burnos_higiena": 1,
        "dantu_balinimas": 3,
        "burnos_chirurgija": 4,
        "danties_plombavimas": 2,
        "vaiku_odontologija": 5,
        "skubi_pagalba": 0,
    }

    def __init__(
        self,
        faq_path: str = "data/faq.json",
        similarity_threshold: float = 0.26,
        top_k: int = 2,
        max_new_tokens: int = 200,
        language: str = "lt",
    ):
        self.faq_path = Path(faq_path)
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.language = language.lower() if language.lower() in ("lt", "en") else "lt"

        self.history_queries: List[str] = []
        self.last_retrieved_faqs: List[Dict] = []

        with open(self.faq_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        self.metadata = raw_data["metadata"]
        self.faqs: List[Dict] = raw_data["faqs"]

        print(f"[1/2] Kraunamas hibridinės paieškos modelis: {self.EMBEDDING_MODEL_NAME} ...")
        self.embedder = SentenceTransformer(self.EMBEDDING_MODEL_NAME, device="cpu")

        if self.language == "en":
            q_raw = [f"{item['category_en']}: {item['question_en']}" for item in self.faqs]
            full_raw = [
                f"{item['category_en']}. {item['question_en']} {item['answer_en']}"
                for item in self.faqs
            ]
        else:
            q_raw = [f"{item['category']}: {item['question']}" for item in self.faqs]
            full_raw = [
                f"{item['category']}. {item['question']} {item['answer']}"
                for item in self.faqs
            ]

        self.q_embeddings = self.embedder.encode(
            [f"passage: {t}" for t in q_raw],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        self.full_embeddings = self.embedder.encode(
            [f"passage: {t}" for t in full_raw],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        # TF-IDF mokomas tik ant klausimų ir kategorijų (be šabloninių tel. numerių atsakymuose)
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.tfidf_matrix = self.tfidf.fit_transform([strip_diacritics(t) for t in q_raw])

        print(f"[2/2] Kraunamas generatyvinis modelis: {self.GEN_MODEL_NAME} (CPU) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.GEN_MODEL_NAME)

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.GEN_MODEL_NAME,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            self.dtype_used = "bfloat16"
        except Exception:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.GEN_MODEL_NAME,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
            self.dtype_used = "float32"

        self.model.to("cpu")
        self.model.eval()
        print(f"Modeliai paruošti darbui (CPU, {self.dtype_used}, kalba={self.language.upper()}).\n")

    def retrieve(self, search_query: str) -> List[Tuple[Dict, float]]:
        query_emb = self.embedder.encode(
            [f"query: {search_query}"], normalize_embeddings=True, convert_to_numpy=True
        )[0]

        sim_q = np.dot(self.q_embeddings, query_emb)
        sim_full = np.dot(self.full_embeddings, query_emb)
        e5_raw = np.maximum(sim_q, sim_full)

        e5_norm = np.clip((e5_raw - 0.78) / 0.17, 0.0, 1.0)

        q_vec = self.tfidf.transform([strip_diacritics(search_query)])
        tfidf_scores = (self.tfidf_matrix @ q_vec.T).toarray().ravel()

        hybrid_scores = 0.70 * e5_norm + 0.30 * tfidf_scores
        top_indices = np.argsort(hybrid_scores)[::-1][: self.top_k]
        return [(self.faqs[i], float(hybrid_scores[i])) for i in top_indices]

    @staticmethod
    def _is_genuine_followup(norm: str) -> bool:
        """Grąžina True tik tada, kai užklausa realiai remiasi ankstesne pokalbio žinute."""
        words = norm.split()
        if len(words) <= 3:
            return True
        if len(words) <= 7:
            followup_markers = (
                r"\b(tai|tas|ta|tuo|to|jis|ji|juos|ju|jos|cia|ten|kiek\s+kainuo\w*|o\s+kiek|o\s+kaip|o\s+kur|o\s+kada|"
                r"it|that|this|they|them|those|he|she|her|him|there|how\s+much\s+will\s+it|what\s+about|and\s+how\s+much)\b"
            )
            return bool(re.search(followup_markers, norm))
        return False

    @staticmethod
    def classify_cli_action(text: str) -> str:
        """Deterministinis, rašybos klaidoms atsparus CLI veiksmų atpažinimas (LT + EN)."""
        raw = strip_diacritics(re.sub(r"[!.,?;:]+", " ", text)).strip()
        if not raw:
            return "faq"
        words = raw.split()

        has_own_pronoun = bool(re.search(r"\b(mano|savo|my)\b", raw))
        has_booking_noun = bool(re.search(r"\b(vizit\w*|registracij\w*|rezervacij\w*|appointment\w*|booking\w*)\b", raw))

        has_cancel = bool(re.search(r"\b(atsauk\w*|cancel\w*)\b", raw)) or _has_fuzzy_word(
            words, ["atsaukti", "atsaukt", "atsauk", "cancel", "canceling", "cancelled"], cutoff=0.78
        )
        has_reschedule = bool(re.search(
            r"\b(perkelt\w*|perkelk\w*|pakeist\w*\s+laik\w*|reschedul\w*|move\s+my\s+(?:visit|appointment|booking))\b",
            raw,
        )) or _has_fuzzy_word(words, ["perkelti", "perkelt", "perkelk", "reschedule"], cutoff=0.80)
        has_book_verb = bool(re.search(
            r"\b(uzsiregistr\w*|uzregistr\w*|registruo\w*|uzsirezerv\w*|uzrezerv\w*|rezervuo\w*|uzrasy\w*|"
            r"register\w*|book(?:ing)?|schedul\w*)\b",
            raw,
        )) or _has_fuzzy_word(
            words,
            ["uzsiregistruoti", "uzregistruoti", "uzsirezervuoti", "uzrezervuoti", "rezervuoti", "rezervuok", "uzregistruok", "register", "schedule"],
            cutoff=0.82,
        )

        is_how_where_what = bool(re.search(
            r"\b(kaip|kur\s+(?:eiti|galima|galiu|man|reikia|uzsireg|rezerv)|kokia\s+tvarka|koks\s+mokestis|ar\s+mokestis|kiek\s+kain|"
            r"how\s+(?:do|can|to)|where\s+(?:do|can|to)|what\s+is\s+the\s+policy|is\s+there\s+a\s+fee)\b",
            raw,
        ))

        if has_cancel and not is_how_where_what:
            is_pure_policy_q = bool(re.search(r"\b(ar\s+turesiu|can\s+i\s+cancel\s+for\s+free|policy|mokestis|24\s*val)\b", raw)) or (
                bool(re.search(r"^ar\s+galima\b", raw)) and not bool(re.search(r"\b(noriu|noreciau)\b", raw))
            )
            if not is_pure_policy_q:
                return "cancel"

        if has_reschedule and not is_how_where_what:
            is_pure_policy_q = bool(re.search(r"\b(policy|mokestis|24\s*val)\b", raw)) or (
                bool(re.search(r"^ar\s+galima\b", raw)) and not bool(re.search(r"\b(noriu|noreciau)\b", raw))
            )
            if not is_pure_policy_q:
                return "reschedule"

        if has_own_pronoun and has_booking_noun and not has_book_verb:
            if not re.search(r"\b(diagnoz\w*|sumokej\w*|praejus\w*|previous|last\s+visit|diagnosis|paid)\b", raw):
                return "list"
        if re.search(r"\b(parodyk|perziuret\w*|show|check)\b.*\b(vizit\w*|booking\w*|appointment\w*)", raw):
            return "list"

        if has_book_verb and not is_how_where_what:
            is_booking_request = bool(re.search(
                r"\b(noriu|noreciau|galima|gali|galetum|padek|uzrezervuok|uzregistruok|rezervuok|uzrasyk|"
                r"uzregistruojam|uzsiregistruojam|rezervuojam|tiesiogiai|rytoj\w*|siandien|poryt|"
                r"want\s+to|would\s+like|can\s+you|please|let'?s|tomorrow|tommorow|today|asap)\b",
                raw,
            )) or bool(re.search(r"\b\d{1,2}\s*(?:val|h|:\d{2})\b", raw))
            if is_booking_request:
                return "book"

        return "faq"

    def detect_service_index(self, current_text: str) -> Optional[int]:
        for txt in [current_text] + list(reversed(self.history_queries)):
            norm = strip_diacritics(txt)
            for idx, pat in self.SERVICE_RULES:
                if re.search(pat, norm):
                    return idx

        for faq in self.last_retrieved_faqs:
            if faq["id"] in self.FAQ_TO_SERVICE:
                return self.FAQ_TO_SERVICE[faq["id"]]

        return None

    def _generate_from_context(self, context_text: str, user_question: str) -> str:
        if self.language == "en":
            system_prompt = (
                "You are a polite customer service assistant for „Šypsenos studija“ dental clinic. "
                "Answer directly in clear, natural ENGLISH (1–3 sentences) using ONLY the facts in CONTEXT. "
                "Keep all days, hours, prices, phone numbers, doctor names, and conditions 100% exact. "
                "Do NOT invent facts. Only if CONTEXT does not answer the question (e.g. real-time doctor slots, "
                "discounts, braces/aligners, prescribing medication/antibiotics, or personal patient records), "
                "politely say you do not have that information and refer the client to +370 5 200 1234."
            )
            user_content = f"CONTEXT:\n{context_text}\n\nQUESTION:\n{user_question}"
        else:
            system_prompt = (
                "Tu esi mandagus odontologijos klinikos „Šypsenos studija“ klientų aptarnavimo asistentas. "
                "Atsakyk tiesiogiai, taisyklinga ir natūralia LIETUVIŲ kalba (1–3 sakiniais), kreipdamasis „jūs“, "
                "remdamasis TIK KONTEKSTU. Tiksliai išlaikyk visas dienas, valandas, kainas, telefonus, gydytojų pavardes ir sąlygas. "
                "Nieko neišsigalvok. Tik tuo atveju, jei KONTEKSTE nėra atsakymo (pvz., konkretūs laisvi laikai, nuolaidos, "
                "breketai/kapos, vaistų ar antibiotikų skyrimas, asmeniniai paciento įrašai), mandagiai pasakyk, kad šios informacijos "
                "neturi, ir nukreipk į registratūrą telefonu +370 5 200 1234."
            )
            user_content = f"KONTEKSTAS:\n{context_text}\n\nKLAUSIMAS:\n{user_question}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        try:
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = self.tokenizer([prompt_text], return_tensors="pt").to("cpu")

        torch.manual_seed(42)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=0.2,
                top_p=0.8,
                top_k=20,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        response_text = self.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()
        cleaned_text = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL).strip()

        # Pašalina pasikartojančius sakinius (apsauga nuo užsiciklinimo neliečiant generavimo parametrų)
        sentences = re.split(r"(?<=[.!?])\s+", cleaned_text)
        seen, unique = set(), []
        for s in sentences:
            key = strip_diacritics(re.sub(r"\s+", " ", s)).strip()
            if key and key not in seen:
                seen.add(key)
                unique.append(s)
        return " ".join(unique)

    def answer(self, user_query: str, use_history: bool = False) -> Dict:
        cleaned = user_query.strip()
        if not cleaned:
            msg = (
                "Prašome įvesti klausimą apie odontologijos kliniką „Šypsenos studija“."
                if self.language == "lt"
                else "Please enter your question about „Šypsenos studija“ dental clinic."
            )
            return {"answer": msg, "matched_ids": [], "top_score": 0.0, "status": "empty"}

        norm = strip_diacritics(re.sub(r"[!.,?]+", " ", cleaned)).strip()
        word_count = len(norm.split())

        if any(re.match(pat, norm) for pat in self.GREETING_PATTERNS) and word_count <= 3:
            msg = (
                "Sveiki! Klausau jūsų — kuo galiu padėti dėl odontologijos klinikos „Šypsenos studija“ paslaugų, kainų, gydytojų ar vizito registracijos?"
                if self.language == "lt"
                else "Hello! I'm listening — how can I help you with „Šypsenos studija“ dental clinic services, prices, doctors, or booking?"
            )
            return {"answer": msg, "matched_ids": [], "top_score": 1.0, "status": "greeting"}

        if any(re.match(pat, norm) for pat in self.THANKS_PATTERNS) and word_count <= 5:
            msg = (
                "Prašom! Jei dar turėsite klausimų apie kliniką „Šypsenos studija“, drąsiai klauskite."
                if self.language == "lt"
                else "You're welcome! Let me know if you have any other questions about „Šypsenos studija“."
            )
            return {"answer": msg, "matched_ids": [], "top_score": 1.0, "status": "thanks"}

        if use_history and word_count <= 3:
            if any(re.match(pat, norm) for pat in self.ACK_PATTERNS):
                msg = (
                    "Puiku! Jei norite užsiregistruoti vizitui tiesiogiai čia, parašykite pvz. „norėčiau užsiregistruoti rytoj 19 val.“ arba užduokite kitą klausimą."
                    if self.language == "lt"
                    else "Great! If you'd like to book an appointment right here, just write e.g. 'I want to book for tomorrow 10:30' or ask another question."
                )
                return {"answer": msg, "matched_ids": [], "top_score": 1.0, "status": "ack"}

            if any(re.match(pat, norm) for pat in self.MORE_INFO_PATTERNS) and self.last_retrieved_faqs:
                ans_key = "answer_en" if self.language == "en" else "answer"
                ctx = f"- {self.last_retrieved_faqs[0][ans_key]}"
                prompt_q = (
                    "Pateik visą tikslią informaciją apie šią procedūrą."
                    if self.language == "lt"
                    else "Please provide all exact details about this procedure."
                )
                reply = self._generate_from_context(ctx, prompt_q)
                return {
                    "answer": reply,
                    "matched_ids": [self.last_retrieved_faqs[0]["id"]],
                    "top_score": 1.0,
                    "status": "followup_details",
                }

        is_followup = use_history and bool(self.history_queries) and self._is_genuine_followup(norm)
        retrieved = self.retrieve(cleaned)

        if is_followup:
            combined_query = f"{self.history_queries[-1]}. {cleaned}"
            retrieved_ctx = self.retrieve(combined_query)
            if retrieved_ctx[0][1] > retrieved[0][1]:
                retrieved = retrieved_ctx

        best_faq, best_score = retrieved[0]

        if best_score < self.similarity_threshold:
            msg = (
                "Atsiprašau, šios informacijos mano žinių bazėje nėra arba klausimas "
                "nesusijęs su odontologijos klinikos „Šypsenos studija“ paslaugomis. "
                "Galite paklausti apie darbo laiką, paslaugas, kainas, gydytojus arba "
                "susisiekti su registratūra telefonu +370 5 200 1234."
                if self.language == "lt"
                else "I'm sorry, I don't have that information in my knowledge base or your question "
                "is outside the scope of „Šypsenos studija“ dental clinic. "
                "Please contact our reception at +370 5 200 1234 or info@sypsenosstudija.lt."
            )
            return {
                "answer": msg,
                "matched_ids": [best_faq["id"]],
                "top_score": round(best_score, 4),
                "status": "refused_by_threshold",
            }

        selected = [retrieved[0]]
        for faq, score in retrieved[1:]:
            if score >= max(self.similarity_threshold, best_score - 0.10):
                selected.append((faq, score))

        if is_followup and self.last_retrieved_faqs:
            existing_ids = {f["id"] for f, _ in selected}
            for prev_faq in self.last_retrieved_faqs[:1]:
                if prev_faq["id"] not in existing_ids:
                    selected.append((prev_faq, best_score))

        if use_history:
            self.history_queries.append(cleaned)
            self.history_queries = self.history_queries[-4:]
            self.last_retrieved_faqs = [f for f, _ in selected]

        ans_key = "answer_en" if self.language == "en" else "answer"
        context_text = "\n".join(f"- {faq[ans_key]}" for faq, _ in selected)
        response_text = self._generate_from_context(context_text, cleaned)

        return {
            "answer": response_text,
            "matched_ids": [faq["id"] for faq, _ in selected],
            "top_score": round(best_score, 4),
            "status": "generated",
        }