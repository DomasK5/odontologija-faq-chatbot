import json
import random
import re
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _strip_diacritics(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


class BookingSimulator:
    """
    Išmanus vizitų registracijos, perkėlimo, atšaukimo ir peržiūros simuliatorius:
    - Automatiškai priskiria tinkamą specialistą pagal paslaugą.
    - Supranta reliatyvias datas („rytoj 19 val.“, „tomorrow at 19h“, „penktadienį 14:30“)
      ir paverčia jas į tikrą YYYY-MM-DD HH:MM formatą.
    - Tikrina klinikos darbo laiką (I–V 8:00–19:30, VI 9:00–14:30, VII nedirba) bei atmeta praeities / klaidingas datas.
    - Jei paslauga ir laikas jau aiškūs iš pokalbio – tik paklausia vardo ir leidžia patvirtinti vienu Enter.
    """

    SERVICE_CATALOG = [
        {
            "lt": "Pirminė konsultacija ir gydymo planas (35 Eur)",
            "en": "Initial consultation & treatment plan (35 Eur)",
            "doctor_lt": "dr. Jonas Petraitis (bendrosios praktikos odontologas / protezuotojas)",
            "doctor_en": "Dr. Jonas Petraitis (General Dentist / Prosthodontist)",
            "semantic_desc": "pirminė konsultacija, dantų apžiūra, danties skausmas, skubi pagalba, initial consultation, toothache, dental checkup, urgent examination",
        },
        {
            "lt": "Profesionali burnos higiena (75 Eur)",
            "en": "Professional oral hygiene (75 Eur)",
            "doctor_lt": "Laura Žukauskienė (burnos higienistė)",
            "doctor_en": "Laura Žukauskienė (Dental Hygienist)",
            "semantic_desc": "profesionali burnos higiena, dantų akmenų valymas, apnašos, kraujuojančios dantenos, oral hygiene, teeth cleaning, plaque, tartar, bleeding gums",
        },
        {
            "lt": "Danties plombavimas (nuo 80 Eur)",
            "en": "Dental filling (from 80 Eur)",
            "doctor_lt": "dr. Jonas Petraitis (bendrosios praktikos odontologas / protezuotojas)",
            "doctor_en": "Dr. Jonas Petraitis (General Dentist / Prosthodontist)",
            "semantic_desc": "danties plombavimas, kariesas, skylė dantyje, nuskilo dantis, dental filling, cavity, chipped tooth",
        },
        {
            "lt": "Dantų balinimas kabinete (240 Eur)",
            "en": "In-office teeth whitening (240 Eur)",
            "doctor_lt": "dr. Jonas Petraitis (bendrosios praktikos odontologas / protezuotojas)",
            "doctor_en": "Dr. Jonas Petraitis (General Dentist / Prosthodontist)",
            "semantic_desc": "dantų balinimas, pageltonavę dantys, balti dantys, geltoni dantys, teeth whitening, yellow teeth, white teeth",
        },
        {
            "lt": "Chirurginis danties šalinimas / implantavimo konsultacija",
            "en": "Surgical tooth extraction / implant consultation",
            "doctor_lt": "gyd. Tomas Vaitkus (burnos chirurgas / implantologas)",
            "doctor_en": "Dr. Tomas Vaitkus (Oral Surgeon / Implantologist)",
            "semantic_desc": "burnos chirurgija, danties traukimas, danties šalinimas, klibantis dantis, protinis dantis, implantavimas, oral surgery, tooth extraction, pull tooth, loose tooth, implant",
        },
        {
            "lt": "Vaikų odontologinė apžiūra (nuo 2 m.)",
            "en": "Pediatric dental check-up (ages 2+)",
            "doctor_lt": "gyd. Eglė Kazlauskienė (vaikų odontologė)",
            "doctor_en": "Dr. Eglė Kazlauskienė (Pediatric Dentist)",
            "semantic_desc": "vaikų odontologija, vaiko dantis, mažam vaikui, pediatric dentist, child tooth, kids dental",
        },
    ]

    def __init__(self, storage_path: str = "data/demo_bookings.json", language: str = "lt"):
        self.storage_path = Path(storage_path)
        self.language = language.lower() if language.lower() in ("lt", "en") else "lt"
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.storage_path.exists():
            self._save([])

    def _load(self) -> List[Dict]:
        with open(self.storage_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, bookings: List[Dict]) -> None:
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(bookings, f, ensure_ascii=False, indent=2)

    @classmethod
    def get_semantic_descriptions(cls) -> List[str]:
        return [item["semantic_desc"] for item in cls.SERVICE_CATALOG]

    @staticmethod
    def parse_datetime_text(text: str) -> Tuple[Optional[datetime], str]:
        """Išskiria ir konvertuoja tekstinę datą/laiką į tikrą datetime objektą (įsk. 'rytojuj', 'as soon as possible')."""
        now = datetime.now()
        raw = _strip_diacritics(text).strip()

        # Greitas artimiausio laiko apskaičiavimas ("as soon as possible", "kuo greičiau")
        if re.search(
            r"\b(as\s+soon\s+as\s+possible|asap|kuo\s+greiciau|artimiausi\w*\s+laik\w*|artimiausi\w*\s+metu|earliest)\b",
            raw,
        ):
            cand = (now + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
            for _ in range(14 * 24):
                wd = cand.weekday()
                mins = cand.hour * 60 + cand.minute
                if wd < 5 and 8 * 60 <= mins <= 19 * 60 + 30:
                    return cand, "ok"
                if wd == 5 and 9 * 60 <= mins <= 14 * 60 + 30:
                    return cand, "ok"
                cand += timedelta(hours=1)

        target_date = None
        m_iso = re.search(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})", raw)
        if m_iso:
            try:
                target_date = datetime(
                    int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
                ).date()
            except ValueError:
                return None, "invalid_date"

        if target_date is None:
            if re.search(r"\b(siandien\w*|today)\b", raw):
                target_date = now.date()
            elif re.search(r"\b(rytoj\w*|ryt|tomorrow|tommorow|tomorow)\b", raw):
                target_date = (now + timedelta(days=1)).date()
            elif re.search(r"\b(poryt\w*|day after tomorrow)\b", raw):
                target_date = (now + timedelta(days=2)).date()
            else:
                weekdays = {
                    0: r"\b(pirmadien\w*|monday|mon)\b",
                    1: r"\b(antradien\w*|tuesday|tue)\b",
                    2: r"\b(treciadien\w*|wednesday|wed)\b",
                    3: r"\b(ketvirtadien\w*|thursday|thu)\b",
                    4: r"\b(penktadien\w*|friday|fri)\b",
                    5: r"\b(sestadien\w*|saturday|sat)\b",
                    6: r"\b(sekmadien\w*|sunday|sun)\b",
                }
                for wd, pat in weekdays.items():
                    if re.search(pat, raw):
                        days_ahead = (wd - now.weekday()) % 7
                        if days_ahead == 0:
                            days_ahead = 7
                        target_date = (now + timedelta(days=days_ahead)).date()
                        break

        hour, minute = None, 0
        m_hm = re.search(r"\b(\d{1,2})[:.](\d{2})\s*(am|pm)?\b", raw)
        if m_hm:
            hour, minute = int(m_hm.group(1)), int(m_hm.group(2))
            ampm = m_hm.group(3)
            if ampm == "pm" and hour < 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
        else:
            m_h = re.search(r"\b(\d{1,2})\s*(val\.?|h\b|am\b|pm\b)", raw)
            if m_h:
                hour = int(m_h.group(1))
                unit = m_h.group(2)
                if unit == "pm" and hour < 12:
                    hour += 12
                elif unit == "am" and hour == 12:
                    hour = 0
            elif target_date is not None:
                m_at = re.search(r"\b(?:at|apie|nuo|iki)\s+(\d{1,2})\b", raw)
                if m_at:
                    hour = int(m_at.group(1))

        if target_date is None or hour is None:
            return None, "missing"
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None, "invalid_time"

        return datetime(target_date.year, target_date.month, target_date.day, hour, minute), "ok"

    def validate_clinic_slot(self, dt: datetime) -> Tuple[bool, str]:
        """Tikrina ar pasirinktas laikas yra ateityje ir atitinka klinikos darbo valandas."""
        is_en = self.language == "en"
        if dt < datetime.now():
            return False, (
                "Cannot book a time in the past. Please choose a future date and time."
                if is_en
                else "Negalima registruotis praėjusiu laiku. Pasirinkite būsimą datą ir laiką."
            )

        wd = dt.weekday()  # 0=I, ..., 5=VI, 6=VII
        mins = dt.hour * 60 + dt.minute

        if wd == 6:
            return False, (
                "The clinic is closed on Sundays. Please pick Mon–Fri (8:00–19:30) or Sat (9:00–14:30)."
                if is_en
                else "Sekmadieniais klinika nedirba. Pasirinkite I–V (8:00–19:30) arba VI (9:00–14:30)."
            )
        if wd == 5 and not (9 * 60 <= mins <= 14 * 60 + 30):
            return False, (
                "On Saturdays we are open 9:00–15:00 (last appointment at 14:30)."
                if is_en
                else "Šeštadieniais dirbame 9:00–15:00 val. (paskutinis vizitas 14:30 val.)."
            )
        if wd < 5 and not (8 * 60 <= mins <= 19 * 60 + 30):
            return False, (
                "On weekdays we are open 8:00–20:00 (last appointment at 19:30)."
                if is_en
                else "Darbo dienomis dirbame 8:00–20:00 val. (paskutinis vizitas 19:30 val.)."
            )
        return True, "ok"

    def _prompt_valid_datetime(self, initial_dt: Optional[datetime] = None) -> Optional[str]:
        """Kartoja klausimą, kol įvedama taisyklinga data ir laikas klinikos darbo metu."""
        is_en = self.language == "en"
        if initial_dt is not None:
            ok, err = self.validate_clinic_slot(initial_dt)
            if ok:
                return initial_dt.strftime("%Y-%m-%d %H:%M")
            print(f"[!] {err}")

        while True:
            raw = input(
                "Enter date & time (e.g. '2026-12-16 14:00' or 'tomorrow 10:30', or 'cancel'): "
                if is_en
                else "Įveskite datą ir laiką (pvz., '2026-12-16 14:00' arba 'rytoj 10:30', arba 'atšaukti'): "
            ).strip()
            if _strip_diacritics(raw) in ("atsaukti", "cancel", "iseiti", "exit"):
                return None

            dt, status = self.parse_datetime_text(raw)
            if dt is None:
                print(
                    "[!] Invalid format. Please include both date and time (e.g., 2026-12-16 14:00 or tomorrow 18:00)."
                    if is_en
                    else "[!] Neteisingas formatas. Nurodykite ir datą, ir laiką (pvz., 2026-12-16 14:00 arba rytoj 18 val.)."
                )
                continue

            ok, err = self.validate_clinic_slot(dt)
            if not ok:
                print(f"[!] {err}")
                continue

            return dt.strftime("%Y-%m-%d %H:%M")

    def _prompt_service(self) -> Dict:
        is_en = self.language == "en"
        print(
            "Select service (specialist is assigned automatically):"
            if is_en
            else "Pasirinkite paslaugą (gydytojas priskiriamas automatiškai pagal specializaciją):"
        )
        for idx, item in enumerate(self.SERVICE_CATALOG, 1):
            label = item["en"] if is_en else item["lt"]
            doc = item["doctor_en"] if is_en else item["doctor_lt"]
            print(f"  {idx}. {label}  ->  [{doc}]")

        while True:
            s_idx = input(
                f"Service number (1-{len(self.SERVICE_CATALOG)}): "
                if is_en
                else f"Paslaugos numeris (1-{len(self.SERVICE_CATALOG)}): "
            ).strip()
            if s_idx.isdigit() and 1 <= int(s_idx) <= len(self.SERVICE_CATALOG):
                return self.SERVICE_CATALOG[int(s_idx) - 1]
            print(
                f"[!] Please enter a number from 1 to {len(self.SERVICE_CATALOG)}."
                if is_en
                else f"[!] Įveskite skaičių nuo 1 iki {len(self.SERVICE_CATALOG)}."
            )

    def create_booking_cli(
        self,
        preselected_query: str = "",
        inferred_service_idx: Optional[int] = None,
    ) -> None:
        is_en = self.language == "en"
        print("\n--- APPOINTMENT BOOKING SIMULATION ---" if is_en else "\n--- VIZITO REZERVACIJOS SIMULIACIJA ---")

        name = input(
            "Patient full name (demo): " if is_en else "Paciento vardas ir pavardė (demo): "
        ).strip()
        if not name or _strip_diacritics(name) in ("atsaukti", "cancel"):
            print("Booking cancelled.\n" if is_en else "Registracija atšaukta.\n")
            return

        detected_dt, _ = self.parse_datetime_text(preselected_query)
        valid_dt_str = None
        if detected_dt is not None:
            ok, err = self.validate_clinic_slot(detected_dt)
            if ok:
                valid_dt_str = detected_dt.strftime("%Y-%m-%d %H:%M")
            else:
                print(f"[!] {err}")

        # Greitasis kelias: jei iš pokalbio jau supratome ir paslaugą, ir galiojantį laiką!
        if inferred_service_idx is not None and valid_dt_str is not None:
            chosen = self.SERVICE_CATALOG[inferred_service_idx]
            service_name = chosen["en"] if is_en else chosen["lt"]
            doctor_name = chosen["doctor_en"] if is_en else chosen["doctor_lt"]

            if is_en:
                print("\nAutomatically matched from our conversation:")
                print(f"  • Patient:    {name}")
                print(f"  • Service:    {service_name}")
                print(f"  • Specialist: {doctor_name}")
                print(f"  • Date/Time:  {valid_dt_str}")
                confirm = input("Press [Enter] to confirm, type 'edit' to change, or 'cancel': ").strip().lower()
            else:
                print("\nAutomatiškai parinkta pagal pokalbį:")
                print(f"  • Pacientas:    {name}")
                print(f"  • Paslauga:     {service_name}")
                print(f"  • Specialistas: {doctor_name}")
                print(f"  • Data/Laikas:  {valid_dt_str}")
                confirm = input("Spauskite [Enter] patvirtinti, įveskite 'keisti' arba 'atšaukti': ").strip().lower()

            if _strip_diacritics(confirm) in ("atsaukti", "cancel"):
                print("Booking cancelled.\n" if is_en else "Registracija atšaukta.\n")
                return
            elif _strip_diacritics(confirm) in ("keisti", "edit"):
                chosen = self._prompt_service()
                valid_dt_str = self._prompt_valid_datetime()
                if valid_dt_str is None:
                    print("Booking cancelled.\n" if is_en else "Registracija atšaukta.\n")
                    return
        else:
            # Jei supratome tik paslaugą — pasiūlome ją patvirtinti arba pakeisti
            if inferred_service_idx is not None:
                chosen = self.SERVICE_CATALOG[inferred_service_idx]
                s_label = chosen["en"] if is_en else chosen["lt"]
                d_label = chosen["doctor_en"] if is_en else chosen["doctor_lt"]
                ans = input(
                    f"Matched service: {s_label} ({d_label}). Press [Enter] to keep or type 'edit': "
                    if is_en
                    else f"Parinkta paslauga: {s_label} ({d_label}). [Enter] patvirtinti arba 'keisti': "
                ).strip().lower()
                if _strip_diacritics(ans) in ("keisti", "edit"):
                    chosen = self._prompt_service()
            else:
                chosen = self._prompt_service()

            if valid_dt_str is None:
                valid_dt_str = self._prompt_valid_datetime()
                if valid_dt_str is None:
                    print("Booking cancelled.\n" if is_en else "Registracija atšaukta.\n")
                    return

        service_name = chosen["en"] if is_en else chosen["lt"]
        doctor_name = chosen["doctor_en"] if is_en else chosen["doctor_lt"]

        code = f"SYP-{random.randint(1000, 9999)}"
        bookings = self._load()
        bookings.append(
            {
                "code": code,
                "patient": name,
                "service": service_name,
                "doctor": doctor_name,
                "date_time": valid_dt_str,
                "status": "Confirmed" if is_en else "Patvirtintas",
            }
        )
        self._save(bookings)

        if is_en:
            print(f"\n[OK] Appointment booked! Reference code: {code}")
            print(f"     Patient: {name} | {service_name}")
            print(f"     Specialist: {doctor_name} | Time: {valid_dt_str}")
            print("     Note: Free cancellation/rescheduling is available at least 24 hours in advance.\n")
        else:
            print(f"\n[OK] Vizitas užregistruotas! Jūsų kodas: {code}")
            print(f"     Pacientas: {name} | {service_name}")
            print(f"     Specialistas: {doctor_name} | Laikas: {valid_dt_str}")
            print("     Pastaba: nemokamai perkelti ar atšaukti galima likus ne mažiau kaip 24 val.\n")

    def reschedule_booking_cli(self) -> None:
        is_en = self.language == "en"
        print("\n--- RESCHEDULE APPOINTMENT ---" if is_en else "\n--- VIZITO PERKĖLIMO SIMULIACIJA ---")
        code = input("Enter booking code (e.g. SYP-1234): " if is_en else "Įveskite vizito kodą (pvz., SYP-1234): ").strip().upper()
        bookings = self._load()
        for b in bookings:
            if b["code"] == code and b["status"] not in ("Atšauktas", "Cancelled"):
                print(f"Found: {b['patient']} – {b['service']} ({b['date_time']})")
                new_dt = self._prompt_valid_datetime()
                if new_dt:
                    b["date_time"] = new_dt
                    b["status"] = "Rescheduled" if is_en else "Perkeltas"
                    self._save(bookings)
                    print(f"[OK] Appointment {code} moved to {new_dt}.\n" if is_en else f"[OK] Vizitas {code} sėkmingai perkeltas į {new_dt}.\n")
                return
        print(f"[!] Active booking {code} not found.\n" if is_en else f"[!] Aktyvus vizitas su kodu {code} nerastas.\n")

    def cancel_booking_cli(self) -> None:
        is_en = self.language == "en"
        print("\n--- CANCEL APPOINTMENT ---" if is_en else "\n--- VIZITO ATŠAUKIMO SIMULIACIJA ---")
        code = input("Enter booking code (e.g. SYP-1234): " if is_en else "Įveskite vizito kodą (pvz., SYP-1234): ").strip().upper()
        bookings = self._load()
        for b in bookings:
            if b["code"] == code and b["status"] not in ("Atšauktas", "Cancelled"):
                b["status"] = "Cancelled" if is_en else "Atšauktas"
                self._save(bookings)
                print(f"[OK] Appointment {code} ({b['date_time']}) cancelled.\n" if is_en else f"[OK] Vizitas {code} ({b['date_time']}) sėkmingai atšauktas.\n")
                return
        print(f"[!] Active booking {code} not found.\n" if is_en else f"[!] Aktyvus vizitas su kodu {code} nerastas.\n")

    def list_bookings_cli(self) -> None:
        is_en = self.language == "en"
        bookings = self._load()
        if not bookings:
            print("\nNo demo bookings found.\n" if is_en else "\nŠiuo metu užregistruotų demo vizitų nėra.\n")
            return
        print("\n--- DEMO BOOKINGS ---" if is_en else "\n--- DEMO VIZITŲ SĄRAŠAS ---")
        for b in bookings:
            print(f"  {b['code']} | {b['patient']} | {b['date_time']} | {b['service']} | {b['doctor']} | [{b['status']}]")
        print()