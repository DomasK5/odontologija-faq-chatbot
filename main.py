import re
import sys
from src.booking_sim import BookingSimulator
from src.rag_bot import DentalRAGChatbot

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
except Exception:
    pass


def print_help(is_en: bool) -> None:
    if is_en:
        print(
            "\nAvailable commands & features:\n"
            "  • Ask any question about „Šypsenos studija“ clinic (hours, prices, doctors, symptoms, etc.)\n"
            "  • Write naturally e.g. 'can you register me for tomorrow at 18h?', 'reschedule', 'cancel', or 'my booking'\n"
            "  • Or use slash commands: /book, /reschedule, /cancel, /bookings, /debug, /exit\n"
        )
    else:
        print(
            "\nGalimos komandos ir funkcijos:\n"
            "  • Tiesiog įveskite klausimą apie kliniką (darbo laiką, kainas, gydytojus, simptomus ir kt.)\n"
            "  • Galite tiesiog parašyti: „norėčiau užregistruoti rytoj 19 val.“, „perkelti vizitą“, „atšaukti vizitą“ arba „koks mano vizitas?“\n"
            "  • Taip pat veikia komandos: /rezervuoti, /perkelti, /atsaukti, /vizitai, /debug, /iseiti\n"
        )


def main() -> None:
    print("=" * 68)
    print("  Odontologijos klinikos „Šypsenos studija“ DUK pokalbių robotas")
    print("=" * 68)

    lang_choice = input("Pasirinkite pokalbio kalbą / Choose language [LT / EN] (default LT): ").strip().lower()
    lang = "en" if lang_choice == "en" else "lt"
    is_en = lang == "en"

    bot = DentalRAGChatbot(language=lang)
    sim = BookingSimulator(language=lang)
    show_debug = False

    if is_en:
        print("Hello! How can I help you? Type /help for commands.\n")
    else:
        print("Sveiki! Kuo galiu padėti? Įveskite /pagalba komandų sąrašui.\n")

    while True:
        try:
            prompt_label = "You: " if is_en else "Jūs: "
            user_input = input(prompt_label).strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!" if is_en else "\nViso gero!")
            break

        if not user_input:
            continue

        cmd = re.sub(r"[!.,?]+$", "", user_input.lower()).strip()
        if cmd in ("/iseiti", "/exit", "exit", "quit", "išeiti", "iseiti", "padek rageli", "padėk ragelį", "viso gero", "iki", "bye", "goodbye"):
            print(
                "Bot: Thank you for contacting „Šypsenos studija“. Have a great day!"
                if is_en
                else "Botas: Ačiū, kad kreipėtės į „Šypsenos studiją“. Gražios dienos!"
            )
            break
        elif cmd in ("/pagalba", "/help"):
            print_help(is_en)
            continue
        elif cmd in ("/rezervuoti", "/book"):
            inferred_idx = bot.detect_service_index("")
            sim.create_booking_cli(preselected_query="", inferred_service_idx=inferred_idx)
            continue
        elif cmd in ("/perkelti", "/reschedule"):
            sim.reschedule_booking_cli()
            continue
        elif cmd in ("/atsaukti", "/cancel"):
            sim.cancel_booking_cli()
            continue
        elif cmd in ("/vizitai", "/bookings"):
            sim.list_bookings_cli()
            continue
        elif cmd == "/debug":
            show_debug = not show_debug
            print(f"[Debug: {'ON' if show_debug else 'OFF'}]\n")
            continue

        # Semantinis veiksmų atpažinimas (LT + EN)
        action = bot.classify_cli_action(user_input)
        if action == "book":
            print(
                "\nBot: Of course! Let's complete your appointment booking right now:"
                if is_en
                else "\nBotas: Žinoma! Pradėkime vizito registraciją:"
            )
            inferred_idx = bot.detect_service_index(user_input)
            sim.create_booking_cli(preselected_query=user_input, inferred_service_idx=inferred_idx)
            continue
        elif action == "reschedule":
            print(
                "\nBot: Sure, let's reschedule your appointment:"
                if is_en
                else "\nBotas: Gerai, perkelkime jūsų vizitą:"
            )
            sim.reschedule_booking_cli()
            continue
        elif action == "cancel":
            print(
                "\nBot: I can help you cancel your booking:"
                if is_en
                else "\nBotas: Padėsiu atšaukti jūsų vizitą:"
            )
            sim.cancel_booking_cli()
            continue
        elif action == "list":
            print(
                "\nBot: Here are your currently registered demo appointments:"
                if is_en
                else "\nBotas: Štai jūsų užregistruoti demo vizitai:"
            )
            sim.list_bookings_cli()
            continue

        result = bot.answer(user_input, use_history=True)
        bot_label = "Bot:" if is_en else "Botas:"
        print(f"\n{bot_label} {result['answer']}")
        if show_debug:
            print(
                f"       [RAG: status={result['status']}, "
                f"score={result['top_score']}, ids={result['matched_ids']}]"
            )
        print()


if __name__ == "__main__":
    main()