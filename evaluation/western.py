"""Invented documents in Spanish, Portuguese, French, Italian, German and Dutch, with Faker's names and addresses.

    python -m evaluation.western                 # coverage per language and type, for both halves
    python -m evaluation.western --misses nl,pt  # readable values of the "read" half

Every other wording and other values make the "check" half, which gives totals only. The clean
texts hold nothing private: what is covered there is shown as a share of letters.
"""

import argparse
import os
import random
import re
import sys
from collections import defaultdict

LOCALES = {"es": ["es_ES", "es_MX", "es_CO", "es_AR"], "pt": ["pt_BR", "pt_PT"], "fr": ["fr_FR", "fr_CA", "fr_CH"], "it": ["it_IT"], "de": ["de_DE", "de_AT", "de_CH"], "nl": ["nl_NL", "nl_BE"]}
# {n} name, {f} first name, {l} last name, {a} address, {b} birth date
TEXTS = {
    "es": ["Estimada {n}:\n\nLe confirmamos que su pedido llegará a {a} el próximo martes. Si no está en casa, el mensajero volverá otro día.\n\nUn saludo,\n{n}",
           "La señora {l} vive en {a} con su hijo {f}, que nació el {b}. El médico ha hablado con ella sobre el tratamiento.",
           "Nombre: {n}\nFecha de nacimiento: {b}\nDomicilio: {a}\nMotivo de la consulta: dolor de espalda desde hace dos semanas",
           "Ayer hablé con {n} y me dijo que {f} no puede venir a la reunión. ¿Puedes llamar a {n} para que nos ayude con el informe?",
           "El abogado {n} presentó el recurso ante el tribunal. El demandado, {n}, con domicilio en {a}, no compareció.",
           "- {n} (presidente)\n- {n} (secretaria)\n- {f} {l}\nSe abre la sesión a las diez y se aprueba el acta anterior."],
    "pt": ["Prezada {n},\n\nA sua encomenda será entregue em {a} na próxima terça-feira. Se não estiver em casa, o estafeta volta noutro dia.\n\nAtenciosamente,\n{n}",
           "A senhora {l} mora em {a} com o filho {f}, que nasceu em {b}. O médico já falou com ela sobre o tratamento.",
           "Nome: {n}\nData de nascimento: {b}\nEndereço: {a}\nMotivo da consulta: dor nas costas há duas semanas",
           "Ontem falei com {n} e ela disse que o {f} não pode vir à reunião. Você pode ligar para {n} e pedir ajuda com o relatório?",
           "O advogado {n} apresentou o recurso ao tribunal. O réu, {n}, residente em {a}, não compareceu.",
           "- {n} (presidente)\n- {n} (secretária)\n- {f} {l}\nA sessão foi aberta às dez horas e a ata anterior foi aprovada."],
    "fr": ["Chère {n},\n\nVotre commande sera livrée au {a} mardi prochain. Si vous n'êtes pas chez vous, le livreur repassera un autre jour.\n\nCordialement,\n{n}",
           "Madame {l} habite au {a} avec son fils {f}, né le {b}. Le médecin a déjà parlé avec elle du traitement.",
           "Nom : {n}\nDate de naissance : {b}\nAdresse : {a}\nMotif de la consultation : mal de dos depuis deux semaines",
           "Hier j'ai parlé avec {n} et elle m'a dit que {f} ne peut pas venir à la réunion. Peux-tu appeler {n} pour nous aider avec le rapport ?",
           "L'avocat {n} a déposé le recours devant le tribunal. Le défendeur, {n}, demeurant {a}, n'a pas comparu.",
           "- {n} (président)\n- {n} (secrétaire)\n- {f} {l}\nLa séance est ouverte à dix heures et le procès-verbal est approuvé."],
    "it": ["Gentile {n},\n\nil suo ordine sarà consegnato in {a} martedì prossimo. Se non è in casa, il corriere passerà un altro giorno.\n\nCordiali saluti,\n{n}",
           "La signora {l} abita in {a} con il figlio {f}, nato il {b}. Il medico ha già parlato con lei della terapia.",
           "Nome: {n}\nData di nascita: {b}\nIndirizzo: {a}\nMotivo della visita: mal di schiena da due settimane",
           "Ieri ho parlato con {n} e mi ha detto che {f} non può venire alla riunione. Puoi chiamare {n} per aiutarci con la relazione?",
           "L'avvocato {n} ha presentato il ricorso al tribunale. Il convenuto, {n}, residente in {a}, non è comparso.",
           "- {n} (presidente)\n- {n} (segretaria)\n- {f} {l}\nLa seduta si apre alle dieci e il verbale precedente è approvato."],
    "de": ["Sehr geehrte Frau {n},\n\nIhre Bestellung wird am nächsten Dienstag an {a} geliefert. Wenn Sie nicht zu Hause sind, kommt der Bote an einem anderen Tag.\n\nMit freundlichen Grüßen\n{n}",
           "Frau {l} wohnt in der Wohnung {a} mit ihrem Sohn {f}, geboren am {b}. Der Arzt hat mit ihr über die Behandlung gesprochen.",
           "Name: {n}\nGeburtsdatum: {b}\nAnschrift: {a}\nGrund des Besuchs: Rückenschmerzen seit zwei Wochen",
           "Gestern habe ich mit {n} gesprochen, und {f} kann nicht zur Sitzung kommen. Kannst du bitte {n} anrufen, damit wir Hilfe mit dem Bericht haben?",
           "Der Anwalt {n} hat die Klage beim Gericht eingereicht. Der Beklagte, {n}, wohnhaft {a}, ist nicht erschienen.",
           "- {n} (Vorsitz)\n- {n} (Protokoll)\n- {f} {l}\nDie Sitzung wird um zehn Uhr eröffnet und das Protokoll genehmigt."],
    "nl": ["Beste {n},\n\nUw bestelling wordt volgende week dinsdag bezorgd op {a}. Als u niet thuis bent, komt de bezorger op een andere dag terug.\n\nMet vriendelijke groet,\n{n}",
           "Mevrouw {l} woont op {a} met haar zoon {f}, geboren op {b}. De arts heeft al met haar over de behandeling gesproken.",
           "Naam: {n}\nGeboortedatum: {b}\nAdres: {a}\nReden van het bezoek: rugpijn sinds twee weken",
           "Gisteren sprak ik met {n} en zij zei dat {f} niet naar de vergadering kan komen. Kun je {n} bellen om ons te helpen met het verslag?",
           "De advocaat {n} heeft het beroep bij de rechtbank ingediend. De gedaagde, {n}, wonende te {a}, is niet verschenen.",
           "- {n} (voorzitter)\n- {n} (secretaris)\n- {f} {l}\nDe vergadering wordt om tien uur geopend en het verslag is goedgekeurd."],
}
CLEAN = {
    "es": ["Condiciones generales del contrato. El Cliente acepta la Política de Privacidad y el Aviso Legal. El Servicio de Atención estará disponible de lunes a viernes. Los gastos de envío no están incluidos en el precio final.",
           "Informe anual. El Consejo de Administración aprobó el Presupuesto para la nueva Planta. La Dirección de Recursos Humanos publicará el Plan de Formación en otoño.", "Receta: cortar las verduras, añadir el aceite y dejar que se cocinen a fuego lento. Servir con pan y una ensalada."],
    "pt": ["Condições gerais do contrato. O Cliente aceita a Política de Privacidade e o Aviso Legal. O Serviço de Apoio está disponível de segunda a sexta. Os custos de envio não estão incluídos no preço final.",
           "Relatório anual. O Conselho de Administração aprovou o Orçamento para a nova Fábrica. A Direção de Recursos Humanos vai publicar o Plano de Formação no outono.", "Receita: cortar os legumes, juntar o azeite e deixar cozinhar em fogo baixo. Servir com pão e uma salada."],
    "fr": ["Conditions générales du contrat. Le Client accepte la Politique de Confidentialité et les Mentions Légales. Le Service Clientèle est ouvert du lundi au vendredi. Les frais de port ne sont pas inclus dans le prix.",
           "Rapport annuel. Le Conseil d'Administration a approuvé le Budget pour la nouvelle Usine. La Direction des Ressources Humaines publiera le Plan de Formation en automne.", "Recette : couper les légumes, ajouter l'huile et laisser cuire à feu doux. Servir avec du pain et une salade."],
    "it": ["Condizioni generali del contratto. Il Cliente accetta l'Informativa sulla Privacy e le Note Legali. Il Servizio Clienti è aperto dal lunedì al venerdì. Le spese di spedizione non sono incluse nel prezzo.",
           "Relazione annuale. Il Consiglio di Amministrazione ha approvato il Bilancio per il nuovo Stabilimento. La Direzione del Personale pubblicherà il Piano di Formazione in autunno.", "Ricetta: tagliare le verdure, aggiungere l'olio e lasciar cuocere a fuoco lento. Servire con pane e una insalata."],
    "de": ["Allgemeine Geschäftsbedingungen. Der Kunde akzeptiert die Datenschutzerklärung und das Impressum. Der Kundendienst ist von Montag bis Freitag erreichbar. Die Versandkosten sind nicht im Endpreis enthalten.",
           "Jahresbericht. Der Aufsichtsrat hat den Haushalt für das neue Werk genehmigt. Die Personalabteilung wird den Schulungsplan im Herbst veröffentlichen. Die Kosten für Strom, Wasser und Heizung sind gestiegen.",
           "Rezept: Das Gemüse schneiden, das Öl dazugeben und auf kleiner Flamme garen. Mit Brot und einem Salat servieren. Der Kuchen braucht Mehl, Zucker und Butter."],
    "nl": ["Algemene voorwaarden. De Klant aanvaardt het Privacybeleid en de Juridische Kennisgeving. De Klantenservice is open van maandag tot en met vrijdag. De verzendkosten zijn niet inbegrepen in de prijs.",
           "Jaarverslag. De Raad van Bestuur heeft de Begroting voor de nieuwe Fabriek goedgekeurd. De afdeling Personeelszaken zal het Opleidingsplan in het najaar publiceren.", "Recept: snijd de groenten, voeg de olie toe en laat het op laag vuur koken. Serveer met brood en een salade."],
}
MONTHS = {k: v.split() for k, v in {
    "es": "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre", "pt": "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro",
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre", "it": "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre",
    "de": "Januar Februar März April Mai Juni Juli August September Oktober November Dezember", "nl": "januari februari maart april mei juni juli augustus september oktober november december"}.items()}


def documents(language, half, rounds=12):
    from faker import Faker
    for locale in LOCALES[language]:
        fake = Faker(locale)
        fake.seed_instance(f"{locale}-{half}")
        rng = random.Random(f"{locale}-{half}")

        def value(kind):
            if kind == "n":
                return f"{fake.first_name()} {fake.last_name()}"
            if kind == "f":
                return fake.first_name()
            if kind == "l":
                return fake.last_name()
            if kind == "a":
                return fake.address().replace("\n", ", ")
            day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1940, 2005)
            name = MONTHS[language][month - 1]
            return rng.choice([f"{day:02d}/{month:02d}/{year}", {"es": f"{day} de {name} de {year}", "pt": f"{day} de {name} de {year}", "de": f"{day}. {name} {year}"}.get(language, f"{day} {name} {year}")])

        for _ in range(rounds):
            for template in TEXTS[language][half::2]:
                text, spans = "", []
                for piece in re.split(r"(\{[nflab]\})", template):
                    if re.fullmatch(r"\{[nflab]\}", piece):
                        v = value(piece[1])
                        spans.append((len(text), len(text) + len(v), piece[1]))
                        text += v
                    else:
                        text += piece
                yield text, spans


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--misses", default="", help="languages, with commas between them")
    p.add_argument("--count", type=int, default=25)
    args = p.parse_args()
    out, sys.stdout = sys.stdout, open(os.devnull, "w")
    from hush_engine.detectors import PIIDetector
    detector = PIIDetector()

    def covered(text):
        return {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}

    kinds = {"n": "names", "f": "first", "l": "last", "a": "addresses", "b": "births"}
    for language in LOCALES:
        parts = []
        for half in (0, 1):
            count, missed = defaultdict(lambda: [0, 0]), set()
            for text, spans in documents(language, half):
                hidden = covered(text)
                for a, b, kind in spans:
                    left = "".join("█" if i in hidden else text[i] for i in range(a, b))
                    good = not any(c.isalnum() for c in left)
                    count[kind][0] += 1
                    count[kind][1] += good
                    if not good:
                        missed.add(f"{kinds[kind]}  {text[max(0, a - 25):a]}[[{left}]]{text[b:b + 12]}".replace("\n", "/"))
            parts.append(" ".join(f"{kinds[k]} {ok / n:4.0%}" for k, (n, ok) in sorted(count.items())))
            if not half:
                shown = missed
        clean = [(len([i for i in covered(t) if t[i].isalnum()]), sum(c.isalnum() for c in t)) for t in CLEAN[language]]
        print(f"{language}  read: {parts[0]}\n    check: {parts[1]}\n    clean text covered: {sum(a for a, _ in clean) / sum(b for _, b in clean):.1%}", file=out)
        if language in args.misses.split(","):
            for line in sorted(random.Random(1).sample(sorted(shown), min(args.count, len(shown)))):
                print("   ", line, file=out)


if __name__ == "__main__":
    main()
