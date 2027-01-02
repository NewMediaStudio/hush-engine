"""Which language a short text is in: a chat line, a form with four fields, one sentence of a report.

`own_words.language_of` counts small words and needs a few sentences. Shorter Spanish, French, German, Dutch, Italian
and Portuguese texts were taken for English, and the readers that learned English only then covered ordinary words.
Here small words, words of forms and words of letters count, and English words in the same text count against them.
The words were written by hand.
"""

import re
from dataclasses import replace
from functools import lru_cache
from typing import Dict, FrozenSet, List, Optional

_WORDS = {
    "es": """operador operadora cajero cajera camarero recepcionista vecino vecina portero portera inspector comisario sargento oficial detective juez jueza abogado abogada profesor profesora director directora encargado encargada jefe jefa repartidor técnico técnica asesor asesora compañero compañera amigo amiga sospechoso víctima denunciante entregar entregado confirmar confirma confirme pregunta pregunte avise dile dime licencia conducir dirección estimados querido querida remitente destinatario asunto
        el los las una unos unas del al que y pero porque como cuando donde dónde qué quién cuál cómo por con sin sobre entre hasta desde hacia está están estaba estoy estamos es son era fue fueron ser soy eres somos hay ha han hemos tiene tienen tengo puede puedes pueden puedo quiero quiere hace hizo dijo dice
        vino va voy vamos ir ver yo tú él ella ellos ellas usted ustedes nosotros mi mis tu tus su sus nos le les lo muy más menos también ya aún todavía siempre nunca hoy ayer mañana ahora luego después antes aquí allí gracias hola buenos buenas días tardes noches saludos estimado estimada señor señora favor nombre apellido apellidos
        teléfono móvil correo dirección domicilio calle ciudad fecha nacimiento edad empleado empleada alumno alumna tutor tutora cliente clienta paciente médico médica doctora enfermera enfermero maestra maestro agente testigo conductor contraseña usuario cuenta tarjeta número pedido factura entrega puesto cargo turno estado activo casa oficina reunión
        firma nota observaciones motivo solicitud llamó llamar preguntó avisó recoger dejar paquete mamá papá abuela abuelo hermano hermana hijo hija este esta estos estas ese esa otro otra todo todos nada algo alguien nuevo nueva semana lunes martes miércoles jueves viernes sábado domingo departamento empresa apodo preferido""",
    "pt": """operador operadora atendente caixa rececionista recepcionista vizinho vizinha porteiro inspetor inspetora sargento oficial detetive juiz juíza advogado advogada professor diretor diretora chefe entregador técnico técnica consultor colega amigo amiga suspeito vítima entregar confirmar confirma pergunte avise diga diz carta condução caro cara remetente destinatário assunto falo fala
        o os as um uma uns umas do da dos das no na nos nas ao aos à às pelo pela pelos pelas que e mas porque como quando onde quem qual com sem sobre entre até desde está estão estava estou estamos é são era foi foram ser sou somos há tem têm tenho temos pode podem posso quero quer faz fez disse diz veio vai vou vamos ir ver
        eu tu ele ela eles elas você vocês nós meu minha meus minhas teu tua seu sua seus suas lhe lhes não sim muito mais menos também já ainda sempre nunca hoje ontem amanhã agora depois antes aqui ali obrigado obrigada olá oi bom boa dia tarde noite cumprimentos prezado prezada senhor senhora nome sobrenome apelido telefone celular telemóvel
        endereço morada rua cidade data nascimento idade funcionário funcionária aluno aluna professora cliente paciente médico médica doutora enfermeira enfermeiro agente testemunha motorista senha usuário utilizador conta cartão número pedido fatura entrega entregou cargo turno estado ativo casa escritório reunião assinatura observações motivo ligou
        ligar perguntou avisou buscar deixar chave mãe pai avó avô irmão irmã filho filha este esta estes estas esse essa outro outra tudo todos nada algo alguém novo nova semana segunda terça quarta quinta sexta sábado domingo empresa bom""",
    "fr": """opérateur opératrice conseiller conseillère vendeur vendeuse réceptionniste voisin voisine gardien gardienne brigadier commissaire inspecteur sergent officier détective juge avocat avocate directeur directrice responsable chef livreur technicien technicienne collègue ami amie suspect suspecte victime demandez demander appelez prévenez dites confirmer confirme permis conduire chers chères expéditeur destinataire objet gare dossier
        le les une des du au aux que qui et mais parce comme quand où quoi quel quelle avec sans sous entre jusque depuis vers est sont était étaient suis sommes êtes être avoir ont avons avez avait peut peux peuvent pouvez veux veut voudrais fait faire dit est-ce vient va vais allons aller voir venu rentrée rentré partie parti arrivé arrivée
        je tu il elle ils elles vous nous mon ma mes ton ta tes votre vos notre nos leur leurs lui moi toi ce cet cette ces c'est j'ai n'est s'est d'un d'une qu'il qu'elle l'on ne pas oui non très plus moins aussi déjà encore toujours jamais aujourd'hui hier demain maintenant puis après avant ici là merci bonjour bonsoir salut cordialement cher chère
        madame monsieur nom prénom téléphone portable courriel adresse rue ville naissance âge né née employé employée salarié élève étudiant étudiante professeur maîtresse client cliente patiente médecin docteur infirmière infirmier témoin conducteur chauffeur mot passe utilisateur compte carte numéro commande facture livraison poste équipe statut actif
        maison bureau réunion remarque motif demande appelé appeler demandé prévenir prévenu chercher laisser laissé colis maman papa mamie papi grand-mère grand-père frère sœur fils fille un autre tout tous rien quelque quelqu'un nouveau nouvelle semaine lundi mardi mercredi jeudi vendredi samedi dimanche entreprise vu entendu reconnu""",
    "it": """operatore operatrice commesso commessa receptionist vicino vicina portiere maresciallo brigadiere carabiniere ispettore commissario sergente ufficiale detective giudice avvocato avvocata direttore direttrice responsabile capo corriere tecnico collega amico amica sospettato vittima chiedere chiedi chiama consegnare conferma confermare patente guida caro cara mittente destinatario oggetto bolletta parlo chiamo
        il lo gli uno una del dello della dei degli delle al allo alla ai agli alle dal dalla dai nel nella nei nelle sul sulla che ma perché quando dove chi quale con senza sopra tra fra fino è sono era erano stato stata essere sei siamo siete ho hai ha abbiamo avete hanno aveva può puoi possono posso voglio vuole fa fatto detto dice viene venuto
        va vado andiamo andare vedere io tu lui lei noi voi loro mio mia miei mie tuo tua suo sua suoi sue nostro nostra gli ci non sì molto più meno anche già ancora sempre mai oggi ieri domani adesso ora poi dopo prima qui lì grazie ciao buongiorno buonasera saluti gentile egregio signor signora nome cognome telefono cellulare indirizzo via città data nascita
        età dipendente alunno alunna studente maestra professoressa cliente paziente medico dottoressa dottore infermiera infermiere agente testimone autista password utente conto carta numero ordine fattura consegna ruolo turno stato attivo casa ufficio riunione firma note motivo richiesta chiamato chiamare chiesto avvisa avvisare prendere passo lasciare pacco
        mamma papà nonna nonno fratello sorella figlio figlia questo questa questi queste quello quella altro altra tutto tutti niente qualcosa qualcuno nuovo nuova settimana lunedì martedì mercoledì giovedì venerdì sabato domenica azienda soprannome scuola sentito visto""",
    "de": """sachbearbeiter sachbearbeiterin verkäufer verkäuferin nachbar nachbarin hausmeister kommissar kommissarin inspektor wachtmeister polizist polizistin beamter beamtin detektiv richter richterin anwalt anwältin leiter leiterin chef chefin bote techniker technikerin berater beraterin kollege kollegin freund freundin verdächtiger täter opfer fragen frag ruf rufen sag sagen bestätigen führerschein absender empfänger betreff erkannte
        der das dem ein eine einen einem einer eines und oder aber weil wie wenn wo wer welche mit ohne über unter zwischen bis seit nach von vom zum zur beim im ins ist sind waren bin bist sein haben habe hatte hatten wird werden wurde wurden kann kannst können könnte möchte muss soll will macht gemacht sagt sagte kommt kam geht gehen sehen gesehen
        ich du er sie es wir ihr ihnen ihm ihn mich dich uns euch mein meine meinen dein deine seine seiner ihre ihren ihrer unser unsere nicht kein keine ja nein sehr mehr weniger auch schon noch immer nie heute gestern morgen jetzt dann danach vorher hier dort danke bitte hallo guten tag abend grüße grüßen liebe lieber geehrte geehrter herr herrn frau
        vorname nachname telefon handy anschrift adresse straße stadt geburtsdatum geboren alter mitarbeiter mitarbeiterin schüler schülerin lehrer lehrerin kunde kundin patient patientin arzt ärztin schwester pfleger zeuge zeugin fahrer passwort benutzer benutzername konto karte nummer bestellung rechnung lieferung stelle schicht zustand aktiv haus büro
        besprechung unterschrift bemerkung grund antrag angerufen anrufen gefragt abholen paket mama papa oma opa bruder tochter sohn dieser diese dieses anderer andere alles alle nichts etwas jemand neue neuer neuen woche montag dienstag mittwoch donnerstag freitag samstag sonntag abteilung firma rufname spitzname dienststelle personalnummer""",
    "nl": """verkoper verkoopster buurman buurvrouw conciërge wijkagent agente inspecteur rechercheur brigadier officier rechter advocaat advocate directeur directrice leidinggevende chef bezorger monteur collega vriend vriendin verdachte slachtoffer vragen bel zeg bevestigen rijbewijs afzender ontvanger onderwerp balie opmerking receptionist medewerkers
        de het een en of maar omdat als wanneer waar wie welke met zonder over onder tussen tot sinds naar van voor door bij uit aan op om te is zijn waren ben bent wordt worden werd heb heeft hebben hebt had hadden kan kun kunnen kunt wil wilt moet mag doet gedaan zegt zei komt kwam gaat gaan zien gezien zit zag ik jij je hij zij ze wij we jullie hem
        haar hen mij ons onze mijn jouw uw dit dat deze die niet geen ja nee zeer veel meer minder ook al nog steeds altijd nooit vandaag gisteren morgen nu dan daarna eerst hier daar bedankt dank alstublieft alsjeblieft hallo hoi goedemorgen goedemiddag groeten groetjes beste geachte heer mevrouw meneer naam voornaam achternaam telefoon mobiel adres straat
        stad geboortedatum geboren leeftijd medewerker medewerkster leerling leraar lerares juf klant patiënt arts dokter verpleegkundige getuige chauffeur wachtwoord gebruiker gebruikersnaam rekening kaart nummer bestelling factuur levering functie dienst actief huis kantoor vergadering handtekening opmerking reden aanvraag gebeld bellen gevraagd vraag
        ophalen pakket mama papa oma opa broer zus zoon dochter ander andere alles allemaal niets iets iemand nieuw nieuwe week maandag dinsdag woensdag donderdag vrijdag zaterdag zondag afdeling bedrijf roepnaam personeelsnummer sprak vergat""",
}
# Small English words that the list of ordinary English words leaves out, and words that both sides have
_ENGLISH = frozenset("a an as at be by do he i if in is it me my no of on or so to up us we you am was die man men den hat art her over under met even sale come pour chat note notes sent data via dove".split())
# They stand in names of people and places in any language: "Las Vegas", "Maria de la Cruz"
_PARTICLES = frozenset("de del della dello dei degli di da do dos das du des la las le les lo los van von vom der den het ten ter te y e d l".split())
_TOKEN = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*")


@lru_cache(maxsize=1)
def _lists() -> Dict[str, FrozenSet[str]]:
    from .name_evidence import _ordinary_words
    english = _ordinary_words() | _ENGLISH
    return {code: frozenset(w for w in words.split() if w not in english) for code, words in _WORDS.items()}


@lru_cache(maxsize=6)
def _all_words(code: str) -> FrozenSet[str]:
    return frozenset(_WORDS[code].split())


def short_language(text: str) -> Optional[str]:
    """The code of the language, or None: English, another script, or not enough to tell."""
    from .name_evidence import _ordinary_words
    words = {w.lower().replace("’", "'") for w in _TOKEN.findall(text)}
    best, most = None, 0
    for code, own in _lists().items():
        n = len(words & own)
        if n > most:
            best, most = code, n
    if most < 2 or not words & _lists()[best] - _PARTICLES:
        return None
    against = len(words & (_ordinary_words() | _ENGLISH) - _all_words(best))
    return best if most >= 2 * against else None


# Finds of the readers that learned English only, and of rules that take the word before a name along
_TO_CUT = {"word_model", "second_reader", "completed_name", "whole_name", "own_whole_name", "speaker"}
_NAMES_TOO = frozenset("mia domingo nova sol rosa vera franco bruno marco angel tu ben jan".split())

# Last names are words as well: "Olá Inês Casa", "Nom : Ville". Here whatever was found stays
_GREETED = re.compile(r"(?<!\w)(?:hola|buenos días|buenas tardes|buenas noches|estimad[oa]s?|querid[oa]s?|olá|oi|bom dia|boa tarde|boa noite|prezad[oa]s?|car[oa]|salut|bonjour|bonsoir|coucou|ch[eè]re?|ciao|salve|buongiorno|buonasera|gentile|egregio|"
                      r"hallo|hi|hey|hej|moin|servus|guten (?:tag|morgen|abend)|liebe[rs]?|sehr geehrte[r]?|hoi|dag|goede(?:morgen|middag|navond)|beste|geachte|lieve|"
                      # Thanks, and the end of a letter
                      r"gracias|obrigad[oa]|merci|grazie|danke|bedankt|dank je)[ ,]{1,2}$|(?:saludos?|cumprimentos|abraços?|cordialement|amicalement|saluti|gr[uü](?:ß|ss)en?|groet(?:en|jes)?|gracias|obrigad[oa]|merci|grazie|danke|bedankt)[,.!]?[ ]*\n\s*$", re.IGNORECASE)
_NAME_FIELD = re.compile(r"(?:name|nombre|nome|nom|naam|apellidos?|apodo|alias|sobrenome|apelido|alcunha|prénom|surnom|cognome|soprannome|kunde|kundin|patient|cliente?|paciente|paziente|klant|asistentes|participantes|presentes|présents|presenti|partecipanti|teilnehmer|anwesend|aanwezig|deelnemers)[\"'*_]*[ ]?(?:\([^()\n]{1,20}\)[ ]?)?[:=|][\"'*_ ]*$", re.IGNORECASE)


def without_own_words(text: str, entities: List) -> List:
    """A short German text goes to the English readers, which know its names. Ordinary words are cut from their finds.

    What stays of "maresciallo Santoro ha sentito la" is "Santoro". A word with a capital straight after
    a name belongs to it, and what stands in a name field or after a greeting is not cut. A text without capitals is left as it is.
    """
    if not any(e.pattern_name in _TO_CUT for e in entities) or len(_TOKEN.findall(text)) >= 60 or text.islower():
        return entities
    code = short_language(text)
    if not code:
        return entities
    own, out = _all_words(code) - _NAMES_TOO, []
    for e in entities:
        if e.pattern_name not in _TO_CUT or e.entity_type not in ("PERSON", "LOCATION", "COMPANY") or re.search(r"[\d@]", e.text):
            out.append(e)
            continue
        runs, start, end, before, in_field = [], None, None, None, False
        for w in _TOKEN.finditer(text, e.start, e.end):
            low, lead = w.group().lower(), text[max(0, w.start() - 40):w.start()]
            # Nothing but spaces and "de la" since the last word that stays
            beside = start is not None and not re.search(r"[^\w ]", text[end:w.start()])
            in_field = in_field and beside or bool(_NAME_FIELD.search(lead))
            keep = in_field or bool(_GREETED.search(lead))
            if low in _PARTICLES and not keep:
                before = w.start() if before is None else before
            elif keep or w.group()[0].isupper() and (beside or low not in own):
                start = (w.start() if before is None else before) if start is None else start
                end, before = w.end(), None
            else:
                runs += [(start, end)] if start is not None else []
                start = before = None
        runs += [(start, end)] if start is not None else []
        out += [replace(e, start=a, end=b, text=text[a:b]) for a, b in runs]
    return out
