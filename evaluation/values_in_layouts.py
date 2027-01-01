"""Invented addresses, passports, birth dates, badges, network addresses and passwords in many wordings.

    python -m evaluation.values_in_layouts                  # coverage by kind, for both halves
    python -m evaluation.values_in_layouts --misses address # wordings that leave something readable

Every value is put in every wording of its kind. Values and wordings are divided in two halves by
their place in the list: "read" is for writing rules, "check" gives totals only. Nothing is real.
"""

import argparse
import os
import sys
from collections import defaultdict

ADDRESSES = """Holt & Marsh Ltd, 48 Quarry Rise, Brackenford BF4 8QT
Unit 7, Tallow House, 21 Wharf Lane, Saltmere, Kent, SM3 7PL, United Kingdom
Flat 3B, 112 Orchard View, Dunmore East, Co. Waterford, X91 K2P7, Ireland
Suite 410, 7720 Cedar Hollow Blvd, Plainsboro, NJ 08536
4821 W Maple Ridge Rd Apt 12C, Tulsa, Oklahoma 74107, USA
PO Box 482, Mount Barker SA 5251, Australia
Level 9, 48 Kerridge Street, Southbank VIC 3006
Lindenweg 14b, 48231 Warendorf
Hinterhaus 2. OG, Kastanienallee 82, 10435 Berlin, Deutschland
12 bis rue des Tanneurs, 2e étage, 69005 Lyon
Résidence Les Ormes, Bâtiment C, 7 allée des Peupliers, 33600 Pessac, France
Calle de la Encina 27, 3º B, 28014 Madrid, España
Av. Insurgentes Sur 1482, Piso 5, Col. Del Valle, 03100 Ciudad de México, CDMX
Rua das Laranjeiras, 482, apto 71, Cosme Velho, Rio de Janeiro - RJ, 22240-006, Brasil
Via Garibaldi 48, interno 6, 40123 Bologna BO, Italia
Prinsengracht 482-III, 1016 HK Amsterdam, Nederland
ul. Kwiatowa 17/4, 31-482 Kraków, Polska
Storgatan 21 A, 114 55 Stockholm, Sverige
Solveien 48, 0482 Oslo, Norge
Flat No. 302, Shanti Apartments, 4th Cross, Indiranagar, Bengaluru, Karnataka 560038, India
H-48, Sector 12, Near City Hospital, Noida, Uttar Pradesh - 201301
2-14-8 Higashi-Azabu, Minato-ku, Tokyo 106-0044, Japan
Room 1204, Building 8, 482 Jianguo Road, Chaoyang District, Beijing 100022, China
Blk 482 Tampines Street 43 #08-217, Singapore 520482
Flat 12B, 8/F, Wing Lok Mansion, 48 Nathan Road, Kowloon, Hong Kong
102-dong 1504-ho, 48 Teheran-ro, Gangnam-gu, Seoul 06142, South Korea
Villa 17, Street 4B, Al Barsha 2, Dubai, United Arab Emirates
Atatürk Caddesi No: 48 Daire: 7, 34728 Kadıköy/İstanbul, Türkiye
48 Adeola Odeku Street, Victoria Island, Lagos, Nigeria
Plot 48, Bombo Road, Kampala, Uganda
House 21, Road 7, Block C, Banani, Dhaka 1213, Bangladesh
ul. Lesnaya, d. 48, kv. 12, Moscow 127055, Russia
Kossuth Lajos utca 48. II/6, 1053 Budapest, Hungary
Leoforos Kifisias 48, 115 26 Athens, Greece
Bajcsy köz 7, Szeged
The Old Rectory, Church End, Little Marlow, Bucks
48 Karori Rd, RD 2, Masterton 5882, New Zealand
1482, rue Sherbrooke Ouest, bureau 300, Montréal (Québec) H3G 1K4, Canada
Jl. Melati No. 48, RT 04/RW 07, Kebayoran Baru, Jakarta Selatan 12160, Indonesia
482/7 Soi Sukhumvit 48, Khlong Toei, Bangkok 10110, Thailand""".split("\n")

# Street words in small letters, invented towns, Indian house numbers, military post
PLAIN = """Studio 3 Holt mews, West Ann
48/12, Quarry Nagar, Bokaro
07 Marsh ford, Lake Annmouth
H.No. 482, Tallow Zila, Brackpur 482177
482 Kestrel Brook Apt. 177
Flat 48p Ann camp, Holtmouth, ZE4 8QT
0 Saltmere plaza
482, Lamp Marg
USS Holt, FPO AE 48217
Kestrelborough, MA 48217
PSC 4821, Box 177, APO AP 48217
48 Otter Fields Suite 482, North Ivy, TX 48217, Andorra
Marsh stravenue, Oakfurt
482 Lantern club, East Oak, Zambia
82, Otter Chowk, Brackpur, Mizoram
48 Lamp Islands, Port Ivy, New Hampshire
Flat 82, Juniper landing, South Kestrelstad
4821 Ivy Manors, Saint Helena
H.No. 04 Kettle Ganj, Oakganj-482177
482 Birch overpass
Flat No. 48 Otter Path, Lampur 482177, Tripura
9 Heron Square, Lake Ivyton, GU 04821, Cook Islands
Studio 48, Tuba prairie, Ottermouth, E4 8QT
482 Tuba Key, Juniperberg
Flat 05 Ivy trail, New Lamp
48217 Otter Trace Suite 048, Kettlechester, Palau
82/482 Marsh Road, Ottergarh
Unit 4821 Box 0482, DPO AA 48217
482 Ann Unions, Tubaside, Wyoming 48217
Otterhaven, Timor-Leste""".split("\n")
IN_RECORDS = ["Shipper: {}, Phone: 555-0148", "residing at {}, born on 1984-05-06.", "Incident at {} on 2024-05-06 was closed.", "| 2024-05-06 | {} | -48.00 |", "Consignee: {}/Items: 2", "Customer 48217, {}, Visa 4821",
              "Order ORD-48217 is on its way to {}.", "Inspection of the site {} (passed)", "Anna Holt, {}, +1 482 555 0148", "Permit for {} granted to the owner.", "[\"{}\", \"none\"]", "**Location:** {}\n**Time:** 14:30",
              "Driver: Holt; Pickup: {}; Weight: 48 kg", "Emergency contact: Anna, {}. Blood type O", "The fire at {} spread fast.", "<address>{}</address>"]

IN_TEXT = ["Please send the papers to {} before Friday.", "She has lived at {} since 2019.", "Address: {}", "He works at {} and takes the bus.",
           "| Anna | {} | active |", "Kind regards,\nAnna Holt\n{}\n", "The parcel for {} was returned.", "Our office moved from {} last spring.",
           "{\"name\": \"A. Holt\", \"address\": \"{}\"}", "Deliver to: {}\nCarrier: road", "We met outside {}, where the meeting took place.", "- {}\n- to be confirmed",
           "The tenant of {} has paid.", "Registered office: {}.", "My home address is {}, thank you.", "Invoice to {} for services."]
ON_LINES = ["Ship to:\n{}", "Anna Holt\n{}", "{}\n\nDear Anna,", "From:\n{}\nDate: 4 May"]

KINDS = {
    "address": (ADDRESSES, IN_TEXT),
    "address on lines": ([a.replace(", ", "\n") for a in ADDRESSES], ON_LINES),
    "plain address": (PLAIN, IN_RECORDS),
    "passport": ("482193377|X4821933|C4821933K|PA4821933|L8982190C3|C01X21T93|48AB21933|XK482193|A48219337|EK4821933|G48219337|Z4821933|YA4821933|48 2193377|N4821933|AB 482193|P482193A|E48219337|FH482193|K4821933E".split("|"),
                 ["The traveller showed {} at the border.", "Visa application: holder {}, single entry.", "At immigration she handed over her document, {}, and waited.", "Document no. {} expires in May; the consulate will renew it.",
                  "Travel papers: {}", "Embassy notes: lost document {} reported by the holder.", "Check-in: Holt/Anna, nationality British, {}, seat 14A", "The officer at passport control wrote down {}.",
                  "| Holt | GBR | {} | 2031 |\nPassport list", "ID check done against {} (travel document).", "Her residence permit replaced {} last year.", "Customs declaration signed, document {}."]),
    "birth date": ("the fourth of March 1982|4th day of March, 1982|March the 4th, 1982|4-III-1982|1982, March 4|04MAR1982|4.3.82|1982/3/4|04 03 1982|4 de marzo de 1982|4. März 1982|4 mars 1982|March 1982|'82, 4 March|nineteen eighty-two|04-Mar-82|19820304|4th March '82|Thursday, 4 March 1982|3/4/82".split("|"),
                   ["She was born on {} in Leeds.", "Date of birth: {}", "DOB {}", "Patient, b. {}, was seen today.", "He came into the world {}.", "Birthday: {}", "Anna Holt ({}) applied.", "Her date of birth is {}.",
                    "{\"dob\": \"{}\"}", "Born {}, she moved early.", "| Holt | {} |\nName and birth date", "geboren am {}"]),
    "badge": ("48217|B-4821|E48217|004821|NV-48217|4821-K|EMP.48217|AK 4821|48 217|S4821|QX48K21|H/4821|FTE-0482|4821B|W0048217|1-4821|N48-217|k48217|PER_4821|77.482".split("|"),
              ["Badge {} opened the north door.", "Employee {} was on shift.", "Anna Holt ({}) signed the sheet.", "Staff no. {} called in sick.", "Shift lead: {}", "Ask {} on the night team for the key.",
               "Access card {} was reported lost.", "| Anna Holt | {} | Night |\n| badge holders |", "The badge reads {}.", "Operator ID {} logged off at 17:30.", "Payroll number: {}", "Approved by {} on Monday."]),
    "network address": ("84.12.9.0/24|84.12.9.10-84.12.9.55|84.12.9.10-55|84.12.9.10:8443|84.12.9.*|84.12.9.10/32|[2a02:4d60::9]:8443|2a02:4d60:7::/48|84.12.9.10 - 84.12.9.55|84.12.9.10 255.255.255.0|84.12.9.10%eth0|84.12.9.x|2a02:4d60::9%en0|84-12-9-10|84.12.9[.]10|84[.]12[.]9[.]10|::ffff:84.12.9.10|84.12.9.10,55|84.12.9.10 port 8443|84.12.9.10/255.255.255.0".split("|"),
                        ["Traffic from {} was blocked.", "Allow {} in the firewall.", "ssh login from {} failed", "The VPN hands out {}.", "src={} dst=any", "| gateway | {} |", "Server: {}", "He connected through {}, we think."]),
    "password": ("Marigold77|kestrel-lamp-oak|9f!Tuba|moonharbour|QUIETFOX|t4M!q@z8|482193|Summer2024!|hunter_two|Br1dge|correct horse battery|aB3$|Zx9kLm2Pq|letmein|P@rsnip|4821|!!Otter!!|blue.kettle.7|Ivy&Oak1|ÄpfelBaum9".split("|"),
                 ["The password is {} for now.", "Log in with anna and {} as the password.", "I set her password to {} yesterday.", "Use {} to sign in, then change the password.", "Password: {}", "Her password used to be {}.",
                  "the wifi password's {} btw", "password = \"{}\"", "For the portal the user is anna, the password {}.", "My PIN and password are both {}.", "He typed {} as his password.", "Your temporary password, {}, expires today."]),
}


def documents(kind, half):
    values, wordings = KINDS[kind]
    for i, value in enumerate(values[half::2]):
        for j, wording in enumerate(wordings[half::2]):
            yield i, j, wording.replace("{}", value), value


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--misses", help="kinds, with commas between them")
    p.add_argument("--count", type=int, default=40)
    args = p.parse_args()
    out, sys.stdout = sys.stdout, open(os.devnull, "w")
    from hush_engine.detectors import PIIDetector
    detector = PIIDetector()
    for kind in KINDS:
        totals, missed = [], defaultdict(list)
        for half in (0, 1):
            whole = count = 0
            for i, j, text, value in documents(kind, half):
                covered = {k for e in detector.analyze_text(text) for k in range(e.start, e.end)}
                at = text.index(value)
                shown = "".join("█" if k in covered else text[k] for k in range(at, at + len(value)))
                good = not any(c.isalnum() for c in shown)
                whole += good
                count += 1
                if not good and not half:
                    missed[shown.replace("\n", "/")].append(j)
            totals.append(f"{whole / count:6.1%} of {count}")
        print(f"{kind:18s} read {totals[0]:16s} check {totals[1]}", file=out)
        if args.misses and kind in args.misses.split(","):
            for shown, where in sorted(missed.items(), key=lambda x: -len(x[1]))[:args.count]:
                print("   ", shown, where, file=out)


if __name__ == "__main__":
    main()
