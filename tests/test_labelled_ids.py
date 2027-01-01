"""Labelled numbers, codes and secrets: whole values, and nothing that only looks like one."""

import pytest

from hush_engine.detectors.labelled_ids import find_columns, find_labelled_ids, whole_code


def hidden(text):
    covered = set()
    for m in find_labelled_ids(text) + find_columns(text):
        covered.update(range(m.start, m.end))
    return "".join("█" if i in covered else c for i, c in enumerate(text))


@pytest.mark.parametrize("text,value", [
    ("Customer ID: CUST-48213-AB", "CUST-48213-AB"),
    ("customerNo=48213", "48213"),
    ('{"client_ref": "K7-2291-XQ"}', "K7-2291-XQ"),
    ("<customer_id>AC/2291/07</customer_id>", "AC/2291/07"),
    ("Her employee number is HR 4471 QL, starting today.", "HR 4471 QL"),
    ("The member ID on file is 9TX4-MK2-RR71. Is that right?", "9TX4-MK2-RR71"),
    ("ZX-4471-88 is the customer number we were given.", "ZX-4471-88"),
    ("agent: what is your member ID?\ncustomer: sure, it's H88-120-441", "H88-120-441"),
    ("Tickets, badge number E104422, two items missing", "E104422"),
    ("Number plate GH 482 KL was seen outside.", "GH 482 KL"),
    ("The account ID changed from 4821-A to 4822-B yesterday.", "4821-A to 4822-B".split(" to ")),
    ("Customer IDs: K7-229, K7-230", ["K7-229", "K7-230"]),
    ("serials:\n  - SN-229-XK\n  - SN-230-XK", ["SN-229-XK", "SN-230-XK"]),
    ("We could not find 3470/FZ/57. Is that the right license number?", "3470/FZ/57"),
    ("<li><b>Client number:</b> 99184-WN-694</li>", "99184-WN-694"),
    ("My profile: https://ana-lopes.example/about, see you", "https://ana-lopes.example/about"),
    ("A grey van, KL 07 AB 1234, left the lot.", "KL 07 AB 1234"),
    ("Car details: Volkswagen Golf, green, QXA-9 82", "QXA-9 82"),
    ("Registration: 791 XUY", "791 XUY"),
    ("Customer 48213 called about a parcel.", "48213"),
    ("Customer identification number: 7630-UKDY", "7630-UKDY"),
    ("The file CUST-48213 was closed.", "CUST-48213"),
    ("I set the password to Silver&Coffee32 for now.", "Silver&Coffee32"),
    ("Password: correct horse battery staple", "correct horse battery staple"),
    ("The password is tK0(ft)2W today", "tK0(ft)2W"),
    ("The customer (QXKRTL) agreed.", "QXKRTL"),
    ("CVV: 482", "482"),
    ("# Admin credentials\ngholt:t4M!q@z8Kc#2", "t4M!q@z8Kc#2"),
    ("The Buyer is in charge of keeping the password MoonHarbour#Slow secret", "MoonHarbour#Slow"),
    ("Your code (PIN) for opening the customer portal is 482193.", "482193"),
    ("The CVV code 482 was typed in.", "482"),
    ("I want to reset my PIN to 482193.", "482193"),
    ("The SWIFT code QBLKUS3NXXX is for transfers.", "QBLKUS3NXXX"),
    ("Routing number  | 482193706  |", "482193706"),
    ("Set-Cookie: sid=q8Zk2; Path=/; Secure", "sid=q8Zk2; Path=/; Secure"),
    ("The cookie visitor=k2l9x was found.", "visitor=k2l9x"),
    ("Meet at 48.2191 N, 12.9034 E tomorrow", "48.2191 N, 12.9034 E"),
    ("The key read_dev_7Kq2Zt9XbV4mLr8P works.", "read_dev_7Kq2Zt9XbV4mLr8P"),
    ("Number 482-193-706 51 is hers", "482-193-706 51"),
    ("Account 48-219X. User ID: 48-219X", "48-219X"),
    ("Hash | Author | Lines\nx | gholtby | 3", "gholtby"),
    ("Customer IDs\n1. 4821\n2. QXKRTL\n3. 77/21-X", ["4821", "QXKRTL", "77/21-X"]),
    ("Neither client number 4821 nor 9917 is right.", ["4821", "9917"]),
    ("You asked for the case number. It is 48210.", "48210"),
    ("48210 was entered in the field for the case number.", "48210"),
    ("Q-4821\n^ client ID, do not lose", "Q-4821"),
    ("Kundennummer: 48210", "48210"),
    ("numéro de dossier 77/AB/12", "77/AB/12"),
    ("The username is rivergarden today.", "rivergarden"),
    ("nom d'utilisateur: rivergarden", "rivergarden"),
    ("Tel. 030/4821993", "030/4821993"),
    ("born 9.5.77", "9.5.77"),
    ("fecha de nacimiento: 19790412", "19790412"),
    ('{"type": "staff ID", "value": "4821"}', "4821"),
    ("customer_id_4821_scan.pdf", "4821"),
    ("The passphrase is a#9A b#7C today", "a#9A b#7C"),
    ("License plate: 7ABC123", "7ABC123"),
    ("Certificate no. LIC-QC-992817", "LIC-QC-992817"),
    ("Serial number C02XG2JHKL88", "C02XG2JHKL88"),
    ("IMEI 356938 03 564380 9", "356938 03 564380 9"),
    ("password: tr0ub4dor&3", "tr0ub4dor&3"),
    ("DB_PASSWORD='(kX9]pq{4'", "(kX9]pq{4"),
    ("Your temporary password is Winter#2041!", "Winter#2041!"),
    ("Card number 4111 1111 1111 1112", "4111 1111 1111 1112"),
    ("SSN: 12-3456-789", "12-3456-789"),
    ("National Insurance number: TN 01 01 60 F", "TN 01 01 60 F"),
    ("peer fd00:12ab::9 closed", "fd00:12ab::9"),
    ("session 6b0cdca2-f790-4d4c-8520-b8d94e8f5e18 ended", "6b0cdca2-f790-4d4c-8520-b8d94e8f5e18"),
])
def test_hides_the_whole_value(text, value):
    expected = text
    for v in [value] if isinstance(value, str) else value:
        expected = expected.replace(v, "█" * len(v))
    assert hidden(text) == expected


@pytest.mark.parametrize("text", [
    "name,customer_id,state\nA,99-102-X,open\nB,99-103-Y,closed",
    "| Name | Customer ID | State |\n|---|---|---|\n| A | 99-102-X | open |\n| B | 99-103-Y | closed |",
    "name\tcustomer_id\tstate\nA\t99-102-X\topen\nB\t99-103-Y\tclosed",
    "Name    Customer ID    State\nA       99-102-X       open\nB       99-103-Y       closed",
    "INSERT INTO people (name, customer_id, state) VALUES ('A', '99-102-X', 'open'), ('B', '99-103-Y', 'closed');",
])
def test_hides_the_whole_column(text):
    left = hidden(text)
    assert "99" not in left and "open" in left and "closed" in left


@pytest.mark.parametrize("text", [
    "Product ID: AB-1234-X",
    "Order quantity 4821, unit price $12.50",
    "Version 4.12.1.30 fixes the printer driver.",
    "The password must be at least 12 characters long.",
    "password: str, token: string",
    "api_key = os.environ['SERVICE_KEY']",
    "password: ${DB_PASSWORD}",
    "customer_id INTEGER NOT NULL, status VARCHAR(255)",
    "The licence covers 250 seats. Members get 10% off in 2026.",
    "The customer number grew to 48,000 last year.",
    "Certificate courses start on 2026-05-01.",
    "Employee ID 12 months after joining",
    "The reference is RFC 2822, see also reference ISO-9001 and case CVE-2024-1234.",
    "SPDX-License-Identifier: AGPL-3.0",
    "def get_token(self):\n    \"Get token 1 from the input stream\"",
    "ip_network('10.20.0.0/16'), IPv6Network('fe80::/10')",
    "The Ford F-150, the RAM 1500 and the BMW X5 were parked on level B2 at 10:30 AM.",
    "Customer 2 of 5 answered. Customers 18 and over may join. We have 3000 customers.",
    "The password is required. The password is case-sensitive. Password: must be at least long",
    "if token and value[0] in names: token = res[-1]",
    "Staff numbers fell to 4821 in 2025. A username can have 30 letters. The handle broke.",
    "Reference range: 150-450. | Password | Failed | 2. **Password rotation:** The Client is told. - **Approval:** none",
    "The login page lists C#12, Foo&Bar1 and R&D2Team as project names.",
    "Cookies help us. PIN length is 6 digits. A swift reply. Pin 7 is ground. SWIFT is a network.",
    "Accept all cookies to continue. The PIN is sent by mail. x = a == b; path = c",
    "It handles preprocessing. The login page loads. AUDIO_FILE_ENCODING_FLOAT = 6",
    "She was born in a small town. The phone costs $799.",
    "std::vector<int> a; ratio 10:42:31",
    "commit 9fceb02d0ae598e95dc970b74767f19372d61af8",
])
def test_leaves_ordinary_text_alone(text):
    assert hidden(text) == text


@pytest.mark.parametrize("text,part,whole", [
    ("ref 4821-XK-99 ok", "4821", "4821-XK-99"),
    ("ref A.4821.99 ok", "4821", "A.4821.99"),
    ("see 4821. Next", "4821", "4821"),
    ("https://x.example/a/4821/edit", "4821", "4821"),
])
def test_no_segment_stays(text, part, whole):
    at = text.index(part)
    start, end = whole_code(text, at, at + len(part), "ID")
    assert text[start:end] == whole


def test_columns_survive_the_cleaning_of_spaces():
    from hush_engine.detectors import PIIDetector
    text = "Name\tClient no.\tStatus\nNorth\t 5547/FR/94\tOpen"
    found = [e for e in PIIDetector().analyze_text(text) if e.text == "5547/FR/94"]
    assert found and text[found[0].start:found[0].end] == "5547/FR/94"


def test_a_word_next_to_an_account_number_is_not_widened():
    assert whole_code("Anna-Marie 12", 0, 4, "PERSON") == (0, 4)


def test_long_text_without_labels_is_fast():
    import time
    for text in ["a1-" * 20000, "A 1 " * 20000, "id " * 20000, "password " * 10000, "1:" * 20000]:
        began = time.process_time()
        find_labelled_ids(text) + find_columns(text)
        assert time.process_time() - began < 5


@pytest.mark.parametrize("text,link", [
    ("See linkedin.com/in/dana-whitlock/ for more.", "linkedin.com/in/dana-whitlock"),
    ("- Dana Whitlock, https://github.com/dwhitlock42, maintainer", "https://github.com/dwhitlock42"),
    ("[@dwhitlock42](https://github.com/dwhitlock42)", "https://github.com/dwhitlock42"),
    ("Follow me at https://x.com/dana_whitlock today.", "https://x.com/dana_whitlock"),
    ("My page is www.facebook.com/dana.whitlock.9 now.", "www.facebook.com/dana.whitlock.9"),
])
def test_profile_pages_of_people(text, link):
    assert link in [text[m.start:m.end] for m in find_labelled_ids(text)]


@pytest.mark.parametrize("text", [
    "Our firm is at https://www.linkedin.com/company/northwind-traders today.",
    "Study at linkedin.com/school/state-college today.",
    "Clone https://github.com/numpy/numpy.git to start.",
    "Report bugs at https://github.com/numpy/numpy/issues/12 please.",
    "All projects are under github.com/orgs/kubernetes here.",
    "Join https://www.facebook.com/groups/gardeners today.",
    "github.com/trending shows what is new",
    "facebook.com/marketplace has a table",
    "Plans are on dropbox.com/business and netflix.com/browse.",
])
def test_links_to_organisations_and_repositories_are_not_profiles(text):
    assert find_labelled_ids(text) == []


@pytest.mark.parametrize("text,value", [
    ('{"user": "guest", "pass": "kT8qD7fM"}', "kT8qD7fM"), ("curl -u guest:kT8qD7fM https://files.example/list", "kT8qD7fM"), ("Passwort: kT8qD7fM", "kT8qD7fM"),
    ("my pass is kT8qD7fM", "kT8qD7fM"), ("Credentials: guest / kT8qD7fM", "kT8qD7fM"), ("GET /api/v2/customers/33-2598-25/orders 200", "33-2598-25"),
    ("Kundennummer: 22990920", "22990920"), ("customers EMB-377-G6 and YDA-164-W7 asked", "YDA-164-W7"), ("Customer ID: 342.629.67", "342.629.67"),
])
def test_other_words_commands_and_paths(text, value):
    assert value in [text[m.start:m.end] for m in find_labelled_ids(text)]


@pytest.mark.parametrize("text", [
    "Pass: 12\nFail: 3", "Tests pass: yes, all of them", "The pass is closed in winter.", "def f():\n    pass\n\nx = 1", "access: read / write", "GET /users/profile/edit",
    "/accounts/2024/report", "curl -u user:password https://x", "customers 3 and 4 left",
])
def test_pass_is_not_always_a_password(text):
    assert find_labelled_ids(text) == []


@pytest.mark.parametrize("piece", ["password aA1!", "login: gholt, ", "pin 4821 ", "cookie a=b; ", "ID: 4821-77 "])
def test_repeated_labels_do_not_slow_the_search(piece):
    import time

    from hush_engine.detectors.labelled_ids import find_labelled_ids
    start = time.process_time()
    find_labelled_ids((piece * 20000)[:20000])
    assert time.process_time() - start < 1
