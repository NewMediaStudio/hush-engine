"""More practice for licence plates, customer numbers and passwords, in many countries' formats and in running text.

    python -m evaluation --split ids-2 | ids-2-clean

The check halves (`ids-2-check`, `ids-2-clean-check`) have other formats, words and sentences,
and were written before the rules. Look at their scores, not at their misses.
"""

import random
import re
from typing import List

from .documents import Document
from .practice_ids import _value

SPLITS = ["ids-2", "ids-2-check", "ids-2-clean", "ids-2-clean-check"]

_WORDS = {"tune": "summer tiger coffee orange dragon garden pepper silver window rocket maple thunder".split(),
          "check": "winter monkey banana purple falcon kitchen cookie golden bridge comet cedar lightning".split()}

# Shapes as in practice_ids.py. « is a word with a capital, » one without
VALUES = {
    "tune": {
        "LICENSE_PLATE": [
            "9AAA999", "AAA 9999", "AAA-9999", "AAA 999", "999 AAA", "AA 99999", "999-AAA", "AA9 9AA", "99-A999", "999999", "A99-AAA", "AAA9999",  # US, Canada
            "AA99 AAA", "A999 AAA", "AAA 999A",  # UK
            "AA-999-AA", "A AA 9999", "A-AA 999", "9999 AAA", "AA 999 AA", "99-AAA-9",  # EU
            "KA 01 AA 9999", "MH12AA9999", "DL 9C AA 9999",  # India
            "AAA 99A", "999 AAA", "AAA99A",  # Australia
        ],
        "CUSTOMER_ID": ["99999", "9999", "9999999", "C99999", "CUST-9999", "CUST99999", "AA-99999", "9999-AAAA", "C-99-9999", "999-999-999", "AAA9999AA", "99999-A"],
        "PASSWORD": ["«99", "»»99", "«#99!", "«»", "»-»-»", "aA9(aa)9A", "«, 99", "$»99", "[9aaA9aa", "9999aaaa", "«&«99", "Aaa9*9aA!", "»99»", "«_99_$"],
    },
    "check": {
        "LICENSE_PLATE": [
            "9AA A99", "AAAA 999", "AAAA-999", "A99 9AA", "999 9AA", "AA-99999", "AAA 99", "99999AA", "9999 AA", "AA 9999", "A999999", "9-99999",
            "AA99AAA", "A99 AAA", "AAA 9999", "AAA 9A",
            "AA 999-AA", "AA 99 AAA", "9AAA999", "9999-AAA", "A 99999 A", "99-AA-AA", "AAA-AA 999",
            "TN 07 AA 9999", "KL07A9999", "UP 99 A 9999",
            "9AA 9AA", "AA 99 AA", "9AA9AA",
        ],
        "CUSTOMER_ID": ["999999", "9999", "99999999", "K999999", "CID-99999", "CUS_99999", "9999/99", "AAAA-9999", "C99-99999", "99 99 99", "AA9999", "999999-99"],
        "PASSWORD": ["«999", "»9»9", "«@9999", "««", "» » » »", "aa9)Aa(9a", "«;99»", "%»99", "{9aA9aaA", "aaaa9999A", "«+«9", "9Aa#aA9?", "A9»!", "»9999.»"],
    },
}

SENTENCES = {
    "tune": {
        "LICENSE_PLATE": [
            "The witness saw a grey van, {V}, leave the lot at about nine.",
            "A blue Honda Civic with plates {V} was towed on Friday.",
            "My car ({V}) has been parked on level two since Monday.",
            "Vehicle: 2019 Ford F-150, silver\nPlate: {V}\nPermit expires in June",
            "Officer stopped a truck registered as {V} for speeding.",
            "Please move the vehicle {V}, it is blocking the gate.",
            "make,model,license_plate,colour\nToyota,Corolla,{V},red\nMazda,CX-5,{W},white",
            "Vehicle\tReg No\tDriver bay\nVan\t{V}\t4\nTruck\t{W}\t7",
            "Rental agreement\nCar: Kia Rio\nRegistration: {V}\nFuel: full",
            '{"vehicle": {"make": "BMW", "plate": "{V}", "seats": 5}}',
            "License Plate Number: {V}\nState: Ohio",
            "The driver of {V} left without paying for the parking.",
            "Its licence plate reads {V}, and the back light is broken.",
            "Two cars were involved: {V} and {W}.",
            "gate log 08:14 plate={V} direction=in",
        ],
        "CUSTOMER_ID": [
            "Customer {V} called about a late parcel.",
            "Client {V} asked for a refund on Tuesday.",
            "Dear customer {V},\n\nYour contract ends next month.",
            "customer_id\tplan\tstate\n{V}\tbasic\topen\n{W}\tfull\tclosed",
            "Customer identification number: {V}",
            "Our system lists you as {V} (customer).",
            "cust: {V} | status: open | priority: low",
            "The complaint from customer no {V} was closed.",
            "id,customer,amount\n1,{V},20.00\n2,{W},35.50",
            "Customer #{V} has two open requests.",
            "Your client code with us is {V}.",
            "Account holder: customer {V}\nBalance: settled",
            "Log in with your customer ID ({V}) to see the bill.",
            "logger.info('sync done', customer='{V}')",
            "Customer ID\n{V}\nCustomer since\n2019",
        ],
        "PASSWORD": [
            "Password: {V}",
            "Your new password is {V}. Change it after you log in.",
            "I set the password to {V} for now.",
            "Use {V} as the password for the guest network.",
            "Username: guest\nPassword: {V}\nServer: files",
            "password={V}",
            '{"login": "guest", "password": "{V}"}',
            "The wifi password is \"{V}\" and it works on both floors.",
            "login\tpassword\tactive\nguest\t{V}\tyes\nadmin\t{W}\tyes",
            "We have reset your password. Temporary password: {V}\n\nThe support team",
            "mysql -u root --password='{V}' shop",
            "agent: what is the password on the account?\ncustomer: {V}",
            "Her password was {V} until last week.",
            "Sign in as guest with password {V} and open the report.",
        ],
    },
    "check": {
        "LICENSE_PLATE": [
            "Neighbours reported a black SUV, number {V}, idling outside the school.",
            "He drives a white Tesla Model 3, plate {V}.",
            "Parking ticket issued to {V} on Elm Street at 14:20.",
            "Car details: Volkswagen Golf, green, {V}",
            "The insurer needs a photo of the car showing {V} on the back.",
            "The motorcycle bearing {V} was found near the river.",
            "vehicle_plate;brand;bay\n{V};Opel;3\n{W};Fiat;9",
            "Brand     Plate number     Bay\nOpel      {V}      3\nFiat      {W}      9",
            "Loan vehicle\nMake/Model: Nissan Leaf\nReg: {V}\nMileage: 30,412",
            '<vehicle make="Audi" licensePlate="{V}" doors="5"/>',
            "Plate no: {V}, issued in Texas",
            "A silver sedan ({V}) hit the fence and drove off.",
            "Tag {V} came back as a stolen vehicle.",
            "The camera read {V} at the toll booth and {W} a minute later.",
            "UPDATE cars SET license_plate = '{V}' WHERE bay = 3;",
        ],
        "CUSTOMER_ID": [
            "We spoke with customer {V} this morning.",
            "The order was placed by client {V}.",
            "Hello,\n\nI am customer {V} and my bill is wrong.",
            "| Customer | Plan | State |\n|---|---|---|\n| {V} | basic | open |\n| {W} | full | closed |",
            "Client identifier {V}",
            "You are registered with us under {V}, which is your customer number.",
            "client={V} action=renew result=ok",
            "Ticket opened for cust. {V}; call back tomorrow.",
            "CustomerID;Segment\n{V};retail\n{W};business",
            "Refund approved for client #{V}.",
            "Customer account number: {V}\nPlan: basic",
            "Bill to\nCustomer no.: {V}\nTerms: 30 days",
            "Quote {V} (your customer number) when you call.",
            "SELECT name FROM orders WHERE customer_id = {V};",
            "Customer Number     {V}\nCustomer Since      2019",
        ],
        "PASSWORD": [
            "password - {V}",
            "The password has been changed to {V}, please do not share it.",
            "Try {V}, that was the old password.",
            "Your login is guest and your password is: {V}",
            "User: guest / Password: {V} / Expires: never",
            "DB_PASS={V}\nDB_HOST=files",
            "user:\n  name: guest\n  password: \"{V}\"\n",
            "Password for the shared folder: {V}",
            "name,password,role\nguest,\"{V}\",reader\nadmin,\"{W}\",owner",
            "Default password ({V}) must be changed at first login.",
            "conn = connect(host='files', password='{V}', port=5432)",
            "Q: Which password did you use?\nA: {V}",
            "PIN and password were given by phone. Password = {V}",
            "The door app asks for a passcode, type {V} and press OK.",
        ],
    },
}

CLEAN = {
    "tune": [
        "The Ford F-150 and the Mazda CX-5 outsell the BMW X5. The RAM 1500 tows more than the Audi A4.",
        "My car is a 2019 Honda CR-V with 48,{999} km. It needs new 215/55 R17 tyres.",
        "The vehicle has {999} HP and does 0 to 100 in 4.{9} seconds. The Boeing 737 burns more fuel.",
        "Customer satisfaction was {99}% in 2024. We serve {9999} customers in 12 countries, 300 clients in the EU.",
        "A customer 40 years old pays less. Client 2 of 5 answered late. Customers 18 and over may join.",
        "The password field is empty. Your password was changed on 4 May. Password managers are a good idea.",
        "If the password is wrong three times, the account is locked. The password is case sensitive.",
        "Two cars and a truck were parked on Highway {99}, near exit {99}B, at 10:{99} AM.",
        "The van holds {999} KG. The truck route is {99} KM long and takes 45 MIN.",
        "The driver finished in P{9} at the 2024 race. Car {99} led for {99} laps.",
        "password = input('Password: ')\nif len(password) < 12: raise ValueError('too short')",
        "customer,orders,total\nretail,{999},{9999}.00\nbusiness,{99},{999}.50",
        "Mercedes C300, Volvo XC90, VW ID.4 and Tesla Model 3 were tested over {999} miles.",
        "Client meeting at 14:30 in room {999}. Vehicle inspection on 12/05/2026.",
        "Set a password of at least 12 characters. Good: long phrases. Bad: your birthday.",
        "The plate was served at 60 degrees. The registration deadline is May 15.",
    ],
    "check": [
        "A Chevrolet Silverado 2500 or a GMC Sierra 1500 can pull the trailer. The Audi Q7 cannot.",
        "The sedan costs $2{9},{999} and the SUV starts at $4{9},{999}. Both get {99} MPG.",
        "Parking level B{9}, space {999}. The garage closes at 23:{99}.",
        "In 2025, {999} new clients signed up, and customer support answered {9999} calls.",
        "Customer 1 ordered tea; customer 2 ordered coffee. The client pays within 30 days.",
        "Your password must contain a symbol. This password is too short. The password expired yesterday.",
        "The password is not stored. Never write the password down. Password reset is free.",
        "The bus {99} stops here. Trains to platform {9} leave every {99} minutes. Flight AC{999} is late.",
        "The Peugeot 308, the Fiat 500 and the Renault R5 are small cars. The Porsche 911 is not.",
        "The lorry weighs {99} T and is 12 M long. The engine is a V8 with {999} NM.",
        "form.password.required = true;\nform.password.minLength = 12;",
        "vehicle;count;year\nvan;{99};2021\ntruck;{99};2023",
        "The car was built in 1998 and sold in 2004 for {9999} EUR. It passed EURO 6 rules.",
        "client: Acme app, version 3.{99}; server: files, port {9999}; customer tier: gold",
        "Lost password? Click the link below. Passwords are hashed with SHA-256.",
        "Vehicle class M1, category B licence, tyres 205/55 R16, oil 5W-30.",
    ],
}


def _fill(shape: str, half: str, r: random.Random) -> str:
    text = _value(shape, r)
    return re.sub("[«»]", lambda m: r.choice(_WORDS[half]).capitalize() if m[0] == "«" else r.choice(_WORDS[half]), text)


def practice_ids_2(split: str, seed: int = 20270118) -> List[Document]:
    half = "check" if split.endswith("-check") else "tune"
    name, docs = f"check-{split}" if half == "check" else split, []
    if "clean" in split:
        for t, template in enumerate(CLEAN[half]):
            r = random.Random(f"{seed}/{split}/{t}")
            for i in range(6):
                text = re.sub(r"\{(9+)\}", lambda m: _value(m[1], r), template)
                docs.append(Document(f"{name}-{t}-{i}", text, [], f"{split}-{t}", ["clean"]))
        return docs
    for kind, sentences in SENTENCES[half].items():
        for t, sentence in enumerate(sentences):
            r = random.Random(f"{seed}/{split}/{kind}/{t}")
            for i, shape in enumerate(r.sample(VALUES[half][kind], 9)):
                text, spans, at = "", [], 0
                for m in re.finditer(r"\{[VW]\}", sentence):
                    text += sentence[at:m.start()]
                    value = _fill(shape, half, r)
                    spans.append((len(text), len(text) + len(value), kind))
                    text, at = text + value, m.end()
                docs.append(Document(f"{name}-{kind}-{t}-{i}", text + sentence[at:], spans, f"{split}-{kind}-{t}", [kind]))
    return docs
