"""Templates of the `test` split. Do not open this file while you work on detection.

The split only measures something as long as nobody writes rules with it in mind.
"""

TEST = [
    ("letter", "{DATE}\n\n{PERSON}\n{ADDRESS_LINES}\n\nDear Mr. {FAMILY_NAME},\n\nYour application has been approved. Questions can go to {EMAIL} or {PHONE}."),
    ("letter", "I am writing on behalf of my neighbour, {PERSON}, who lives at {ADDRESS}. The street light outside has been broken since {DATE}."),
    ("email", "On {DATE}, {PERSON} wrote:\n> Could you forward this to {PERSON}? The best address is {EMAIL}.\n\nDone. I also left a voicemail at {PHONE}."),
    ("email", "Subject: Re: moving day\n\nThe new place is {ADDRESS}. {GIVEN_NAME} has the keys, mobile {PHONE}."),
    ("form", "APPLICANT INFORMATION\nFull legal name    {PERSON}\nBirth date         {DATE}\nSSN                {SSN}\nCurrent residence  {ADDRESS}\nContact            {PHONE} / {EMAIL}"),
    ("form", "Emergency contact form\nChild: {PERSON}\nParent or guardian: {PERSON}\nHome phone: {PHONE}\nDoctor: Dr. {PERSON}"),
    ("medical", "DISCHARGE SUMMARY\nName: {PERSON}\nMedical record number {MRN}\nAdmitted {DATE}, discharged {DATE}\nInsurance member ID {HEALTH_PLAN}\n\n{AGE} y/o with type 2 diabetes. Will follow up with Dr. {PERSON}."),
    ("medical", "Spoke with {PERSON}'s daughter {GIVEN_NAME} today at {PHONE}. She says the new dose is working."),
    ("legal", "This Agreement is made on {DATE} between {COMPANY} and {PERSON}, residing at {ADDRESS} (the \"Tenant\")."),
    ("legal", "Q. Please state your name for the record.\nA. {PERSON}.\nQ. And your Social Security number?\nA. It is {SSN}.\nQ. Where did you live on {DATE}?\nA. At {ADDRESS}."),
    ("finance", "Direct debit authorisation\nAccount name: {PERSON}\nAccount number: {BANK_ACCOUNT}\nIBAN: {IBAN}\nSigned on {DATE}"),
    ("finance", "Receipt 88120. {PERSON} paid $1,240.00 with Visa {CARD}. A copy was sent to {EMAIL}."),
    ("chat", "customer: hi its {PERSON}\ncustomer: i moved to {ADDRESS}\nagent: thanks {GIVEN_NAME}, what number can we reach you at\ncustomer: {PHONE}"),
    ("log", "WARN 14:02:11 failed login for {EMAIL} from {IP}, account locked"),
    ("travel", "Booking confirmed for {PERSON} (passport {PASSPORT}). Check in on {DATE}. Send changes to {EMAIL}."),
    ("notes", "Interview notes: {PERSON} grew up in a small town, later worked for {COMPANY}. {PERSON}, a former manager, gave a reference."),
    ("table", "Name,Email,Phone,Birthday\n{PERSON_PLAIN},{EMAIL},{PHONE},{DATE}\n{PERSON_PLAIN},{EMAIL},{PHONE},{DATE}\n{PERSON_PLAIN},{EMAIL},{PHONE},{DATE}"),
    ("ids", "Ontario health number {OHIP} belongs to {PERSON}."),
    ("ids", "Quebec health insurance card: {RAMQ}, expires next year"),
    ("ids", "USCIS notice. Beneficiary {PERSON}. A-Number: {A_NUMBER}"),
    ("ids", "Permanent Account Number {PAN} was verified by the tax office."),
    ("ids", "Clave CURP {CURP}, expedida a {PERSON}"),
    ("ids", "{MRZ}\n\nImage captured at the border kiosk."),
    ("ids", "wallet: {ETH_WALLET}\nstatus: confirmed"),
    ("ids", "I wrote down the wallet seed phrase: {SEED_PHRASE}\nplease keep it safe"),
    ("keys", "The build fails with 401. We use the key {API_KEY} in staging."),
    ("keys", '{{"service": "chat", "apiKey": "{API_KEY}", "timeout": 30}}'),
    ("sensitive", "Intake form\nClient: {PERSON}\n{LABELLED}\nReferred by: self"),
    ("clean", "Minutes\nThe Finance and Legal teams presented. The Board approved the Annual Report. Next review is in the spring. Ticket 10442 stays open until version 2.0.3 ships."),
    ("clean", "Reflection and Learning\n\nStorytelling made the abstract concrete. Our group used Mind Mapping to sort the feedback, then ranked each idea by cost and effort."),
    ("clean", "Item,Qty,Unit price,Category\nGarden Hose,4,19.99,Outdoor\nDesk Lamp,2,34.50,Lighting\nCoffee Grinder,1,59.00,Kitchen"),
    ("clean", "Clearance: Top Secret\nLocation type: Warehouse\nShift: Night\nTraining: Complete\nEquipment: Forklift, Pallet Jack"),
]
