# What the engine finds

This page lists the names the engine gives to what it finds, one example of each, and how they relate to common privacy rules.
`tests/test_reference_doc.py` checks every example in the first table against the engine.

Finding a type is not the same as finding every case of it. See [Performance](../README.md#performance) for how much is missed,
and check the result before you share it.

## Types, with an example of each

| Type | Example | Also covers |
|---|---|---|
| `PERSON` | `Patient name: Maria Gonzalez` | |
| `EMAIL_ADDRESS` | `john.doe@example.com` | |
| `PHONE_NUMBER` | `(416) 555-0123` | fax numbers |
| `LOCATION` | `123 Main St, Toronto, ON M5V 2H1` | street addresses, cities, postal codes |
| `COORDINATES` | `40.7128, -74.0060` | degrees, minutes and seconds |
| `DATE_TIME` | `Date of birth: 04/12/1988` | |
| `AGE` | `25 years old` | |
| `GENDER` | `Gender: Non-binary` | |
| `NATIONAL_ID` | `SSN 482-91-4821` | national numbers of many countries |
| `PASSPORT` | `AB123456` | |
| `DRIVERS_LICENSE` | `A1234-12345-12345` | |
| `UK_NHS` | `NHS number: 943 476 5919` | |
| `CREDIT_CARD` | `4111 1111 1111 1111` | |
| `IBAN_CODE` | `IBAN DE89370400440532013000` | |
| `BANK_NUMBER` | `Account number: 004839201` | |
| `FINANCIAL` | `SWIFT: DEUTDEFF` | salaries, balances, amounts of money |
| `CRYPTO` | `Wallet: bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq` | |
| `CREDENTIAL` | `AKIAIOSFODNN7EXAMPLE` | passwords, keys and tokens |
| `USERNAME` | `Username: jsmith88` | |
| `MEDICAL` | `Diagnosed with Type 2 Diabetes` | medicines, ICD-10 codes, blood types, record numbers with a label |
| `SENSITIVE` | `Ethnicity: Hispanic` | labelled religion, politics, union, orientation, immigration status, genetic tests |
| `BIOMETRIC` | `BIO-7459126830` | labelled IDs, not the fingerprint or voice itself |
| `ID` | `Health plan ID: HPN-992013` | customer, employee and member numbers with a label |
| `IP_ADDRESS` | `192.168.1.1` | |
| `NETWORK` | `00:1A:2B:3C:4D:5E` | device IDs, cookies |
| `URL` | `https://example.com/profile/maria` | |
| `VEHICLE_ID` | `1HGBH41JXMN109186` | licence plates come out as `VEHICLE` |
| `COMPANY` | `Company: Acme Widgets Inc.` | |

In pictures and PDFs it also finds `FACE`, `QR_CODE` and `BARCODE`. `JOB_TITLE` needs the optional Job Titles package.

One value can come back under two names, such as a passport number that also looks like a user name. When you hide what was
found, hide all of it. Switches and thresholds are set for the main types only: `SWITCH_FOR` in `hush_engine/detection_config.py`
says which switch a type follows, so `PASSPORT` follows `NATIONAL_ID`.

## What it does not find

- Religion, politics, health and similar when they are told in a sentence and not labelled: "Mother is Catholic."
- Most criminal records. "Convicted of theft" is found, other wordings often are not.
- Opening hours and other spans of time, such as "9:00 to 17:30". Single times and dates are hidden.
- Numbers of four or five digits with no word beside them: "Please look up 48213." With "my customer number is" in front, it is found.
- More in other languages than in English, see [Other languages](../README.md#other-languages).

## How the types relate to privacy rules

These tables help you choose what to look for. They are not legal advice, and using the engine does not make a document meet any
of these rules. For ready-made choices, see the presets in `hush_engine/presets.json`: `FileRouter().detect(path, preset=id)`.

### The 18 identifiers in HIPAA's Safe Harbor list

| Identifier | Types |
|---|---|
| Names | `PERSON` |
| Places smaller than a state | `LOCATION`, `COORDINATES` |
| Dates, and ages over 89 | `DATE_TIME`, `AGE` |
| Phone and fax numbers | `PHONE_NUMBER` |
| Email addresses | `EMAIL_ADDRESS` |
| Social Security numbers | `NATIONAL_ID` |
| Medical record numbers | `MEDICAL`, `ID`, when labelled |
| Health plan numbers | `ID`, when labelled |
| Account numbers | `BANK_NUMBER`, `ID`, when labelled |
| Certificate and licence numbers | `DRIVERS_LICENSE`, `ID` |
| Vehicle identifiers | `VEHICLE_ID`, `VEHICLE` |
| Device identifiers | `NETWORK` |
| Web addresses | `URL` |
| IP addresses | `IP_ADDRESS` |
| Biometric identifiers | `BIOMETRIC`, only labelled IDs |
| Full-face photographs | `FACE` |
| Any other unique number or code | `ID`, when labelled |

### Special categories in GDPR Article 9

| Category | Types |
|---|---|
| Racial or ethnic origin, politics, religion, union membership | `SENSITIVE`, when labelled |
| Genetic data | `SENSITIVE`, when labelled |
| Biometric data | `BIOMETRIC`, only labelled IDs; `FACE` in pictures |
| Health | `MEDICAL` |
| Sex life or sexual orientation | `SENSITIVE`, when labelled |

## Sources

- [NIST SP 800-122, protecting personal information](https://csrc.nist.gov/pubs/sp/800/122/final)
- [GDPR Article 9](https://gdpr-info.eu/art-9-gdpr/)
- [The 18 HIPAA identifiers](https://cphs.berkeley.edu/hipaa/hipaa18.html)
- [CCPA](https://oag.ca.gov/privacy/ccpa)
