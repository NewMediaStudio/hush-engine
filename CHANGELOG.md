# Changelog

All notable changes to hush-engine will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.16.0] - 2027-01-02

Documents that still show something private, from 1.15.0 to this version: 3.0% to 1.4% on the 1,000 documents 1.15.0 was released with, and none of them is worse. See the README.

### Added
- Countries, states, cities and common names are known by heart, also after a single label (`detectors/known_words.py`)
- User names made of two words with a dot, PINs inside a sentence, tracking codes written as `name=code`, long hashes, and order, invoice and ticket numbers
- Phone numbers that a narrow column cuts short: "(212) 555-01..."
- A second reading of English texts, built in and on by default (7 MB, no new dependency, no network). A small net sees the whole page and what the rules found in it, hides more of what was missed,
  and takes back firms and places that are ordinary words. `enabled_integrations["second_reader"] = False` switches it off. See `evaluation/README.md`
- A second look at small pictures at twice their size, for small, faint text (#12)
- A user name, code, number or last name that was hidden once is hidden again where it stands without its label. Nicknames, extensions and "LAST NAME ... FIRST NAME ..."
- Web addresses with a space in them, coordinates without a comma, short numbers to call, user names after a role ("your supervisor, rholt"), and the rest of a code that was hidden only in part
- Exact values written loosely or bent by a scan: "joss at fernmail dot example", an e-mail address that lost its @, a web address with a space in it, a phone number digit by digit or in words, the second of two network addresses or staff numbers, work order numbers, and a house number such as 451/4
- `python -m evaluation.label_check`: a second count beside the plain one, without labels of a test set that cannot be right. The engine itself does not change
- Nicknames, badge numbers and staff numbers after a label, under the heading of a column or after "call me" in fourteen languages
- Passwords that are ordinary words ("the password is marmalade", "admin / letmein", a key on a Wi-Fi card), door codes, and user names without an @: beside the name of a site, after "opened by", in chat lines and in paths of home folders
- A title or a rank before a hidden name is hidden with it in every language, as in English
- Short Spanish, French, German, Dutch, Italian and Portuguese texts are no longer covered as if they were English

### Changed
- The word model takes 4 MB on disk instead of 9 and decides sooner in texts of 30 words or more. With the second reader, all learned models take 11 MB (`detectors/packed_table.py`). Files with whole tables still load
- In other languages a little more ordinary text is covered than in 1.15.0, for German 14.5% instead of 13.3%, as more is hidden there
- Less processor time for the same finds: no search for a whole date in a time or in "October 2041", and phone numbers are looked up once instead of twice
- Limits for model size, file size and local paths are tested, and GitHub runs all checks for pull requests into `engine-*` branches too
- Years of a report or a budget, "3-5 business days", numbers of standards and trouble codes are no longer hidden
- Metres ("3m x 1m"), age ranges, CAS numbers, months and short forms such as "TBD" are no longer taken for private values
- Very large pages and pictures, with a side over 8,000 pixels such as A1 at 400 DPI, are read in full and hidden in the right place. Apple's text recognition misses most of an upright page that size and gives no error, so private details could stay without a warning. Earlier versions have this fault
- PDF pages too large for 400 DPI, such as A0, get a lower resolution and keep their size on paper. They used to stop with an error (#5)
- On a Mac, a missing library for faces, QR codes or barcodes stops the scan. It used to leave one line in the log (#5)
- Apple's text recognition gets a second try when it fails, and the error keeps Apple's reason (#5). When it gives no answer in three minutes, that counts as a failure too. A scan used to wait forever

### Removed
- About forty helpers that nothing called

## [1.15.0] - 2027-01-01

Documents that still show something private, from 1.13.1 to this version: on 1,000 documents made by others that nobody had used before, 58.1% to 3.0%. See the README.

### Added

- Pictures and PDFs in Chinese, Japanese, Korean and Arabic, and from macOS 27 in Hindi. The text recognition read only Latin and Cyrillic letters, so names in other writing stayed readable there. In Chinese, Japanese and Korean only the characters themselves are covered, not the line around them.
- Whole documents in Chinese (simplified and traditional), Japanese, Korean, Russian, Arabic and Hindi: names, home and work addresses, chat names, passwords behind a label, and phone numbers with their extension. Names are told by what they are made of and where they stand: who speaks in a chat, a form label, a title, the line under a closing formula. First names alone are found where only a person fits: after a greeting, in "X said that", before さん or 한테.
- Names and home and work addresses in Chinese, Japanese, Russian, Arabic, Portuguese and Dutch are found by where they stand: form fields, columns and lists of people, family members, titles, who is spoken to, and inside Chinese and Japanese sentences without spaces. A name found once is hidden at every later mention: in Russian cases, behind Arabic prefixes, with or without a space, first and last name apart.
- Dates, times and amounts are hidden in Spanish, Portuguese, French, Italian, German, Dutch, Russian, Arabic, Hindi, Chinese, Japanese and Korean just as in English: 5 marzo 2031, 15h30, 2031年3月5日, 오후 3시 30분, 4.250,00 €, 4,250円.
- Digits in Arabic, Persian, Hindi and Thai writing count as 0 to 9 for every detector, and a number or email address that touches Chinese, Japanese or Korean letters is found.
- **A learned model of our own**, built in and on by default (9 MB, no new dependency, no network). It reads a text word by word and hides names, addresses, places, numbers, user names, passwords
  and dates that the rules leave readable. `enabled_integrations["word_model"] = False` switches it off. Trained on Nemotron-PII (NVIDIA, CC BY 4.0), see `evaluation/README.md`.
- **The same model drops weak guesses.** In English texts of 40 words or more it removes a name, firm or place that only a guessing source found, when it is certain that every word of it is ordinary text and none is a known name. It never
  touches money, dates, times, labelled values, exact formats, proven names and their later mentions, or what you added yourself. `enabled_integrations["word_model_cuts"] = False` switches this off.
- In a form of two columns, a row such as "First Name | Ines" is no longer read as the heading of the table, so the labels below it ("Date of Birth") are not taken for names.
- Not taken for people any more: the "N" of "N/A", "Dear Valued Customer", the next label after an empty name field, and the names of products, chemicals and drugs, makes of cars, and labels such as "Price per unit".
- **Fewer values left readable.** A last look covers what the other rules stop short of: `ftp://` and `mailto:` addresses, coordinates without a comma, phone numbers in rare groups, network masks and ports, user names
  that stand in a sentence ("prepared by rholt"), passwords with a mark in the middle, states after "the laws of", and nicknames. See `detectors/last_gaps.py`. Patterns studied on Nemotron-PII (NVIDIA, CC BY 4.0).
- **Less ordinary text is covered.** Finds are cut back to the value: no more "The" of the next sentence, "or via", "submitted by", "blood type" or the next label. Labels taken for places or firms ("Building Permit"),
  product codes, units and keys of a file taken for user names ("ITM003", "50Hz", "request_date"), and phrases such as "Bill of Lading" or "Monthly Sales Figures" stay readable. See `detectors/tidy_finds.py`.
- Names and home addresses in Chinese, Japanese, Korean, Cyrillic, Arabic, Thai, Greek, Hebrew and Hindi writing inside English documents: after a label, beside the same name in Latin letters, in the shape of a name, and at every later mention.
- **Names that are also words** (Grace, Hope, Mark, Baker, Young, Price): hidden where the words around leave only a person, such as a title, a label, a greeting, a column or list of people, a last name next to it, an email address
  with the same name, or "Price said". Every later mention follows. "Mark the box", "May 2026", "Young people" and "Price: 20" stay readable, also where they were hidden before.
- **Whole names:** every part of a name with particles, several last names or a double last name ("Thaís dos Santos Queirós", "Sanne van den Heuvelink"), capitals of
  all Latin alphabets, nicknames ("goes by", "call me", in quotes or brackets), and later mentions in small letters, in capitals or without accents.
- **Names English does not know:** words with letters such as ț, ł, ğ, ø or ậ, two unknown names inside a sentence, and one name after "managed by" or before "said".
- **Addresses after words that announce them** ("resides at", "Address:", "delivered to") in any country's order, without a known street word or postcode. Indian
  addresses, and street words in small letters ("5 Harrow viaduct").
- **All parts of an address:** flat, floor, staircase, building, district, postcode and country beside a street or town that was found, and whole addresses of many
  countries told by their parts ("Trg Vrta 5/III, 10000 Zagreb, Croatia", "Flat 4, Block C, ...").
- **Rare wordings:** birth dates in words, Roman numerals or other languages, staff and badge numbers after the word, passport numbers with letters near travel words,
  IPv6 addresses with a port or mask, IP addresses with a mask, and passwords named after the value ("... as the password") or made of plain words.
- **Spanish, Portuguese, French, Italian, German and Dutch documents:** names with titles, initials and particles ("Dra.", "mw. A.R. van Dijk"), names after family words,
  nicknames, addresses in each language's own way, birth dates, staff, case and account numbers after their labels. The words are in `data/languages/`. Ordinary words of
  these languages, such as German nouns, are covered less often. English documents are not affected.
- **National numbers** of China, Taiwan, Korea, Japan, Russia, India, Mexico, Spain, Portugal, Brazil, Italy, France and Arabic-speaking countries, by shape or after a label.
- **Customer, case and staff numbers, logins, passwords and phone extensions** after their labels in Russian, Arabic, Hindi, Chinese, Japanese and Korean, and the file numbers of courts there.
- **Numbers and codes whose label nobody thought of**, in documents that are not in English: a code is hidden for its shape and its place, unless the words beside it say that it is a page, a standard, a version, an article for sale or a quantity.
- **Codes with Arabic letters in them** ("٦١٣٨/ق/٢٠٣١") and user names in Chinese, Japanese, Korean, Russian, Arabic and Hindi sentences.
- **About a sixth less time per document:** the patterns for phone numbers are kept instead of compiled again for each number.
- **Number plates, professional licences, health cards, accounts, logins and access cards** in Spanish, Portuguese, French, Italian, German and Dutch documents, and numbers named inside a sentence ("o chamado 613821 foi fechado").
- **Emails with mistakes or disguises**, such as `a..b@host.org` and `a.b[at]host(dot)org`.
- `evaluation/values_in_layouts.py` tests invented addresses, passports, birth dates, badges, network addresses and passwords in many wordings.
- `evaluation/names_in_layouts.py` tests invented names in 54 layouts.
- **Numbers without a label:** customer, order, case, ticket, booking and other reference numbers are found by their shape or a word such as "my case 48316", also in lists and quotes. Order numbers of up to five digits stay readable. A number found once is hidden again when it is spaced differently, shortened, or named by its last digits.
- **Handles:** user names on social networks with or without @, and logins made of a first and a last name.
- **Passports:** numbers anywhere near a mention of travel papers, and the machine-readable lines. One-time codes, and network addresses with a range, mask or port.
- `python -m evaluation.study` scores the engine on a file of outside documents and counts the documents that still show each type.
- **Whole addresses:** hidden from the house number to the postcode or country. New: rare street words, flat numbers on either side, houses with a name instead of a number, numbered highways, spelled-out house numbers, PO boxes, military addresses, plot, block and stair numbers, and the usual forms of about thirty countries. Also in capitals, without capitals, and broken over lines anywhere.
- **Addresses in parts:** a street, town, region or postcode that stands alone in a form, JSON, XML, HTML, YAML, a log, a table column, SQL, vCard, X12 or HL7 is hidden because of its label. A town is found after words such as "born in" and "lives in".
- **Places by context:** "located in", "the city of", a town before its state, region, country or postcode, tables of two columns, and address blocks with one part per line.
- **Streets with the number last:** "Street 45", "Road, Bldg 7", "Ulitsa", "cesta", Finnish and Korean streets, villas and plots.
- **Names by context:** a name is hidden everywhere if the document has the matching email address, and after "my last name is", in "I, ..., born", greetings and signatures.
- **Every part of an address:** flats in brackets, on their own line or with rarer words ("Space 22", "3rd Floor", "PMB 212"), and the country at the end, also in its own language.
- **Last names alone:** hidden in logs, records, chats and file names when the full name is elsewhere in any form ("STONE, PETER", "P. Stone", pstone@, a file name). Both sides of "Stone v. Garcia".
- **Whole dates and times:** the weekday, seconds and time zone around a date or time, "the 15th day of", and 20240915 where a date is expected.
- **Names standing alone:** a first or last name in JSON, XML, a form, a table column or SQL, after "assigned to" or "changed by", as the speaker in a chat, after a title in capitals, and logins such as `user=dstone`.
- **Passwords and customer numbers:** labels such as "pass", "pw", "Passwort" and "Kundennummer", logins in `curl` and `sshpass` commands, numbers in paths such as `/customers/4471-20/orders`, and every number in "customers X and Y".
- **Session cookies, card codes, PINs, bank codes (SWIFT and routing numbers), coordinates and random keys** are hidden by their label or shape. User names, phone numbers and birth dates are also found by their label, with labels in German, French, Spanish, Italian, Portuguese and Dutch.
- **Repeats:** a number, password or user name that has a label once is hidden everywhere else in the document.
- Names are found by their place in the text ("Prepared by", a signature, a list of people), also if no list knows them.
- **Labelled numbers and codes:** customer, employee, member, licence, certificate, device, reference and national numbers, licence plates, cards, API keys and passwords are hidden because of the label beside them, in sentences, forms, JSON, XML, logs, code, SQL and the columns of a table. Labels count in any spelling: "Customer ID", `customer_id`, `customerId`.
- Licence plates in a sentence about a vehicle (US, Canadian, UK, EU, Indian and Australian formats), and passwords made of several words.
- Cards named as such or written in groups are hidden even if the card check fails. UK temporary national insurance numbers, MAC addresses, UUIDs, all IPv6 forms and profile pages on social networks are found without a label.
- Names, addresses, firms and government IDs typed without capitals, in English text. No extra model needed.
- Names found in part are completed, titles after them included ("Peggy Stone, DDS"). Names in email headers.
- `python -m evaluation.insights` explains a test run in about 40 lines: which step lost each value, which detector raised each false alarm, and trends in the benchmark archive. Values appear only as shapes.
- `python -m evaluation --docs` runs your own practice documents.

### Changed

- **Speed on awkward text:** 10,000 characters of capitalised words took about 30 seconds and now take under one; a table of 500 rows with names and towns took 18 and takes one. `tests/test_speed.py` guards this.
- **Speed:** about half the processor time on 3,000-character pages, and less than a third on 10,000 characters.
- Labels such as "Account number:" and "-year-old" stay readable beside a hidden value.

### Fixed
- Pictures: PNG, JPEG and HEIC only, whatever the file is called, and text under transparent parts is no longer kept in the saved copy

- **Web addresses at the end of a sentence** are hidden. A full stop, a closing bracket or a "/" after the address used to leave all of it readable.
- **Names inside file names, logins and codes:** a name found once is hidden in "Vossk_1040.pdf", "scan-vossk-2.png" and "LunaraVossk7" too. In pictures, PDFs and
  spreadsheets this also works when the name stands in another block of text, on another page or in another column.
- **Names beside firms and places:** a company or place match no longer swallows the name next to it.
- **False alarms:** company patterns ignored their own capitals, so "went to the group" was hidden as a company. The same for places ("moved to Leeds" now hides only "Leeds"). Company names inside a sentence, which got lost in such a match, are now found.
- Password hashes after a label ("NT hash:") are hidden, and ordinary words behind a password label stay hidden.
- **False alarms:** headings, table labels and bold terms ("**Balance Sheet**", "| Unit Price |") are no longer hidden as names. On outside documents this halves the false alarms.
- **False alarms:** field names in JSON, logs and settings (`"contact_phone":`, `order_total=`) are no longer hidden as usernames.
- **False alarms:** opening hours ("9:00 to 17:30"), snake_case names of settings, hyphenated words, and "Analysis & Design" stay readable.
- **Hyphenated codes** are hidden to their last segment. Before, "CUST-48213-AB" could keep "CUST" or "AB".
- **Contact address:** the security, licensing and conduct pages and the package named addresses at a domain that is not ours. The right one is studio@wearenewmedia.com.
- **Documents:** `docs/PII_REFERENCE.md` is rewritten from what the engine finds today, and a test checks each of its examples.
- **Letopis (optional):** it works with tokenizers 1.0, released on 15 December 2026, which new installs on Python 3.11 and later get. Before, the model did not load and scans ran without it. Version 1.0 no longer says where in the text a token is, so the engine works that out itself, with the same results as before.

### Removed
- The tests, tools and results that used student essays from a Kaggle competition. Its rules allow no commercial use. The word and name lists that were counted from them stay
- The five small LightGBM models from February 2026 (names, places, firms, addresses, dates) and the tools that trained them. The address and company checks keep their written rules, and the engine's own word model does the rest.
  The setting `lgbm_ner` no longer does anything, and the `lightgbm` package is not needed for the tests or to work on the engine
- `hush_engine.calibration`, which nothing started

## [1.13.1] - 2026-12-30

### Fixed

- **Privacy Filter (optional):** a value it finds is hidden to its last letter. Before, the last piece was handled as a separate value, so the end of a name or the last digit of a number could stay visible (#15).
- **Optional models:** a copy without the files the engine does not need, which is how Hushbee downloads one, now loads. `python -m hush_engine.offline` downloads only the needed files too (#17).
- **Optional models:** if one is switched on but cannot be used, `hush_engine.offline.warnings()` says why, and so does `warnings` in the answer to `detectPII`. If the Privacy Filter fails during a scan, the scan returns an error.
- **Privacy Filter (optional):** it no longer hangs on its first text. LightGBM and torch each brought their own OpenMP, and the two blocked each other. The engine now reads its trained models itself and gives the same answers as before (#16).

### Removed

- The `lightgbm` package is no longer installed with the engine, and `brew install libomp` is no longer needed to use it. Both are still needed to train the models and to compare with them in the tests.

## [1.13.0] - 2026-12-30

Documents that still show something private after redaction: 9.2% on generated, held-back documents, from 56.5% before this work, and 2.7% on
150 real essays, from 30.0%. False alarms on the essays fell from 14.0 to 5.5 each.

### Fixed

- **Images and PDFs:** boxes cover every letter of a match. Lines that Apple's accurate mode skips are read again.
- **PDFs:** scanning several pages at once could crash inside Apple's name finder. It now handles one text at a time.
- **PDFs:** a redacted copy keeps the page size of the original. Pages came out four times too large.
- **Photos:** `.heic` files open and save on a Mac without extra packages. Photos taken with the phone turned stay upright.
- **Spreadsheets:** every cell of every sheet is scanned, and names in the first row count even if there are no headings.
- **Temporary files:** page previews are deleted when the engine quits. Each engine has its own folder, so starting a second one no longer deletes files the first is using. A new preview no longer deletes the one before it, which may not have been read yet; previews go after a minute.
- **Faces, QR codes and barcodes:** if one of these checks fails, the scan returns an error. Before, it looked as if nothing was there.
- **Names:** a name followed by 's is hidden ("Maria Garcia's email"). After a word split over two lines, names were covered a few letters too early.
- Two values side by side, such as a phone number and an SSN, no longer cancel each other.
- Saved switches and thresholds apply during detection.
- National ID checks that never ran, or rejected valid numbers.
- The medical, job title and Privacy Filter options, which could not find anything.
- Detection never uses the network.

### Added

- Presets for HIPAA, US court filings, GDPR, PIPEDA, CCPA and PCI DSS (`hush_engine/presets.json`).
- Developer keys, wallets, card security codes, record numbers, more national IDs, and sensitive details such as religion.
- Names by evidence: a bundled list of names from 50 more locales, repeated mentions, names in capitals, usernames.
- Addresses that wrap over two lines.
- Letopis, an optional name model for macOS, off by default (`[letopis]`). It finds names typed in lower case.
- `python -m evaluation`, and a release gate in CI (`python -m evaluation.gate`).

## [1.12.1] - 2026-05-12

### Added

- **Pinned HuggingFace revision** for the OpenAI Privacy Filter add-on. The
  loader now passes `revision=7ffa9a043d54d1be65afb281eddf0ffbe629385b`
  (current HEAD of `openai/privacy-filter` on 2026-05-12) when fetching the
  canonical Hub model. Supply-chain hardening: a malicious typosquat
  (`Open-OSS/privacy-filter`) hit HF's trending list with 244K downloads
  before HiddenLayer reported it and the repo was removed. Pinning a
  known-good SHA closes the door on a future compromise of the upstream
  repo itself. Override with `HUSH_PRIVACY_FILTER_REVISION=<sha>` or set to
  empty string to disable.
- **ONNX backend** for the Privacy Filter add-on. New
  `[privacy-filter-onnx]` extra installs `optimum[onnxruntime]` instead of
  torch. Set `HUSH_PRIVACY_FILTER_BACKEND=onnx` to load the model through
  `ORTModelForTokenClassification`. The ONNX file is selectable via
  `HUSH_PRIVACY_FILTER_ONNX_FILE` (default `onnx/model_quantized.onnx`;
  upstream also ships `model_fp16.onnx`, `model_q4.onnx`, `model_q4f16.onnx`).
  Targets edge/CPU-only deployments where the torch wheel is too heavy.

### Backward compatibility

- Default behavior unchanged. `[privacy-filter]` users get the torch path
  and the pinned revision automatically. Local checkpoints loaded via
  `HUSH_PRIVACY_FILTER_MODEL=/path/...` bypass the revision pin.

## [1.12.0] - 2026-04-23

### Added

- **Privacy Filter cascade modes.** New `privacy_filter_mode` setting on
  `DetectionConfig` with five options: `off` (default), `candidate`,
  `authoritative`, `tiebreaker`, `veto`. The old `openai_privacy_filter`
  and `openai_privacy_filter_authoritative` booleans keep working; when
  `privacy_filter_mode` is non-empty, it wins.
  - `tiebreaker` runs PF only when the ensemble has a contested-band span
    and no early-exit winner. Much lower latency than `candidate` on
    non-ambiguous documents.
  - `veto` runs PF after the cascade and drops low-confidence Hush spans
    that PF doesn't corroborate. Precision-first trade-off.
- **Per-entity exclude list.** New `privacy_filter_excluded_entities`
  setting suppresses specific hush-mapped entity types in PF output.
  Ships with `["PHONE_NUMBER"]` as the default. The 2026-04-23 Kaggle
  ablation showed PF's phone spans costing 5.71 pp of PHONE F1 versus
  Hush's libphonenumber-validated spans.
- **Contested-band tuning.** New `privacy_filter_contested_band` setting
  is the `[low, high]` score window that triggers tiebreaker mode.
  Default `[0.45, 0.75]`. Widening reduces PF call rate; narrowing
  raises it.
- **Arbiter callback hook.** `PersonRecognizer(privacy_filter_arbiter=...)`
  accepts an optional callable invoked on PF/Hush disagreements in
  tiebreaker/veto modes. Signature:
  `arbiter(text, span_text, start, end, hush_score, pf_score) -> Optional[float]`.
  Return the new score (or `None` to drop). Lets callers plug in a local
  LLM, rules engine, or custom heuristic without forking the cascade.
- `handle_save_config` RPC forwards the three new settings
  (`privacy_filter_mode`, `privacy_filter_excluded_entities`,
  `privacy_filter_contested_band`), so the Hushbee UI can expose them
  as Preferences toggles.
- 33 new unit tests under `tests/test_privacy_filter_modes.py`. They
  mock the PF model, so they run in CI without the 3 GB weights.

### Changed

- `PrivacyFilterRecognizer.__init__` accepts `excluded_entities`.
- `get_privacy_filter_recognizer(excluded_entities=...)` threads the list
  through.
- `PersonRecognizer.__init__` gains `privacy_filter_mode`,
  `privacy_filter_contested_band`, `privacy_filter_arbiter` kwargs. The
  factory `get_person_recognizer(...)` passes them through.
- `PIIDetector._add_person_recognizers` reads the new config keys and
  threads them through the factory + `PrivacyFilterRecognizer`.

### Backward compatibility

- No change to default behavior. 1.11.x users with
  `openai_privacy_filter=True` still get the candidate mode they had.
- The two legacy booleans remain functional; the new mode overrides
  them only when explicitly set.

## [1.11.2] - 2026-04-23

### Fixed

- `handle_save_config` RPC now forwards `enabled_integrations` through to
  `DetectionConfig.update_all`. 1.11.0 shipped the Privacy Filter toggles
  (`openai_privacy_filter`, `openai_privacy_filter_authoritative`) and the
  existing `spacy`, `flair`, `transformers`, `gliner` keys, but the RPC
  only accepted `thresholds` and `enabled_entities` — so the Hushbee UI
  had no path to flip any integration from Preferences. The Python API
  (`DetectionConfig.set_enabled_integration`) already worked; this
  closes the UI gap.

## [1.11.1] - 2026-04-23

### Changed

- README expansion for the OpenAI Privacy Filter add-on section:
  full link set to the OpenAI announcement, the HuggingFace model page,
  the GitHub source, and the model card PDF. Acknowledgments and Related
  sections updated to credit Privacy Filter as an optional backend.
  License-compatibility note clarifies that Apache-2.0 links cleanly
  against Hush's AGPL-3.0 license.
- CI: PyPI publishing now runs through a Trusted Publishing workflow
  (`.github/workflows/publish.yml`). Future releases ship on `v*` tag
  push, no API tokens stored anywhere.

Docs-only patch. No code changes from 1.11.0.

## [1.11.0] - 2026-04-23

### Added

- **OpenAI Privacy Filter integration** (Apache-2.0, bidirectional token
  classifier, 1.5B total parameters with 50M active). Ships as an opt-in
  add-on backend. Install with `pip install hush-engine[privacy-filter]`
  and toggle on via `DetectionConfig.set_enabled_integration(
  "openai_privacy_filter", True)`. Two gating modes:
  - **candidate** (default): Privacy Filter votes in the PERSON cascade
    alongside LightGBM, spaCy, Flair, Transformers, and contributes spans
    for EMAIL, PHONE, URL, LOCATION, DATE_TIME, FINANCIAL, CREDENTIAL.
  - **authoritative**: Privacy Filter's PERSON verdict short-circuits the
    cascade, verifiers skipped.
  Set `HUSH_PRIVACY_FILTER_MODEL=/path/to/local/dir` to load weights from
  disk instead of HuggingFace Hub.
- `PrivacyFilterRecognizer` in `hush_engine.detectors.privacy_filter_recognizer`
  maps the 7 non-PERSON OpenAI labels into the existing Presidio entity
  taxonomy.
- `tests/benchmark_accuracy.py` gains `--with-privacy-filter` and
  `--privacy-filter-ablation` flags. The ablation runs baseline and
  with-PF passes back-to-back on the same sampled rows and prints a
  side-by-side comparison with per-entity deltas.
- `tests/benchmark_llm_comparison.py` gains `openai-privacy-filter` as a
  model row, driven through `run_privacy_filter()` (uses the HF pipeline
  directly, no Ollama or LLM prompt plumbing).
- **Release privacy gates** behind a new `HUSH_AUDIT` environment flag
  (default off):
  - `~/.hush/audit.log` writer attaches a `NullHandler` when
    `HUSH_AUDIT` is unset. Release builds produce no audit log.
  - `ingestTrainingFeedback` RPC method disappears from the allow-list
    when `HUSH_AUDIT` is unset, and its handler self-gates as
    defense-in-depth.
  - When `HUSH_AUDIT=1` is set (internal debugging), audit lines carry a
    10-char SHA-256 prefix of the path instead of `.name`, `src`, `dst`.
- `FileRouter.__init__` now sweeps stale `tmp*` files out of
  `~/.hush/tmp` on startup. Every `create_secure_temp_file` caller sits
  in a `try/finally` unlink block, so preview JPEGs no longer accumulate
  between runs.

### Changed

- `pyproject.toml` adds a new `[privacy-filter]` extra (`transformers>=4.40.0`,
  `torch>=2.0.0`). The `[full]` meta-extra now includes it.
- `DEFAULT_INTEGRATIONS` in `detection_config.py` gains two keys:
  `openai_privacy_filter` and `openai_privacy_filter_authoritative`,
  both default `False`.
- `PersonRecognizer.__init__` accepts `use_privacy_filter` and
  `privacy_filter_authoritative` kwargs. `get_person_recognizer()`
  factory passes them through.
- Audit-log comments in `rpc_server.py` walked back from the old
  claim that logging filenames was safe. Filenames carry PII (e.g.
  `jane_doe_passport.jpg`), so they no longer touch disk even when
  `HUSH_AUDIT=1`.

### Fixed

- `tests/benchmark_accuracy.py` raised a hard error on missing
  `benchmark_template.html` even under `--no-pdf`, when the template
  is never used. The check now skips when `--no-pdf` is set, so the
  new ablation mode runs cleanly without a PDF converter installed.

## [1.10.2] - 2026-04-21

### Fixed

- README logo path on PyPI: switched from a repo-relative path
  (`assets/hush-engine-logo.png`) to an absolute GitHub raw URL so the
  logo renders on https://pypi.org/project/hush-engine/ as well as on
  GitHub.

## [1.10.1] - 2026-04-21

### Fixed

- Bare sibling imports in `scrub_image.py`, `scrub_spreadsheet.py`,
  `analyze_feedback.py`, `rpc_server.py`, and `ui/file_router.py` raised
  `ModuleNotFoundError` when the package was imported normally. Converted
  to proper relative imports (`from .anonymizers`, `from ..anonymizers`).
  Users on 1.10.0 who called `from hush_engine.scrub_spreadsheet import ...`
  hit this immediately.
- Missing `import sys` in `image_optimizer.py` and
  `barcode_detector_pyzbar.py` — error paths using `sys.stderr.write`
  would crash on exception instead of logging.
- `error_response` was referenced but never defined in the JSON-decode
  error handler of `rpc_server.py`, causing a `NameError` when invalid
  JSON was received.

### Added

- Hush Engine logo at the top of the README (`assets/hush-engine-logo.png`).
- Credits for Valentine Makhouleen (https://new-media.ca) and New Media
  Studio (https://wearenewmedia.com/) in README, LICENSE, and
  COMMERCIAL-LICENSING.md.
- CI: install `libomp` on macOS runners so LightGBM loads at import.

### Changed

- Benchmark dashboard: rotating metallic H cube replaces the bee logo.

## [1.10.0] - 2026-04-21

### Changed

- **License: MIT → AGPL-3.0.** Hush Engine is now dual-licensed. Open source use
  falls under AGPL-3.0. Proprietary and closed-source commercial use requires a
  commercial license; see [COMMERCIAL-LICENSING.md](COMMERCIAL-LICENSING.md).
- Version 1.9.0 (MIT) was yanked from PyPI before any significant uptake. Users
  already on 1.9.0 retain their MIT grant for that release under its original terms.

### Why

The MIT release invited unrestricted commercial use, including by surveillance
and mass-data-collection products that the project explicitly aims to be used
against. AGPL-3.0 with a commercial option preserves open source values for
researchers, non-commercial users, and AGPL-compatible projects while giving us
a conversation with commercial integrators about how Hush will be used.

## [1.9.0] - 2026-04-21 [YANKED]

> This release was published to PyPI under MIT and yanked the same day as part
> of the license change to AGPL-3.0. See 1.10.0 for the current release.



### Added

- Kaggle PII Detection 2024 benchmark. `tools/create_kaggle_golden.py` builds a 1,000-sample set (945 PII + 55 non-PII). Hush scores F1 93.0% (P=94.5%, R=91.6%) after LightGBM retraining.
- LLM comparison benchmark (`tests/benchmark_llm_comparison.py`) for Ollama (Llama, Mistral, Qwen, Phi, Gemma) and API (Claude, Gemini). Live progress feeds the dashboard.
- Curated NamesDatabase expanded by 277 names covering South Asian, Arabic, African, Hispanic, and European locales (7,233 → 7,510).
- Essay-context PERSON patterns: "According to {Name}", "{Name}'s research", "{Name} (2024)", first-line author detection.
- Financial PII patterns: salary (`$128k/yr`, `per month`, `per week`, `per day`, `per hour`), masked accounts (`****7823`), labeled balances (`Balance: $14,208.43`).
- Driver's license pattern `K420-8891-5537`.
- Credit card expiry pattern (`EXPIRES 09/28`, `EXP: 12/27`).
- OCR fragment reconstruction for credit card numbers and expiry dates split across separate OCR blocks.
- ALL CAPS name detection (PersonRecognizer converts uppercase to Title Case for NER; FP filter consults the names database before rejecting).
- Bootstrap 95% confidence intervals: `tools/bootstrap_ci.py` (5,000 resamples by default).
- Held-out test set generator: `tools/generate_holdout_set.py`.
- Custom training datasets: `tools/train_lgbm_ner.py --custom-dataset <path>`.
- 12 HTML sample mockups (banking, chat, IDs, medical, email, SaaS) with PDF and PNG exports under `tests/data/samples/`.

### Changed

- LightGBM PERSON classifier retrained with Kaggle essay data. PERSON F1 on essays: 88.9% → 93.9%.
- spaCy auto-enabled in balanced mode when installed.
- Long-text FP filters in `detect_pii()` for text > 500 chars (cuts common-word, sentence-boundary, and ALL-CAPS-header false positives).
- `calculate_metrics()` stops counting plausible-name detections as FPs when the dataset has incomplete GT labels.

### Fixed

- `$24,831.50` dollar amounts passed through the OCR-artifact filter that previously rejected them for having three distinct punctuation characters.
- USERNAME false positives on hyphenated English words (`mind-mapping`, `start-up`).
- ID digit range extended from `{6,10}` to `{6,12}` for 11- and 12-digit student IDs.

### Open source release

- Removed `CLAUDE.md` (AI assistant instructions).
- Removed committed `training/` analysis data; folder is now gitignored.
- Moved `names-dataset` (GPL-3.0) to the optional `[names]` extra. Base install is MIT-clean.
- Added `SECURITY.md`, `CODE_OF_CONDUCT.md`, GitHub issue and PR templates, and a CI workflow.
- Added ruff and pytest configuration to `pyproject.toml`.

## [1.4.0] - 2026-02-06

### Added
- **LightGBM NER classifiers** - Fast, lightweight token classification
  - 5-10x faster than transformer-based models
  - ~10MB total model size (vs 1GB+ for BERT/GLiNER)
  - Classifiers for PERSON, LOCATION, ORGANIZATION, DATE_TIME
  - Feature extraction based on token context, POS tags, and character patterns
  - `tools/train_lgbm_ner.py` for training custom classifiers
- **New entity types** for comprehensive PII coverage
  - `BIOMETRIC` - Fingerprints, facial recognition, iris scans
  - `CREDENTIAL` - Passwords, PINs, API keys (consolidates AWS_ACCESS_KEY, STRIPE_KEY)
  - `ID` - Customer ID, Employee ID, generic identifiers
  - `NATIONAL_ID` - SSN, passport, driver's license (consolidates country-specific IDs)
  - `NETWORK` - MAC addresses, device IDs, cookies, IMEI
  - `VEHICLE` - VIN, license plates
- **Precision improvement features**
  - Spatial filtering for form label detection and zone penalties
  - Negative gazetteer for common word false positive filtering
  - Version string disambiguation for IP addresses
  - Optional IVW calibration from feedback data

### Changed
- **NER model defaults** - Optimized for speed/accuracy balance
  - LightGBM NER now enabled by default
  - Heavy models (Flair, Transformers, GLiNER) disabled by default
  - Install with `pip install hush-engine[accurate]` for high-accuracy mode

### Removed
- **LLM verifier** - Removed MLX-based LLM verification
  - Replaced by more efficient LightGBM classifiers
  - Removes ~1GB model download requirement

## [1.3.0] - 2026-02-04

### Added
- **Cities database** - ~500 major world cities for improved LOCATION detection
  - US major metros, state capitals, and top 50 cities
  - Canadian, European, Asian, African, South American, and Oceanian cities
  - City lookup with country and population data
- **Countries database** - Complete country name recognition
  - Official names, common names, and demonyms
  - ISO country codes mapping
- **Text preprocessing module** - New preprocessing pipeline
  - Text normalization for improved detection consistency
  - OCR text cleanup and standardization

### Changed
- **PERSON detection improvements** - Recall improved to 74%
  - Enhanced multi-NER cascade with better name matching
  - Improved title + name detection (Dr., Mr., Mrs., etc.)
  - Better handling of names with middle initials
- **ADDRESS/LOCATION detection** - Recall improved to 65%
  - Cities database integration for context-aware detection
  - Improved international address format recognition
  - Better street name and postal code matching
- **OCR bounding box padding** - More accurate text region extraction
  - Reduced edge clipping for better text capture
  - Improved alignment for redaction

### Performance
- PERSON recall: 74% (up from previous baseline)
- ADDRESS recall: 65% (up from previous baseline)
- Overall detection accuracy improved across all entity types

## [1.2.0] - 2026-02-02

### Added
- **AGE detection** - Detects age mentions in various formats
  - Patterns: "25 years old", "Age: 45", "aged 30", "32-year-old"
  - Contextual detection with entity type `AGE`
- **SWIFT/BIC code labels** - Improved financial entity detection
  - Better labeling for SWIFT codes in `FINANCIAL` entity type
  - BIC code pattern recognition
- **Currency detection improvements** - Enhanced financial patterns
  - Currency with spaces after symbol ($100, €50)
  - International currency formats (INR, GBP, EUR, USD)
- **Body part medical terms** - Expanded pattern-based medical detection
  - Anatomical terms for medical document processing
- **Title + name detection** - Better person recognition
  - Professional titles (Dr., Prof., Rev., etc.)
  - Honorifics combined with names
- **Training infrastructure** - New feedback analysis system
  - `tools/feedback_analyzer.py` for analyzing user feedback
  - Automated recommendations for detection improvements
  - Claude-actionable JSON output for iterative improvements
- **Benchmark system** - Accuracy testing framework
  - `tests/benchmark_accuracy.py` for measuring detection accuracy
  - Historical benchmark tracking
  - Ground truth caching

### Changed
- Detection thresholds tuned based on feedback analysis
- Improved false positive filtering across all entity types

## [1.1.1] - 2026-02-02

### Added
- **Multi-name company pattern** - Detects "Name, Name and Name" format (e.g., "Nguyen, Turner and Mcgee")
  - Covers 41% of company names in training data that use this pattern
  - Score: 0.85 (high confidence)

### Changed
- **LOCATION filtering improvements**
  - Added minimum 4-character length requirement to filter short false positives ("in", "as", "WY")
  - Increased confidence threshold from 0.60 to 0.65
  - Added blocklist for common short phrases ("claimed as", "delay in", "lakhs in")

- **COMPANY filtering improvements**
  - Reduced hyphenated company pattern score from 0.65 to 0.55 to reduce false positives
  - Added blocklist for hyphenated adjectives ("cross-verified", "high-value", "tax-related")
  - Added maximum length check and phrase filtering
  - Allows dual PERSON/COMPANY detection for ambiguous patterns like "Jackson-Guzman"

- **PERSON filtering improvements**
  - Added US cities commonly confused with names (Austin, Jackson, Madison, Houston, etc.)
  - Added last names that appear in company names (Hill, Coleman, Phillips, etc.)
  - Added credit card brand names (Visa, Mastercard, Maestro) to blocklist
  - Preserved detection of hyphenated surnames (can be both person and company)

- **DATE_TIME filtering**
  - Added filtering for fiscal year phrases ("fiscal year ending", "year ended")
  - Added filtering for standalone month names
  - Increased confidence threshold to 0.75

- **FINANCIAL filtering**
  - Added filtering for plain currency amounts ($125,000, INR 2 Lakhs)
  - Added filtering for amounts with currency codes (USD 100, EUR 500)

### Performance
- Text-based detection F1 improved from 62.7% to 76.8%
- Precision improved from 49.0% to 65.8% (+16.8%)
- Recall improved from 87.2% to 92.2% (+5.0%)
- False positives reduced by 48% (233 → 120)

## [1.1.0] - 2026-02-02

### Added
- **International PII Validation**
  - IBAN validation for 116 countries (php-iban registry)
  - Phone number validation for 150+ countries (ariankoochak patterns + phonenumbers library)
  - National ID validation for 35+ countries via python-stdnum
  - Checksum algorithms: Luhn, Verhoeff, Mod-11, Mod-97

- **Locale-Aware Detection**
  - Automatic document locale detection from content patterns
  - Confidence boosting for locale-specific entity types
  - Support for 30+ locales (ISO codes)

- **Table Detection**
  - Context-aware PII detection for structured data
  - Header-based confidence boosting (e.g., "SSN" column boosts SSN detection)
  - Spreadsheet column analysis

- **Medical NER** (now optional: `pip install hush-engine[medical]`)
  - Pattern-based detection ships by default (blood types, ICD-10, conditions, medications)
  - Optional: Fast Data Science NER for broader disease/drug coverage

- **Face Detection**
  - OpenCV Haar cascade face detection in images
  - Automatic face region identification for redaction

- **New Validators Module**
  - `validate_iban()` - ISO 13616 IBAN validation
  - `validate_bic()` - BIC/SWIFT code validation
  - `validate_phone()` - International phone validation
  - `validate_credit_card()` - Luhn checksum validation
  - `validate_national_id()` - Country-specific ID validation
  - `validate_south_african_id()` - South African ID validation

### Changed
- Detection engine now uses validation libraries instead of pattern-only matching
- Improved false positive filtering for credit card vs national ID detection

### Fixed
- IBAN detection no longer produces duplicates (unified to IBAN_CODE entity type)
- National ID no longer falsely matches credit card numbers

## [1.0.3] - 2026-01-30

### Fixed
- **Critical:** Fixed PDF export bar misalignment by using correct DPI processor
  - Export now uses 400 DPI (matching detection) instead of 150 DPI (preview)
  - Redaction bars in exported PDFs now align perfectly with detected text
  - Root cause: coordinate mismatch (400 DPI bboxes applied to 150 DPI images = 2.67x error)
- Preserved DPI metadata when saving temporary PDF page images for OCR processing
  - Ensures consistent detection across single-page and multi-page PDFs

### Changed
- `save_scrubbed_pdf()` now uses `pdf_processor` (400 DPI) instead of `preview_pdf_processor` (150 DPI)
- Exported PDFs are now higher quality (400 DPI, suitable for printing)

## [1.0.2] - 2026-01-30

### Added
- International street address recognition with 5 new pattern recognizers
  - Numbered street addresses (e.g., "12 Crane Ave", "221B Baker Street")
  - Street names without numbers (e.g., "Baker Street")  
  - European street formats (Rue, Via, Calle, Avenida, etc.)
  - PO Box addresses
  - Unit/apartment addresses
- Support for 20+ North American street types (US/Canada)
- Support for 15+ UK/Irish street types
- Support for Australian/NZ street types (Parade, Esplanade, Circuit)
- Support for European street prefixes (French, Italian, Spanish, German, Dutch, Portuguese)
- 7 new address-related terms added to denylist (apartment, unit, suite, floor, level, building, po box)

### Changed
- Increased default PDF processing DPI from 300 to 400 for better OCR accuracy on stylized text
- PDF detection quality now matches PNG detection quality (100% parity)
- Updated docstrings to reflect 400 DPI for OCR accuracy

### Fixed
- PDF OCR now correctly detects large stylized text, logos, and decorative fonts
- Detection boxes align correctly with 400 DPI→150 DPI preview scaling

### Performance
- Detection time increased by ~30-50% (acceptable tradeoff for 100% accuracy)
- Preview performance unchanged (still 150 DPI for display)
- PDF files with stylized text now detected completely vs ~82% at 300 DPI

## [1.0.0] - 2026-01-29

### Added
- Initial release of hush-engine
- PII detection using Microsoft Presidio
- Apple Vision Framework OCR integration
- Image anonymization (black bars, blur)
- Spreadsheet anonymization (synthetic data)
- PDF processing support
- Canadian address detection (full addresses, postal codes, provinces)
- File routing for images, PDFs, spreadsheets
- RPC server for inter-process communication

[1.4.0]: https://github.com/NewMediaStudio/hush-engine/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/NewMediaStudio/hush-engine/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/NewMediaStudio/hush-engine/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/NewMediaStudio/hush-engine/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/NewMediaStudio/hush-engine/compare/v1.0.3...v1.1.0
[1.0.3]: https://github.com/NewMediaStudio/hush-engine/compare/v1.0.2...v1.0.3
[1.0.2]: https://github.com/NewMediaStudio/hush-engine/compare/v1.0.0...v1.0.2
[1.0.0]: https://github.com/NewMediaStudio/hush-engine/releases/tag/v1.0.0
