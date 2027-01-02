# Status of the engine work

## 1.16.0: the release test (2 January 2027)
One run on the 1,000 documents of 1.15.0's release test, with the same scoring and the rules written down before it: 3.0% still showing something with 1.15.0, 1.4% (0.7 to 2.1) now. 16 documents fixed, none newly showing.
Values missed: 25 of 5,183 (44 before). Ordinary text covered: 0.82% and 0.77%. False alarms per document: 0.71 and 0.68. It is the second use of these documents; 1,900 of that half stay unused.
In the other languages, 100 documents each: as many or fewer still show something in all 15, and 0.2 to 1.7 points more ordinary text is covered (most in Hindi and German).
Counts per document: `results/1.16.0.csv.gz`, read by `python -m evaluation.published`. It also holds the counts of 1.13.1 and 1.15.0.

Known gap, also in 1.15.0: in a spreadsheet, a column of bare staff or badge numbers ("Staff no", "Employee ID") is not hidden. In texts and pictures a label right beside such a number is enough. This comes first after 1.16.0.

## 1.16.0: what it was for
Aim: leave less showing than GPT-6.2 Sol, which runs online. That is not reached; the owner decided on 2 January to release what there is and to go on from there. New: `detectors/known_words.py` (countries, regions, cities, known names, values after one label), and the word model decides sooner in texts of 30 words or more.

| | 1.15.0 | 1.16.0 | GPT-6.2 Sol |
|---|---|---|---|
| 1,633 documents: still showing something | 2.83% | 1.66% | 1.48% |
| Ordinary text covered | 1.48% | 1.44% | 2.20% |
| False alarms per document | 0.72 | 0.70 | 1.14 |
| 534 harder documents: still showing something | 11.95% | 10.63% | 7.21% |
| Model files | 8.6 MB | 10.9 MB | online |

The gap to GPT on the 1,633 is 0.2 points (27 documents against 24), between -0.5 and 0.9, so neither is ahead for certain. These documents were used before, and the kinds of value missed there guided this work: this is an estimate, not a last test.
Tried without gain: still lower limits, and training the word model for four rounds on all documents. More than half of what is left on the Nemotron practice documents is labelled wrongly.

### Wider training documents (`tools/write_documents.py`), started 2 January 2027
Written before the first run. Why: on the 534 harder outside documents, 56 show something with this engine and 38 with GPT-6.2 Sol. By type (counts only, no text was read) the gap is nicknames (10 of 63 missed, GPT 0),
staff numbers (18 of 324, GPT 7) and first or last names alone (9, GPT 1); on full names this engine is ahead (3, GPT 11). So these types guided the work, and a gain on those documents is an estimate and no clean test.
The page reader learned from 89,904 documents of one source: half have 102 words or fewer, and 59 in all mention a nickname.
What is new: a language model on this computer writes documents of many kinds around invented people, so every private value is known. One model (Qwen 3.5 9B) writes what is trained on, another (Gemma 4 12B) what is tested on.
**Counts as a gain:** at least 15% fewer of the documents by Gemma still showing something, no more ordinary text covered there than +0.1 points, and a pass of the usual gate. Then one measurement on the outside documents, whatever it says.

**Result: not taken.** Three tries, the most we allow for one idea. Each passed the goal above and failed the usual gate. The outside documents were not measured, and the reader that is in the engine stays.

| | Before | Try 1 | Try 2 | Try 3 | Limit |
|---|---|---|---|---|---|
| 400 documents by Gemma, still showing something | 154 | 36 | 47 | 45 | 130 |
| Nicknames missed there (1,397) | 336 | 25 | 45 | 42 | |
| Phone numbers missed there (189) | 9 | 14 | 14 | 14 | |
| Ordinary text covered there | 1.21% | 1.12% | 1.14% | 1.14% | 1.31% |
| Practice, Nemotron: newly showing something (fixed: none) | | 3 | 2 | 0 | 0 |
| Practice, Gretel: ordinary text covered | 4.86% | 4.96% | 4.90% | 4.92% | 4.91% |
| Languages, never read (713), showing something | 122 | 122 | 121 | 121 | 122 |
| Tests failed | 0 | 1 | 0 | 1 | 0 |
| Model files | 10.9 MB | 12.0 MB | 12.0 MB | 12.0 MB | 20 MB |

All three went on from the net in the engine for two rounds. Try 1 filled each of the 2,379 documents 16 times at a rate of 4e-4, tries 2 and 3 filled them 8 times at 3e-4.

- Try 1 was taught that places the writing model made up are ordinary text, and let street names through. `fill` now leaves out every name and place it did not put in itself.
- Try 2 had seen streets almost only with a house number (all but 201 of 10,728). `fill` now drops the number from about a third.
- Try 3 covers single words with a capital ("Save", "Bug", "MRN") and the year in a report's title. Nicknames are also single words with a capital, and the new documents hold few labels, titles and forms that name nobody.

The large gain on the documents by Gemma hardly shows on practice documents or languages. Both writing models were given the same kind of instructions, so that test is close to the training.
**Next, if this is taken up again:** documents that name nobody (menus, labels, report titles with years, log lines) next to those about people, and more different documents in place of more fillings of the same ones.

**A fourth and last try, allowed by the owner on 2 January.** Written before it ran. 1,000 documents by the same model that name nobody (`write --nobody`): labels, forms, reports with years, logs. Everything else is as in try 3: same start, 2 rounds, 3e-4.
Same goal, same gate, same limits. If it passes, the outside documents are measured once. If not, the idea is dropped.

**Result: passed the gate, not taken.** The gain did not reach the outside documents, so the larger net is not worth its size. The reader that is in the engine stays, and the idea is dropped.

| | Before | Try 4 | Limit |
|---|---|---|---|
| 400 documents by Gemma, still showing something | 154 | 44 | 130 |
| Nicknames missed there (1,397) | 336 | 45 | |
| Phone numbers missed there (189) | 9 | 14 | |
| Ordinary text covered there | 1.21% | 1.14% | 1.31% |
| Practice, Nemotron: newly showing something | | 0 (2 fixed) | 0 |
| Practice, Gretel: ordinary text covered | 4.86% | 4.89% | 4.91% |
| Languages, never read (713), showing something | 122 | 121 | 122 |
| Model files | 10.9 MB | 12.0 MB | 20 MB |
| **1,633 outside documents** | 27 = 1.66% | 29 = 1.78% | |
| 1,633 outside documents, without doubtful labels | 22 | 24 | |
| **534 harder outside documents** | 10.63% | 10.63% | |

- On the harder documents, missed nicknames went from 10 to 4 of 63, but no fewer documents show something. Staff numbers stayed at 18 of 324.
- The documents that name nobody did what they were for: no single ordinary words or years were covered that made a test fail.
- The test on documents by Gemma promised far more than came true. A new test set needs to be of another kind than the training documents, and not only written by another model.

### The round of 1 and 2 January 2027: four times smaller, as accurate
Five pieces of work at the same time, each measured by one gate against the start of the round.

| | Start of the round | End |
|---|---|---|
| Model files | 40.0 MB | 10.9 MB |
| Processor time per document | 50 ms | 42 ms |
| Practice documents still showing something (9,571) | 107 | 95 |
| Languages, never read (713) | 132 | 122 |
| **1,633 outside documents** | 27 = 1.66% | 27 = 1.66% |
| **534 harder outside documents** | 10.82% | 10.63% |

**The gain on practice documents did not carry over to the outside documents.** The rules for harder documents were written after reading what was missed on practice documents, and fit those. What the round brought is size, speed and
other languages. More rules of this kind are not the way to GPT's 7.21% on the harder documents.

The outside documents were measured twice: after the three nets became one (1.72% and 10.25%), and at the end. Nothing was chosen by them.

Without labels that cannot be right (`label_check`), the same rule for every model:

| 1,633 outside documents still showing something | All labels | Without doubtful labels |
|---|---|---|
| Hush Engine, this version | 27 | 22 |
| GPT-6.2 Sol | 24 | 20 |
| Gemma 4 12B | 98 | 94 |
| Qwen 3.5 9B | 245 | 242 |

### Names told by their place alone: not taken, 1 January 2027
"fwd this to Okonjo", "Room 12 - Fitzwilliam": a rule that takes an unknown word in the place of a name (branch `team-shapes-names`). On our own unread lines it finds 8 more of 24 that still show something, but ordinary
lines with a find go from 10 to 13 of 81, and nothing changes on the 9,571 practice documents. The gate says no gain. The outside documents are not used to choose between ideas, so they did not decide this. It may come back with
a net that learned such lines, or with practice documents by others that hold them.

### Wrong labels in the practice sets (`evaluation/label_check.py`), 1 January 2027
A second count beside the plain one, never instead of it. One rule reads the label, the value and the text, not what an engine found, and lets go of labels that cannot be right: empty places to fill in,
names of fields, ordinary words marked as a town, a PIN or a mail address, bare names of cookies. Documents keep their place in the total.

| Still showing something | All labels | Without doubtful labels | Values missed |
|---|---|---|---|
| 3,071 Nemotron-PII, practice | 47 = 1.53% | 21 = 0.68% | 100 and 30 |
| 4,000 Nemotron-PII, practice | 50 = 1.25% | 25 = 0.62% | 89 and 30 |
| 2,500 by Gretel, practice | 10 = 0.40% | 10 = 0.40% | 10 and 10 |

By this rule 129 of the 189 values missed on Nemotron-PII (68%) have a wrong label, and 0.3% to 0.5% of all its labels. It is careful: some labels that a reader would call wrong still count.
How it was made: our misses on these sets had been read before the rule was written, so it knows their kinds. It was committed before its first count. Then the labels it let go were read, and real values among them
(web addresses in brackets, a county, a phone number, a speaker) made it stricter; the counts above did not change. Of 159 labels it lets go in 20,000 other Nemotron documents, read after that, none was a real value.
It does not look for the opposite: private values without a label, which count as false alarms.

### Two trials without a gain, 1 January 2027
What counts as a gain was committed first. Code and plan are in commit 4316a86.
- **A doubt for the whole document** ("something may still be readable here"), added up from what the nets think of the words that stay readable. Asked for: half of the documents still showing a real value, with 5% flagged.
  Two tries, three ways of adding up. The best finds 6 of 35 on the 6,500 practice documents, and 4 of 21 on the 3,071 (the longest 5% alone find 3). What the nets overlook, they do not doubt either.
  A check like this needs another source than the same nets.
- **Limits by conformal risk control**: all limits of the nets moved together, by the smallest step that keeps a promised share of documents. No move hides more without more false alarms. Two lower fixes 2 of 47 documents (3,071 set)
  for 0.64 to 0.72 false alarms per document, four lower 7 for 0.93. Today's limits are a fair choice. A promise does not carry over either: 1.00% chosen on the 6,500 documents gave 1.53% on the 3,071.
  So no share of clean documents can be promised for documents of another kind.

What was read for it. Numbers are the authors' own; most are preprints.
- [Conformal Risk Control](https://arxiv.org/abs/2208.02814) (2022, revised June 2025): the method; it holds only for documents like those it was chosen on.
- [CARE](https://arxiv.org/abs/2606.08969) (June 2026): flags sentences of medical summaries for review, 8 to 24% of them for 83 to 95% of the errors. It judges by comparing with the source, which a redacted page does not have.
- [Is Conformal Factuality Robust?](https://arxiv.org/abs/2603.16817) (March 2026): such promises fall short when the documents differ from the calibration set.
- [Conformal prediction for named entities](https://arxiv.org/abs/2601.16999) (January 2026): long sentences fall 1.7 points short of the promise unless calibrated apart.
- [Label noise in conformal prediction](https://arxiv.org/abs/2209.14295) (2022): wrong labels mostly make the promise too careful.
- [Broad and Efficient PII Detection](https://arxiv.org/abs/2610.22597) (October 2026): in five number categories of AI4Privacy, 59 to 86% of the labels lack the context to support them; recall moves by up to 69 points with the labels alone.
- [Annotation errors in OntoNotes](https://arxiv.org/abs/2406.19172) (June 2024): about 8% of its names corrected.
- [LeakageBench](https://arxiv.org/abs/2609.02207) (September 2026): on pictures of documents the best system leaves something important on 96.8% of pages, often because the box does not cover the value.
- [Re-identification with infilling](https://arxiv.org/abs/2505.12859) (May 2025) recovers up to 80% of hidden spans if the attacker holds the original among other texts, about 10% if not (Wikipedia).
  [Ochs and Habernal](https://aclanthology.org/2026.cl-2.8/) (2026) argue that such attacks are overestimated, because the texts were known to the models.
- [On-device substitution](https://arxiv.org/abs/2605.13538) (May 2026): for training a name finder, varied random values beat more natural ones from a small language model (F1 0.51 and 0.35).

### Repeated values (`detectors/same_again.py`) and years
A user name, code, number or last name that was hidden once is hidden again where it stands without its label. New shapes: nicknames, extensions, "LAST NAME ... FIRST NAME ...". Years of reports and budgets, and "3-5 business days", stay readable.
On the 534 harder documents, 57 show something instead of 59 (GPT: 38). In 12 of the 57 only words of a label are left. Qwen has fewer false alarms (0.52). Without amounts of money, which we hide on purpose, we have 0.51 and Qwen 0.31; many of ours are dates, sample names and numbers that the test set does not mark.

While listing the columns of REDACT, the list of its general patterns came up (such as "no separator"). No document was read, but the set is a slightly less clean check for work after 1 January 2027.

### The second reader (`detectors/second_reader.py`)
The same documents before and after, each row with the real engine. None of them was used to train it. Its limits were chosen on 8,000 other Nemotron documents and on the 2,500 by Gretel; the last three rows were not used for that.

| | Still showing something | Fixed / newly showing | Ordinary text covered | False alarms per document without money |
|---|---|---|---|---|
| 2,500 practice documents by Gretel | 0.72% to 0.60% | 3 / 0 | 4.85% to 5.05% | 0.49 to 0.50 |
| 4,000 Nemotron-PII, practice | 1.77% to 1.57% | 8 / 0 | 1.02% to 0.99% | 0.36 to 0.35 |
| 1,485 Nemotron-PII, held back | 2.15% to 1.82% | 5 / 0 | 0.89% to 0.87% | 0.36 to 0.37 |
| 1,586 Nemotron-PII, held back, texts never read | 2.33% to 2.02% | 5 / 0 | 1.01% to 0.98% | 0.35 to 0.34 |

Together 21 fixed and none newly showing (p < 0.001).
Far fewer false alarms are possible only for more showing: taking back more brings them down by about 15% at the showing of before, and not to half.

### The page reader (`detectors/page_reader.py`), 1 January 2027
A small net that sees the whole page counts half, beside the two nets that see single words. It reads only texts of 30 words or more, and a name is uncovered only if the other nets agree. What it is very sure of (1.0) no longer has to pass the checks for ordinary words.

| | Still showing something | Ordinary text covered | False alarms per document |
|---|---|---|---|
| 3,071 Nemotron-PII, practice | 1.66% to 1.53% | 0.92% to 0.89% | 0.68 to 0.66 |

Four documents fixed, none newly showing on these. The limit of 1.0 was chosen on them after reading what was missed, so they flatter it.
A second net from another start, and the mean of both, gave 47 to 49 documents instead of 47: no gain, so there is one. Many of the documents left are empty form labels ("STATE OF", "[STATE]") that count as private in the set.

### Needless work, 1 January 2027
What counted as a gain: at least a tenth less processor time, and the same finds. On 9,571 practice documents every find is the same. On 325 of them, measured twice in turn with all other work of this round in both, processor time per document went from 48 to 41 ms on average, from 32 to 30 ms for the middle one and from 118 to 112 ms for the slowest twentieth.
- dateparser was asked about every "9:05 PM" and "October 2041". It has to find day, month and year, so it tried two hundred languages for nothing. About 7,000 such texts were given to it, every month with two thirds of the years from 1900 to 2099 and most times of a day: it took none for a date.
- Presidio's own phone recognizer ran beside ours. Ours knows all its regions.
What is left is spread out: about 160 patterns for each text (a tenth), the phone numbers of thirty regions (a tenth), the page reader (7%), Apple's name finder (6%).

### One net in place of three, 1 January 2027
The page reader now does the second reading alone. The two nets that see single words, with a word model each (18 MB), are gone. Nothing was trained for this; the page reader is the same file.
Counted as a gain before the first run: at least 10 MB less, in no row more documents newly showing than fixed, ordinary text at most +0.05 points, false alarms at most +0.02.

| | Still showing something | Fixed / newly showing | Ordinary text covered | False alarms per document |
|---|---|---|---|---|
| 3,071 Nemotron-PII, practice | 1.53% to 1.50% | 2 / 1 | 0.87% to 0.87% | 0.638 to 0.637 |
| 4,000 Nemotron-PII, practice | 1.25% to 1.25% | 1 / 1 | 0.93% to 0.93% | 0.722 to 0.721 |
| 2,500 practice documents by Gretel | 0.40% to 0.32% | 3 / 1 | 4.86% to 4.85% | 0.596 to 0.606 |
| 4,521 single lines of 12 to 29 words from them | 0.51% to 0.31% | not paired | | |

Model files 40.0 to 21.8 MB. The differences in the first three rows are too small to call it more accurate: it is as good, and smaller. The first 3,071 were used to choose limits of the page reader before.

The page reader may not take back people: alone it uncovered 135 of 1,603 invented people called Glen, Price or Long, which the documents did not show. Its scores and those of the word model do not tell
these from real mistakes at any limit. Now it uncovers none, for about 0.02 more false alarms per document than with it.
In a line or two it was sure that "Runway 31" and "Reorder Point" are places. There the word model may now object (by 4.5 or more, chosen on the lines above), except to countries.

Tried without gain on the page reader (scripts on the branch `reader-harder`):
- Cleaner labels by rule: only 139 of 95,482 labels in 12,000 training documents are on empty fields or ordinary words. Too few to train again for. They matter in the count of what is left, not in the teaching.
- Harder texts (one case, no line breaks, no labels, misread letters, parts of a page), 80,804 of them, three rounds from two starts. On practice documents made harder the same way the net told private words apart much better
  (at 500 ordinary words taken it missed 1,133 private ones instead of 1,669), but the engine hardly gained: 181 of 3,071 documents showed something instead of 183, and on the documents as they are 49 instead of 46. The aim was 10% fewer. What is left there is probably not for this net to solve.

### Smaller model files (`detectors/packed_table.py`), 1 January 2027
21.8 MB to 10.9 MB. Counted as a gain before the first run: under 20 MB, no document newly showing something, no slower. Where the room was:
- 13 of the 32 mixtures of the word model stopped answering early in training and still hold their starting noise. They answer to fewer than 1 word in 2,000, so they are left out. This alone changes nothing measurable.
- A third of the rows of the page reader's table were never met in the training texts and hold starting noise as well. They read as zeros now.
- Rows met less often get coarser steps: 1.23 times for every four times rarer. How often was counted on the training texts.

On the real engine with all other work of this round, whole files against packed ones. The steps were chosen on these documents, out of three settings, so they flatter it a little.

| | Whole files | Packed | Fixed / newly showing |
|---|---|---|---|
| 3,071 Nemotron-PII: documents showing something | 43 | 43 | 0 / 0 |
| 4,000 Nemotron-PII | 48 | 47 | 1 / 0 |
| 2,500 by Gretel | 5 | 5 | 0 / 0 |
| False alarms per document, the same rows | 0.637, 0.721, 0.606 | 0.639, 0.722, 0.607 | |
| Languages, parts "read" and "check" | 55 and 122 | 55 and 122 | |

One document that showed two values shows a third. `evaluation.names_that_are_words`: still none uncovered.

What did not work, measured while the two other nets were still there (9,571 documents, before: 47, 50 and 10 show something):
- Every value in 4 bits: 46, 52, 12. In 3 bits: 48, 50, 14.
- Coarser steps for both files (`--words 3 --page 0.04`): one more document shows something.

Judged by the second reading alone on 1,960 documents, and not tried on the whole engine:
- Half as many rows, folded: the loss nearly doubles.
- The page reader's starting noise taken out of every row: its loss goes from 48.6 to 70.6. The net uses the noise to tell words apart.
- A book of 256 entries for every 2 or 4 columns (product quantization): 36 and 88 words on the other side of the limit, against 11 to 17 for these files, and no smaller.

To train again or to pack with other steps, take the whole files from the commit before the packed ones. Starting the word model's mixtures with less noise in the next training may save this room from the start.

### Rare shapes (`detectors/rare_misses.py`) and plain mistakes (`detectors/tidy_finds.py`)
Rules for web addresses with a space, coordinates without a comma, short numbers to call, user names after a role, half-hidden codes and a few more. Metres taken for an age, CAS numbers, "TBD" and the like are no longer hidden.
The rules were written after reading the misses in the first three rows and in 9,071 more Nemotron training documents, so those rows flatter them. The 1,586 documents of the fourth row were among them too: we first wrote that their texts had not been read, which was wrong. Only the last row is a fair check.

| | Still showing something | Fixed / newly showing | False alarms per document |
|---|---|---|---|
| 2,500 practice documents by Gretel | 0.60% to 0.36% | 6 / 0 | 0.63 to 0.62 |
| 4,000 Nemotron-PII, practice | 1.57% to 1.40% | 7 / 0 | 0.77 to 0.75 |
| 1,485 Nemotron-PII | 1.82% to 1.55% | 4 / 0 | 0.67 to 0.64 |
| 1,586 Nemotron-PII | 2.02% to 1.77% | 4 / 0 | 0.72 to 0.70 |
| 1,633 outside documents | 1.91% to 1.84% | 1 / 0 | 0.74 to 0.74 |

On the outside documents they fix one in 31. What is left is rare and different each time, so more rules of this sort will not close the gap to GPT.

Tried and dropped:
- Taking back user names and codes: fine on Nemotron-PII, but on Gretel's documents it showed 17 user names for 10 false alarms.
- Taking back people at a lower limit: it uncovered 146 of 1,600 invented people called Glen, Price or Will Black, which the document scores did not show.
- Dates and times: what it added were opening hours and years.

### The second reader and other writing systems, 1 January 2027
The second reader learned English only, but it also judged Korean, Chinese and Arabic names inside an English log or record, and took some of them back after the rules had found them.
It now leaves everything alone that holds letters of another script. On the outside study in fourteen languages, part "check" (only counts were looked at):

| | Documents still showing something | Full names missed, all languages |
|---|---|---|
| Korean, 103 documents | 27.2% to 22.3% | 62 to 43 of 2,104 |

No other language changed on "check", nor did the ordinary text covered. On "read", where the cause was found, Korean went from 11.5% to 9.6% and Japanese from 11.1% to 5.6%.
### Nicknames, badges and staff numbers in other languages (`detectors/labels_abroad.py`), 1 January 2027
A table of labels in twelve languages besides English showed the gap: nearly every label for a nickname in Spanish, French, Italian and Chinese, and every label for an access card in Spanish, Portuguese, Dutch and German left a value readable.
The labels were written by hand, without the study. A nickname may be any word after its label; a number needs three digits.

| Outside study, documents still showing something | read | check, only counts seen |
|---|---|---|
| Spanish | 10.0% to 10.0% | 22.4% to 18.4% |
| French | 10.3% to 7.7% | 7.9% to 5.3% |
| Preferred names missed, all languages | 2 to 1 of 52 | 13 to 9 of 32 |

Ordinary text covered did not change in any language. Headings of columns and sentences such as "alle nennen mich Fritzi" are covered too, but changed nothing on the study.
Left out on purpose: labels that ask how to address somebody (稱呼, 호칭, "Anrede"), because "Mr" or a job title stands there most of the time, and 通称, Italian "detto" and Spanish "alias", which things have as well.

### Titles and ranks before a hidden name (`detectors/titles_beside_names.py`), 1 January 2027
English hides "Dr. Karen Whitfield" and "Sergeant Whitfield" whole, while "النقيب", "Капитан" and "श्रीमती" stayed before a black bar. They now go with the name. English text takes no part.
On the outside study, against the branch this one starts from: "read" 63 to 55 of 723 documents still showing something (Arabic 10 to 5), "check" 124 to 123 of 713 (Arabic 20 to 19, only counts seen). Ordinary text covered on "check" 8.44% to 8.46%.
The kind of miss was seen on "read" and the gain is mostly there, so on new documents expect the small number.
Tried and dropped: titles after the name (씨, 교수, 先生, さん). No document gained, and ordinary text covered rose by another 0.02 points.

### People beside a role, not merged, 1 January 2027
Rules for rarer last names beside a role in six languages gained one document of 713 on "check" for 252 lines, which is within chance.
A list of 34,000 names from Wikidata added nothing there either. The branch is `team-languages-roles`.
### Short texts that were read as English (`detectors/short_texts.py`), 1 January 2027
`language_of` needs a few sentences. A chat line in Dutch or a form in French counted as English, and the readers that learned English only covered its ordinary words.
Texts under 60 words now have their own test, with about 250 small words, form words and jobs for each language, written by hand. English words in the same text count against it. In 9,573 pieces cut from English documents (8, 20 and 45 words) it never answered.

| Ordinary text covered, six languages | Before | After | Documents newly showing something |
|---|---|---|---|
| Own invented texts, read half (rules made on these) | 22.4% | 13.4% | 0 |
| Own invented texts, unread half | 40.4% | 28.6% | 0 |
| Single lines of the outside study, read (700) | 14.29% | 13.72% | 0 |
| Single lines of the outside study, check (700, only counts seen) | 14.31% | 13.80% | 0 |

Tried and dropped: switching the English readers off for these texts. Covering fell to 13.0% over all languages of the unread half, but four more of the 80 documents showed something, because those readers know names that no rule finds. They now stay on, and ordinary words are cut from what they find.
Last names that are words as well ("Inês Casa", "Nom : Ville") were cut at first: 14 of 552 tries became readable. A word with a capital straight after a name now stays with it, and nothing is cut in a name field, after a greeting or thanks, or at the end of a letter. Of the 552 none is lost.
In seven other sentence forms 64 of 1,372 still are, all of them a last name alone: 60 before the colon of a chat line ("Cajero: ..."), where the word is nearly always the role.
What is still covered too much in our own French texts did not change on the unread half (60.6%).
The invented texts are in `evaluation/fresh`, with `python -m evaluation.fresh_documents` to measure on them.

## 1.15.0: the release test (1 January 2027)
1,000 more of the held-back Nemotron-PII documents that nobody had used, one run each of 1.13.1 and of the code to be released, with the rules fixed before it: 58.1% (54.9 to 61.0) still showing something before,
3.0% (2.0 to 4.2) now. 551 documents fixed, one newly showing. Values missed: 44 of 5,183. Counts per document: `results/1.16.0.csv.gz`, read by `python -m evaluation.published`. 1,900 documents of that half stay unused.

## 1.15.0: the last test (1 January 2027)
1,633 outside documents that nobody had used, one run, with rules fixed before it: 833 by Gretel and 800 held back from Nemotron-PII. The engine at dd6937f leaves 3.1% of them showing something,
Gemma 4 12B with the same list of what to hide 6.0%. The difference is 2.9 points, between 1.7 and 4.3. Details are in the [README](../README.md#beside-a-language-model).

Later that day the five LightGBM models were removed (`hush_engine/models/lgbm`, trained in February 2026). A second run on the same documents, with nothing else changed:

| | With the five | Without | Without, new limits |
|---|---|---|---|
| 1,633 documents, still showing something | 3.07% | 3.26% | 2.83% |
| Ordinary text covered | 1.55% | 1.44% | 1.48% |
| False alarms per document | 0.76 | 0.70 | 0.72 |
| Exact-span F1 | 0.898 | 0.904 | 0.901 |
| 534 REDACT documents, still showing something | 12.3% | 12.7% | 12.0% |
| 5,889 practice documents, still showing something | 3.5% | 3.7% | not run |

The last column is a third run. `SURE` in `word_model.py` had been chosen on texts that included essays, so it was chosen again without them: 2 lower for texts of 30 words
or more, the same for shorter ones. On 9,571 practice documents that hid what 44 of them still showed and broke none, for about 0.02 more false alarms per document.

These documents are used now. The next version needs new ones for its last test.

Weakest: Arabic, Brazilian Portuguese and simplified Chinese. The word model reads only English so far.

What follows is the record of earlier rounds, oldest first. Numbers there belong to the version they name.
Until 1 January 2027 these rounds were also measured on student essays from a Kaggle competition. Its rules allow no commercial use, so the essays and their results are gone from here. What was counted from them stays: `common_words.txt`, `name_words.txt` and a block of names in `curated_names.py`.

# 1.13.0

## Done
- Packaging, version, page errors, text positions, metadata removal (see `tests/test_release_fixes.py`).
- No network use while detecting (`tests/test_no_network.py`). Optional models load only if already on disk; `python -m hush_engine.offline <model>` downloads one on request.
- Evaluation (this folder).
- Medical NER and Drug NER work again. The engine expected four-part matches and the libraries return three, so nothing was ever reported.
- Job Titles: the engine reads the package's word list. The package's own code crashes on Python 3.7 and later.

## Baseline before detection changes (commit c117efd)
| | dev | test |
|---|---|---|
| Documents with a leak | 51.8% | 56.5% |
| Values fully hidden | 79.3% | 79.7% |

## After the detection changes so far
| Documents with a leak | Before | Now |
|---|---|---|
| test (never tuned on) | 56.5% | 9.2% |
| dev | 51.8% | 0.6% |
| golden-synthetic | 33.8% | 0.5% |

What is left on test is names (90% fully hidden).

- `detectors/structured.py`: keys, IDs, wallets, labelled sensitive details. New types `SENSITIVE`, `CRYPTO`, `JOB_TITLE`.
- `detectors/names_addresses.py`: trims name spans before filtering, finds labelled names, court parties, whole addresses.
- `detectors/name_evidence.py`: known first and last names together, a name alone on its line, every other mention of a found name, labelled usernames. Drops guesses such as "Launch" and "start-up".
- De-duplication keeps the longer span. It used to keep the more confident one and uncover the rest.

Two leaks fixed last, both also in 1.12.1 (`tests/test_name_positions.py`): "Garcia's" was looked up as a surname, so 51 of 168 short examples showed a name; and `PersonRecognizer` joined words split over two lines without mapping positions back, so later names were covered too early. test went from 10.7% to 9.2%. The Letopis table below was measured before.

## Images, PDFs and spreadsheets
- `ocr/vision_ocr.py`: boxes come from Vision's word positions. The old code asked the wrong object, hid the error, and guessed positions from equal letter widths, so parts of a match stayed visible beside the box.
- Apple's accurate mode silently skips whole lines (four of five in a Courier test page). A fast pass now finds them and each is read again.
- `tests/test_boxes_cover_text.py` checks pixels in four fonts and a PDF: the old code fails 9 of 14, the new code none. The text scores above cannot show this kind of leak.
- `heic.py`: iPhone photos through Apple's decoder. In a photo taken sideways the box covers the whole line, not only the match.
- `spreadsheet.py`: every cell, every sheet, hidden ones too. The copy is a new workbook with values and formatting only. `.xls` is refused with a clear message.

## Values side by side
`python -m evaluation.pairs` puts every kind of labelled value beside every other (17 kinds, 4 separators). Filters that read nearby words cancelled each other: "Phone (415) 555-0147, SSN 482-91-4821" hid neither number. Before: 5.1% of values leaked, now none. `structured.py` treats unmistakable formats as exact matches.

## Robustness and the release gate
`--stress` rewrites the dev documents: capitals, lower case, wrapped lines, hard spaces, curly marks. The first run found names in capitals (20% of documents leaked, now 6.5%) and wrapped addresses (12%, now 0.6%).
`python -m evaluation.gate` fails above the limits in `gate.py`; CI runs it on Python 3.12.
`tests/test_robustness.py` also scans in four threads. Apple's name finder shared one text between threads: a segmentation fault without the lock in `nlp/nltagger_engine.py`.
`data/popular_names/world_names.json` comes from `tools/world_names.py`. It leaves out US and UK names, because golden-synthetic was made with those.

### How the app turns Letopis on
- **Setting:** `saveConfig` with `{"enabled_integrations": {"letopis": true}}`. It is stored in `~/.hush/detection_config.json`, is off by default, and applies from the next scan. A model that could not be loaded is not tried again until the engine restarts, so restart it after a download.
- **Packages:** `tokenizers>=0.19`, `huggingface-hub>=0.23` and `pyobjc-framework-CoreML>=9.0` (the `[letopis]` extra). Needs macOS 14 or later.
- **Download, only when the person asks:** `python -m hush_engine.offline letopis`, or `snapshot_download(letopis.MODEL_ID, revision=letopis.REVISION)` with `from hush_engine.detectors import letopis`. Add `local_files_only=True` to check whether it is there. Detection never downloads it.
- **Source:** https://huggingface.co/smkrv/letopis-pii-mmbert-small-int8-coreml, revision `6ea31de6ae89f2dfc0a758d3fb8ae79a61239e8f`, Apache 2.0. Show the credit in the app; `LICENSE` and `NOTICE` come with the files.
- **Size:** 155.6 MB in 11 files.
- **Where:** the Hugging Face cache, `~/.cache/huggingface/hub/models--smkrv--letopis-pii-mmbert-small-int8-coreml` (`HF_HOME` moves it). To use another folder, set `HUSH_LETOPIS_MODEL`; it needs `config.json`, `tokenizer.json` and `MMBertPII.mlmodelc`.
- **SHA-256:** the fixed revision pins the files. The engine does not check these itself.
  - `MMBertPII.mlmodelc/weights/weight.bin` (141,463,882 bytes): `b2e854ef90e0153dab20e10de028b1d6fdbcb8b4aac6ed9406956514e7db457c`
  - `tokenizer.json` (13,718,522 bytes): `d5d80735cc9dfbbc2a4f3cc7c99300182ffffecd02fe38ab8b528d26c6220800`
  - `config.json` (3,070 bytes): `61dd1af9154558930e273daa492896cde84da2a593494ddd43c893108c9b4963`
- **If it is missing:** the engine writes `[Letopis] Switched on, but not used: ...` to stderr and scans without it. `letopis.available()` tells.
- **Tested:** the download command, then a scan with the network blocked, from Python. Not tested inside the app.

## The long-running benchmark
`tests/benchmark_accuracy.py` has 485 recorded runs since February 2026 in `tests/benchmark_history`. The runs below are in `benchmark_history_archive_2026-12-30_1.13.0.json`. The released engine scored the same today as in April, so past runs compare directly. They ran in a copy of the repository, so `benchmark_history.json` is unchanged.

| F1 (recall / precision) | Released | 1.13.0 |
|---|---|---|
| `--golden` | 99.7 (99.7 / 99.6) | 99.8 (100.0 / 99.6) |

`name_evidence.implausible` now drops a name made only of ordinary words (`data/common_words.txt`) or a country, unless a title stands before it.
The benchmark does not count two or more capitalised words as wrong.
The PDF mode does not run: `tests/data/training/benchmark_template.html` is missing and was never in git.

## Training
`tools/train_lgbm_ner.py` split single words at random after making noisy copies, and chose the threshold on the data it then reported. Now a name, with all its copies, stays on one side of a 70/10/10/10 split (train, early stopping, threshold, test). The metadata records options, seed, commit, input file hashes and results, and the engine uses the saved threshold.
The 0.99 it reports on its own generated sentences says little: they come from the same templates. Decide with `python -m evaluation --models DIR --compare ...`.

## Second round, for the version after 1.13.0
Not in 1.13.0. Planned as 1.15.0, on branch `claude/engine-1.14`. 1.14.0 is the MCP server.

| Documents with a leak | 1.13.0 | Now |
|---|---|---|
| test | 10.7% | 6.2% |
| test in lower case | 81.5% | 26.2% |

- `detectors/lower_case.py`: a known name that is not also an everyday word (`data/name_words.txt`: 180 names such as "park"). Skipped when the text does not look English.
- `name_evidence.complete_names`: "Lance ____" and "____, DDS". Written after looking at misses in golden-synthetic, so that set is practice now.

## False alarms, needless covering and speed (1.15)
Causes come from `python -m evaluation.insights`. Practice documents: `evaluation/practice_docs/ordinary.jsonl`, 30 to tune on and 30 as a check.

| | False alarms per document | Ordinary text covered |
|---|---|---|
| dev | 0.44 to 0.41 | 10.9% to 6.3% |
| test | 0.15 to 0.15 | 6.7% to 4.1% |
| golden-synthetic | 0.00 to 0.00 | 6.2% to 3.2% |
| practice | 1.33 to 1.03 | 4.6% to 3.3% |

- Median processor time: 333 to 149 ms for 3,000 characters, 1.9 to 0.6 s for 10,000.
- Largest cause: Presidio matches patterns without regard to case, so patterns that ask for capitals took ordinary words.
- Tried and dropped: distrust single words that only the statistical model takes for a name. It uncovered a rare first name.
- Labels are cut off a value only at a space or a colon. The first version also cut at a hyphen and uncovered "ID-" and "ACCT-" in front of numbers. `practice_docs/accounts.jsonl` guards against that.
- What is left is mostly by design: times, dates and amounts in logs and reports. A single time of day is still hidden.
- Field names that contain a first name (`grace_period:`) or only abbreviations (`acct_nbr:`, no quotes) are still hidden.

## Labelled numbers, codes and secrets (1.15.0)
`detectors/labelled_ids.py`: a label in any spelling, then the whole value beside it, in a table column, in an SQL insert, or as the nearest clear code in the same paragraph. `whole_code` widens a match on one segment to the whole code. Practice documents: `evaluation/practice_ids.py`.

| Fully hidden on `ids-check` | 1.15.0 before | Now |
|---|---|---|
| Customer IDs | 24% | 98% |
| Licence plates | 22% | 97% |
| Licences and certificates | 13% | 98% |
| Devices | 31% | 98% |
| Reference and other unique IDs | 15% | 92% |
| API keys and passwords | 38% | 97% |
| Employee IDs | 24% | 99% |
| Health plan numbers | 34% | 99% |
| Cards | 82% | 100% |
| National numbers | 39% | 98% |

- Both halves were written by the person who wrote the rules, so real documents will score lower. The first, easier version of the check half scored 99-100% and was replaced with a harder one.
- Ordinary letters covered needlessly: +0.6 points on `ids-check` and `ids-clean-check`, +0.3 on `test`. False alarms per document did not change on the clean halves.
- Left visible on purpose: order, invoice, product, part and build numbers, commit hashes, standards ("RFC 2822") and software licences. An unlabelled code without a known shape is still visible.
- Tried and changed: labels without "ID" or "number" ("employee E10442") only count with a clear code right beside them. Tables are read from the text as it was given, because the cleaned text has no tabs.

Second set, `ids-2-check`, written before the rules: plates 53% to 94%, customer numbers 94% to 99%, passwords 75% to 93%, no more false alarms on its clean half. A plate without a label counts only in a line that mentions a vehicle.

Third round, on outside documents: 4,000 from Nemotron-PII (NVIDIA, CC BY 4.0). Misses were read in the first 2,000 only. Fully hidden in the other 2,000, of which only scores were read:

| | Before | Now |
|---|---|---|
| Web cookies | 5% | 96% |
| Card security codes | 44% | 94% |
| PINs | 66% | 92% |
| SWIFT codes | 68% | 96% |
| Coordinates | 85% | 98% |
| User names | 76% | 86% |
| National numbers | 92% | 95% |
| Passwords | 92% | 95% |
| Reference and unique IDs | 92% | 96% |

False alarms per document there: 2.063 before, 2.069 now; in the first 2,000: 2.026 before, 2.019 now. Public web addresses, times of day and general facts such as occupation stay visible and still count as misses in that set.
Practice set `ids-4-check` (28 ways a value can sit in a document): 62% before, 91% now.

## Addresses, and the 1.15.0 round as a whole
Documents with a leak, and false alarms per document. `test` was run once, at the end.

| | 1.13.1 | 1.15.0 at the start of the round | Now |
|---|---|---|---|
| test (never tuned on) | 9.2%, 0.15 | 6.0%, 0.15 | 2.1%, 0.15 |
| dev | 0.6%, 0.44 | 0.0%, 0.44 | 0.0%, 0.43 |

Fully hidden on `places-check`, whose templates, streets and towns are other ones than in the half that was tuned on:

| | 1.13.1 | Before `place_parts.py` | Now |
|---|---|---|---|
| Whole address | 58% | 81% | 98% |
| Street | 60% | 80% | 99% |
| Town | 38% | 51% | 96% |
| Region | 40% | 49% | 96% |
| Postcode | 41% | 45% | 96% |

- `detectors/addresses.py`: whole addresses. A usual street word is enough; a rare one, or none, needs a second sign (a flat, a town with a postcode, a label).
- `detectors/place_parts.py`: parts alone in a field. The label says what the value is, the shape must fit, and neighbouring fields support each other: "state" counts only near another address field.
- The author of the rules also wrote both halves, so these numbers are kinder than strangers' documents. `places-2-check`, written after the first set was solved, had 93% of its values hidden before tuning on its other half and 99% after.
- A labelled value keeps label words inside it: "customer ID: ACCT#20417" is hidden whole.

### Names alone, passwords, customer numbers and more countries
Fully hidden on the check halves (`test` was not run again after this step; its 2.1% is from the step before):

| | 1.13.1 | Before this step | Now |
|---|---|---|---|
| Last names alone (`surnames-check`) | 74% | 77% | 95% |
| Passwords (`ids-3-check`) | 35% | 68% | 92% |
| Customer numbers (`ids-3-check`) | 34% | 81% | 92% |
| Addresses of many countries (`world-check`) | 25% | 74% | 89% |

- 1.13.1 covered some last names only by accident: its place pattern ignored capitals, so "by Berg, old" was a place. Trimming those matches uncovered the names. Now the words around them say that they are names.
- A chain of joined capitals ("Aaa-Bbb-...") made the new address pattern take minutes. It is bounded, and `tests/test_place_parts.py` checks long runs.
- Slow patterns: `whole_code` tried every split of a run of letters (3,000 hex characters: 16 s, now 0.6 s). Old company and town patterns repeated words without limit from every word, across line breaks; the limit is now eight more words. The scores did not move. What is left in a CSV with phone numbers is mostly the phone number library, which reads the text once per country.
- Not solved: a name that is also a word where nothing else marks it ("Stone noted damage").

Left: names no list knows (13% of `rare-names-check` documents leak), a town after a sentence that does not speak of living or travelling ("your order leaves ..."),
a postcode in a sentence without its label, and towns and streets without a house number typed in small letters.

### Second round, on outside documents
1,400 documents to study and 1,000 as a check, from Nemotron-PII (NVIDIA, CC BY 4.0). On the check half: false alarms 2.00 to 1.07 per document, ordinary text covered 3.4% to about 1.6%.
- Largest cause by far: any bold term counted as a name. Now a heading, a label or a phrase of ordinary words without a known name does not.
- Names kept their coverage. Occupations (3.2 points), languages (3.1) and employment status (1.8) fell: they had been covered by accident, as names, and are not a goal.
- About half of what is left are amounts of money, which stay hidden on purpose.

## Outside models
Letopis (`smkrv/letopis-pii-mmbert-small-int8-coreml`, revision 6ea31de6, 156 MB, Apache 2.0) is an option, off by default: integration switch `letopis`, code in `detectors/letopis.py`, extra `[letopis]`, download with `python -m hush_engine.offline letopis`. The person asked for it as an option on 2026-12-30. It was run with the network blocked. `python -m evaluation.letopis --split test` repeats the table; the model is not in git.

| Documents with a leak | Engine | Letopis alone | Both |
|---|---|---|---|
| test | 10.7% | 68.2% | 0.3% |
| test in lower case | 81.5% | 65.2% | 15.2% |
| golden-synthetic (first 400) | 0.5% | 63.0% | 0.0% |

Together, false alarms stay at 0.34 per test document. Letopis takes a median of 13 ms per test document on an M2 Max. It reads names well and misses most ID types, so it is an addition, not a replacement. It is Core ML, so it does not help Android as it is.
The app does not offer the switch yet. It can copy how it downloads the Privacy Filter: `letopis.MODEL_ID` and `letopis.REVISION`.
Not run: Cisco PII Scanner (finds no names) and Protegrity-PII (needs an account and a licence review).

## Settings
`DetectionConfig.wants()` applies the user's switches and moved thresholds, in text, images, PDFs and spreadsheets. An untouched threshold never hides a match. Types without a switch follow `SWITCH_FOR`. With Email off, the address is not hidden as a username, and spreadsheets clear single cells instead of columns.

## Presets
`hush_engine/presets.json` holds the data and `presets.py` explains the format. HIPAA Safe Harbor, US court Rule 5.2, GDPR, Canada, California, PCI DSS. `FileRouter.detect(path, preset=id)`, or `preset` in the `detectPII` request; `getPresets` lists them. The kept part, such as the last four digits, is written on the bar. ZIP codes go completely under HIPAA: published lists of restricted prefixes disagree. Never call the result compliant.

## Optional filters in the app's Preferences
| Filter | Verdict | Fully hidden before | Now |
|---|---|---|---|
| Medical NER | works now | 66% of conditions | 98% |
| Drug NER | works now | 72% of drug names | 100% |
| Job Titles | works now, new type `JOB_TITLE` | 15% of titles | 94% |
| eyecite | remove | finds published court citations; the engine already hides the party names | |
| SciSpaCy | remove | the package has no model in it, needs older numpy/spaCy, and genes and proteins are not private | |
| EDGAR Tools | remove | downloads public SEC filings; needs Python 3.11, the app has 3.10 | |

## Next
1. A word model for other languages, Arabic and Chinese first.

## Not in git on purpose
Saved score files (regenerate with `--save`).

## Outside documents, round one (31 December 2026)
Rules for places, streets, names and times were written after reading misses in three quarters of an outside set (see README) and checked on the other quarter, whose misses were not read.
- New: `detectors/context_evidence.py`, streets with the number last in `addresses.py`, tables of two columns in `place_parts.py`.
- Largest gains on the checked quarter: states, streets, towns and postcodes. No type fell. All practice checks and clean sets are unchanged.
- Still open: towns with nothing around them but "in", regions named alone, a first name that is not on a list and stands alone, and "v. Doe".
- Dates and times: only the rest of a date or time found in part. A time on its own stays readable in many places on purpose.

Round two: every part of an address (`rest_of_addresses`) and last names alone (`detectors/same_person.py`). On our own invented layouts, addresses hidden to the last part went from 47% to 96%, and lone last names from 54% to 86%. A last name that is also a word needs a known first name beside it in the full name; after a first name that is a word too ("Grace Stone") it can stay readable.

Merged with the third round on IDs and secrets and the second on false alarms. The filter that keeps headings and table labels readable leaves names alone that the document itself proves (`_PROVEN` in `ordinary_text.py`); without that, "Fields" after "Peter Fields" and last names in a column were readable again.

## Other languages

`other_scripts.py` finds names and addresses in other writing systems, `own_language.py` names and dates in documents written in them. Practice halves: 12% of `languages-check` documents still show something, down from 88%; `scripts-check` 0.8%, down from 95%. The word lists and the `scripts` names were written by the same hand, so that second number flatters. The names in `languages` come from Faker.

`written_facts.py` hides dates, times and amounts there as in English; `tests/test_same_in_every_language.py` holds all languages to the same list. Count needless finds without dates and amounts.

Still open: Arabic and Hindi names whose parts are not in the lists, two-character Chinese names inside a sentence, a Korean or Chinese first name alone in running text, and last names in Chinese that are also words (高, 安, 方).

## Names and addresses, the rare misses (31 December 2026, unreleased)
One readable value spoils a document, so this round counts documents, with all optional models off. On half of an outside set whose misses were not read, documents that
still show a name or address went from 13.9% to 5.4% (half that was read: 13.5% to 2.1%), with about 2% more false alarms.
- New: `detectors/whole_names.py` (all parts of a name, nicknames, later mentions), `detectors/told_addresses.py` (addresses after words that announce one), and
  `NamesOfADocument` in `same_person.py` (a name in file names and codes, across blocks, pages and columns).
- Invented names from 20 groups of languages in 54 layouts: part of a name still shows in 7.1% of cases, from 28%. Composed and decomposed accents give the same result.
- Still open: two unlisted names without accents at the start of a sentence ("Fiorenza Colantuoni paid"), unlisted names in small letters, a lone unlisted first name, lone towns after "in".

## Names that are also words
`detectors/word_names.py` decides by the words around a name such as Hope, Mark, Price or Banks. Its word lists were put together from word fields (flowers, trades, colours), not from data.

| | Before | Now |
|---|---|---|
| `names_that_are_words`, part read | 69.1% | 94.1% |
| the same, part check | 68.1% | 95.3% |
| `practice_word_names`, names hidden / words readable | 84.2% / 61.5% | 100% / 89.4% |
| the same with `--later`, written after the rules | 75.9% / 69.9% | 93.7% / 78.5% |

The two parts of `names_that_are_words` share their fifty wordings, so part check says little about new wordings. `--later` is the better guide.
Left alone on purpose: one such word alone in bold, "King signed the form", "Cash" as a customer. Still hidden without need: plants and stones in product tables and lists.

## Names and addresses in other languages
`detectors/names_abroad.py` decides by position: fields, columns, lists, family words, titles and the words beside a name. Every later mention follows from the first. Lists of given names (Russian, Arabic) and name characters (Chinese) were written by hand, and some entries were added after misses in the Faker sentences. So the wordings of "unseen" are new, but its names come from the same pool, and it flatters Arabic and Chinese a little.

Names fully hidden by `evaluation.names_abroad`, before / now. "Unseen" was written after the rules. It was counted a second time after some rules were made stricter against needless finds, and its misses were never read:

| | check | unseen |
|---|---|---|
| Chinese | 75.4% / 90.2% | 43.3% / 56.7% |
| Japanese | 76.1% / 96.2% | 61.5% / 94.2% |
| Russian | 79.4% / 95.8% | 71.7% / 90.0% |
| Arabic | 57.5% / 83.0% | 21.7% / 51.7% |
| Portuguese (Portugal) | 99.3% / 99.3% | 100% / 100% |
| Portuguese (Brazil) | 97.4% / 98.7% | 98.3% / 98.3% |
| Dutch | 95.4% / 98.0% | 98.3% / 98.3% |

Weak spots: two-character Chinese names and rare Arabic names in the middle of a sentence. Rules by wording do not reach them; they need a word list or a model that reads these languages.

Tried and dropped: any Arabic word before one that starts with ال and ends in ي (half as many needless finds again), Arabic words after any role word.

## Values written loosely or covered in part (1 January 2027)
`detectors/bent_values.py` covers the rest of a value, and exact values in a loose form. A loose form needs a word beside it that says what it is, or a find of the same kind next to it.
It was written after reading the misses of the practice documents and of the half of `evaluation.harder` that may be read. A gain meant: fewer practice documents that show something, none newly showing, no more ordinary text covered.

| Texts that still show something | Before | Now |
|---|---|---|
| practice documents (Nemotron-PII 7,071, Gretel 2,500) | 107 | 99 |
| `evaluation.harder`, lines, counts only (187) | 32 | 29 |
| `evaluation.harder`, documents, counts only (30) | 11 | 10 |

Most of what the practice documents still show are wrong marks (empty fields, "cookies", "via email"). Left alone, because only one document had them: a password with a mark at both ends, a street of one word before a line end.

## Passwords and user names in short notes (1 January 2027)
`detectors/secrets_and_handles.py`, for English texts. A list of what people say about a password ("required", "in the vault", "too short") keeps those sentences readable, the rest after "password is" is hidden.
A user name needs a site, a verb such as "opened by", a chat line or a home folder beside it, and a form that no ordinary word has. 39 lines were added to the half that may be read after the first rules: 17 of them still showed something then, 5 do now.
A gain meant: fewer texts of the unread half show something, no practice document newly showing, no more ordinary text covered.

| `evaluation.harder`, texts that still show something | Before | Now |
|---|---|---|
| lines, counts only (187) | 29 | 24 |
| documents, counts only (30) | 10 | 10 |
| lines, read while writing the rules (226) | 52 | 29 |
| ordinary lines with a find, counts only (81) | 10 | 10 |

Did not work: the word "password" followed directly by an ordinary word ("Password Reset", "password resets" are headings and forms; only "pw qwerty" and words that English does not know count there), and "handle" and "signal" as signs of a user name ("handle sulfuric acid").
Still open: a password that is not announced ("use guest_east and raincoat"), two words as a user name.
