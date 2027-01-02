# Two trials, written down before they were run (1 January 2027)

Both use the practice documents (Nemotron-PII and Gretel) and count what shows with `evaluation/label_check.py`, by all labels and without the doubtful ones.
The set "practice" is for choosing, "out3k" for the result. Misses of both were read before, so neither is an outside test.

1. A doubt for the whole document: "something may still be readable here". From what the small nets think of the words that stay readable.
   Three ways to add up the doubts are compared on "practice", and the best one is run once on "out3k".
   A gain: with 5% of all documents flagged, at least half of those that still show a value beyond doubt are among them, and more than by length alone.
2. Limits by conformal risk control (Angelopoulos et al., arXiv 2208.02814): one number moves all limits of the nets, and the smallest move is taken for which
   (documents showing + 1) / (documents + 1) stays at or under the promise. Chosen on one half of the documents and counted on the other, 200 times.
   A gain: a move for which fewer documents show something on the other set, with no more false alarms or ordinary text covered than today.
   That the promise holds is worth a note, but is no gain by itself.

First results on "practice": trial 1 finds 1 to 3 of 35 documents at 5% flagged, far from half. Second and last try, same measure for a gain:
only the six kinds that the nets may hide count as a doubt (no firms, dates or contact details, which often stay readable on purpose).
