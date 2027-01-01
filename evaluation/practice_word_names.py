"""Names that are also words, and the same words as words. All invented.

    python -m evaluation.practice_word_names [--show]

`names_that_are_words.py` has the names in fifty fixed texts. This set uses other wordings, and asks the
opposite question as well: in "Mark the box", "May 2026" or "Price: 20" the word has to stay readable.
"""

import argparse

# [[...]] is a person
NAMES = r"""Could you ask [[Hazel]] whether the van is free on Tuesday?
I had lunch with [[Clay]] and we went over the numbers.
[[Heather]] said the delivery would be late.
Later that day [[Reed]] wrote back with two corrections.
We met [[Skip]] at the station and drove on together.
Notes from the call: [[Ginger]] wants a second quote, [[Dale]] does not.
Mrs. [[Winter]] asked for a window seat.
Mr [[Bean]] has the keys to the cellar.
Ms. [[Sharp]] and Mr. [[Flood]] agreed on the new date.
I spoke to Dr. [[Savage]] about the results.
Professor [[Stark]] gave the opening talk.
Dear [[Patience]],\nyour parcel is at the front desk.
Hello [[Cliff]]!\nThe room is booked.
Good morning [[Sky]],\nplease find the plan below.
Hey [[Bill]], did the plumber come?
Thanks [[Iris]], that helps a lot.
Let me know if that works.\n\nCheers,\n[[Brook]]
I will be back on Monday.\n\nKind regards\n[[Faith]] [[Waters]]
All the best,\n[[Rusty]]
The cake was lovely! - [[Poppy]]
Signed,\n[[Frost]]
Prepared by: [[Amber]] [[Steel]]\nVersion: 3
Emergency contact: [[Rose]]\nRelation: aunt
Reviewed by: [[Young]]\nResult: passed
Assignee: [[Chase]]\nPriority: low
- Owner: [[Dawn]]\n- Due: Friday
Surname: [[Banks]]\nSeat: 14
First name: [[Precious]]\nAge group: adult
Patient: [[Grace]] [[Little]]\nWard: 3
**Supervisor:** [[Art]] [[Long]]\n**Site:** west gate
| Employee | Shift |\n|---|---|\n| [[Joy]] | early |\n| [[Miles]] | late |
| Guest | Room |\n|---|---|\n| [[Holly]] [[Day]] | 12 |\n| [[Mark]] [[Stone]] | 14 |
| First name | Surname | Team |\n|---|---|---|\n| [[Will]] | [[Cook]] | red |\n| [[June]] | [[Hill]] | blue |
| Task | Assigned to |\n|---|---|\n| Paint the fence | [[Basil]] |\n| Mow the lawn | [[Ivy]] |
| Name | Department | Extension |\n|---|---|---|\n| [[Olive]] [[Price]] | Payroll | 204 |\n| [[Rob]] [[Banks]] | Stores | 207 |
Name\tRole\n[[Pearl]] [[Fields]]\tcleaner\n[[Gene]] [[Wood]]\tporter
Guests:\n- [[Daisy]]\n- [[Frank]]\n- [[Lily]]
Who is coming:\n1. [[Hope]]\n2. [[Jack]]\n3. [[Autumn]]
Attendees:\n- [[Grant]] [[Wolf]]\n- [[Ruby]] [[Snow]] (by phone)
On leave this week:\n* [[Jade]]: until Friday\n* [[Hunter]]: until Wednesday
[09:15] [[Sandy]]: the printer is out of paper\n[09:17] [[Nick]]: on my way
[[Penny]]: can you open the door?\nme: two minutes
{"reviewer": "[[Melody]] [[Cross]]", "stars": 4}
{"first_name": "[[Angel]]", "last_name": "[[Power]]"}
created_by: [[Wade]] [[Marsh]]\nstate: closed
The roof was repaired by [[Glen]] [[Carpenter]] in two days.
[[Summer]] and her sister run the bakery.
We borrowed [[Dusty]]'s van for the move.
[[Jay]]'s birthday is next week.
Has [[Robin]] signed the lease yet?
Did [[Sunny]] call you back?
Can [[Art]] bring the ladder tomorrow?
According to [[Baker]], the lock was already broken.
The tenant, [[Violet]] [[Moss]], moved out in spring.
My brother [[Lance]] will pick you up.
[[Christian]] called twice about the invoice.
[[Crystal]] will send the photos tonight.
[[Earnest]] [[Parsons]] retired last year.
Thanks to [[Destiny]] the hall was full.
I asked [[Young]] to check the meter again.
[[Rich]] told us that the boat is for sale. We trust [[Rich]].
Ms. [[Large]] came first. Later [[Large]] left the room.
Please contact [[Rose]] (rose.field@example.com) about the keys. [[Rose]] has them.
[[Joy]] [[Bishop]] opened the meeting. After that [[Joy]] read the minutes and [[Bishop]] took notes.
Interviewed: [[Mason]] [[Rivers]], [[Ruby]] [[Lamb]]
SIGNED BY [[PEARL]] [[HAWK]] FOR THE COMMITTEE
To: [[Chance]] [[Porter]]\nSubject: keys
I am writing for my wife, [[April]] [[Showers]].
The winner is [[Star]] [[Jennings]] from our own street.
Call [[Hope]] before you leave, she has the code.
We hired [[Cooper]] last month.
Nurse [[Joy]] was on duty.""".split("\n")

# The marked words are no people and have to stay readable
WORDS = r"""[[Mark]] the box next to your answer.
[[Will]] you be at the office on Monday?
The report is due in [[May]] 2026.
[[May]] I open the window?
[[May]] contain nuts.
[[Young]] people pay half.
[[Price]]: 20 per box
[[Price]] per unit
[[Banks]] are closed on Sunday.
[[Bill]] the client at the end of the month.
[[Grant]] access to the folder before noon.
[[Hope]] this helps.
[[Hope]] you are well.
I [[Hope]] to hear from you soon.
[[Rose]] bushes need sun.
[[Long]] hours are paid extra.
[[Summer]] is the busiest season.
In [[Summer]] the pool is open until nine.
[[Winter]] tyres are stored in the cellar.
[[Autumn]] leaves block the drain.
[[Cook]] the rice for ten minutes.
[[Park]] your car behind the building.
[[Stone]] floors are cold.
[[Green]] paint, two cans
[[Brown]] sugar, one cup
[[Black]] ink only
[[White]] bread, sliced
[[Pepper]], [[Salt]] and [[Rice]] are on the shelf.
[[Ginger]], [[Basil]] and [[Sage]] grow in pots.
[[Patience]] is needed with the old printer.
[[Joy]] and sorrow are close.
[[Faith]] in the process is low.
[[Art]] supplies are in the cupboard.
[[Chase]] the supplier for an answer.
[[Sue]] for damages is the last step.
[[Frank]] words were spoken at the meeting.
[[Miles]] driven: 120
[[Chance]] of rain: 30%
[[Cash]] only
Customer: [[Cash]] sale
[[Major]] repairs need approval.
[[Justice]] takes time.
[[Sales]] went up by 4% last month.
[[Parts]] are ordered every week.
[[Service]] starts at ten.
[[Order]] status: open
[[Street]] parking is free after six.
[[Church]] halls can be rented.
[[House]] rules are on the wall.
[[Board]] meeting on the first floor
[[Case]] closed.
[[Law]] firms bill by the hour.
[[Post]] the letter before noon.
[[Page]] 3 of 9
[[Field]] trips need a form.
[[Lake]] levels are low this year.
[[River]] cruises start in [[April]].
[[June]] and [[July]] are quiet months.
Delivery: 4 [[June]] to 9 [[June]]
Since [[April]] the lift works again.
[[Dawn]] is at six.
[[Hunter]] green and [[Ruby]] red are sold out.
[[Crystal]] glasses go on the top shelf.
[[Holly]] and [[Ivy]] cover the wall.
[[Olive]] oil, one bottle
[[Amber]] light means wait.
| Item | [[Price]] |\n|---|---|\n| [[Rice]] | 2.00 |\n| [[Salt]] | 1.00 |
| Name | [[Price]] | Stock |\n|---|---|---|\n| [[Rose]] | 3.00 | 12 |\n| [[Lily]] | 4.00 | 9 |\n| [[Daisy]] | 1.00 | 40 |
| Colour | Cans |\n|---|---|\n| [[Gold]] | 3 |\n| [[Silver]] | 2 |\n| [[Green]] | 8 |
| Plant | Sun |\n|---|---|\n| [[Heather]] | full |\n| [[Fern]] | none |\n| [[Jasmine]] | half |
| Month | Visitors |\n|---|---|\n| [[May]] | 310 |\n| [[June]] | 290 |
## [[Summer]] [[Sales]]
## [[Price]] List
## [[Grace]] Period
## [[Art]] and Culture
**[[Mark]] Scheme**
**[[Law]] and [[Order]]**
**[[Young]] Adults**
**[[Service]] [[Order]]**
Shopping list:\n- [[Rice]]\n- [[Ginger]]\n- [[Pepper]]
To do:\n- [[Park]] the van\n- [[Bill]] the client\n- [[Mark]] the boxes
Colours in stock:\n- [[Ruby]]\n- [[Amber]]\n- [[Jade]]
[[Mark]]: 80 out of 100
[[Grade]]: B
Contact: [[Sales]]
From: [[April]]\nTo: [[June]]
Thanks,\n[[Sales]] and [[Service]]
Hello [[World]]!
The [[Price]] is fixed until the end of the year.
The [[Bishop]] moves along the diagonal.
The [[King]] stands next to the queen.
A field called [[Price]] is missing in the export.
The column [[Mark]] holds the score.
Choose [[Street]] as the type of address.
Press [[Home]], then [[Page]] Up.
The ship crossed [[Hope]] Bay at noon.
[[Hope]] [[Street]] is closed for repairs.
Turn left at [[Rose]] [[Hall]].
[[May]] [[Day]] is a holiday.
[[Grace]] period: ten days
[[Will]] the lift be fixed this week?
[[Will]] [[Price]] changes apply to old orders?
[[Rob]] a bank in the game and you lose a turn.
[[Jack]] up the car before you change the wheel.
[[Pat]] the surface dry.
[[Drew]] a line under it.
[[Guy]] ropes hold the tent.
[[Sunny]] spells in the afternoon.
[[Honor]] roll students get a badge.
[[Charity]] shops take old coats.
[[Harmony]] between teams is the goal.
[[Forest]] fires are common in [[August]].
[[Sterling]] rose against the euro.
[[Banks]] asked for more time.
[[Church]] said no to the plan.
[[Early]] birds get a discount.
[[Strong]] winds are expected.
[[Best]] regards,
[[Good]] work!
[[Light]] bulbs, 40 W
[[Wells]] were drilled in [[March]].
[[Key]] points
[[Wall]] clock, white
[[Fish]] and chips""".split("\n")


# Written after the rules, with other wordings and mostly other names. Look at the totals only
LATER_NAMES = r"""The gate was left open again, so [[Curt]] went out to close it.
Would [[Laurel]] like to join us for the tour?
My neighbour [[Clay]] has a spare pump.
The bakery belongs to [[Hazel]] [[Butcher]].
Your driver today is [[Bud]] [[Crane]].
Regards\n[[Olive]] [[Sparrow]]
[[Linden]] [[Shepherd]] has been with the firm for nine years.
Sir [[Basil]] [[Hawk]] opened the show.
We sat next to [[Faith]] at dinner.
This goes to [[Mercy]] in accounts.
[[Gene]] can't make it on Thursday.
Tenant: [[Forest]] [[Moore]]\nRent: paid
Doctor: [[Peach]]\nRoom: 7
Witness: [[Stone]]\nDate: open
Name of guest: [[Dahlia]] [[Waters]]
Booked by [[Woody]] [[Marsh]] on Friday.
| Player | Goals |\n|---|---|\n| [[Chip]] | 4 |\n| [[Crow]] | 2 |
| Teacher | Class |\n|---|---|\n| [[Autumn]] [[Lamb]] | 3b |\n| Mr. [[Goodman]] | 4a |
| Who | What |\n|---|---|\n| [[Jasmine]] | salad |\n| [[Buck]] | chairs |
Volunteers:\n- [[Melody]] [[Rice]]\n- [[Wren]]\n- [[Duke]] [[Meadows]]
Absent:\n- [[Piper]]\n- [[Sterling]]
Team:\n- [[Honor]] [[Blunt]], design\n- [[Ray]] [[Glass]], sales
12:30 - [[Coral]]: lunch is here
[[Poppy]]: did you lock up?\nMaria: yes I did
Hi [[Skye]] and [[Dot]],\nthe tickets came.
Dear Ms [[Pond]],\nthank you for your letter.
Dear [[Juniper]] [[Wise]],\nyour order is on its way.
I am so sorry for your loss, [[Rosemary]].
My daughter [[Fern]] starts school this year.
It was [[Lark]] who found the cat.
We gave the prize to [[Ruby]] [[Winters]].
Please give this to [[Cherry]].
From [[Jack]] [[Frost]] to all tenants
With love from [[Pearl]]
[[Bishop]], [[Rose]]: absent
{"assignee": "[[Jade]]", "done": false}
{"driver": {"name": "[[Rusty]] [[Nail]]"}}
approved_by=[[Brooks]]
[[Destiny]]'s contract ends in March.
Mr. and Mrs. [[Bridges]] live upstairs.
The [[Woods]] family moved in today.
[[Clementine]] broke her arm on the stairs.
[[Bill]] and [[Joy]] got married in the garden.
Ask for [[Penny]] at the counter.
I think [[Art]] is right about the roof.
[[Patience]], can you hear me?
Interview with [[Harper]] [[Steele]], head of the school
Happy birthday, [[Lily]]!
Photo: [[Grant]] [[Wood]]
Talk to [[Marigold]] first.""".split("\n")

LATER_WORDS = r"""[[Skip]] this step if the light is off.
[[Cliff]] walks are closed after rain.
[[Coral]] reefs are protected.
[[Jade]] plants need little water.
[[Peach]] jam, three jars
[[Bridges]] must be checked every two years.
[[Woods]] and fields surround the site.
[[Meadows]] are cut in [[August]].
[[Laurel]] hedges grow fast.
[[Melody]] and rhythm are taught first.
[[Mercy]] was not shown.
[[Destiny]] is a big word.
[[Will]] it rain tomorrow?
[[Will]] they accept cards?
[[May]] we come in?
The fair opens on 3 [[May]].
From [[June]] until [[August]] the shop is shut.
[[April]] 2025: new roof
[[Autumn]] term starts on Monday.
In late [[Spring]] we paint the fence.
[[Bill]] of materials
[[Bill]] to: see page 2
[[Mark]] as read
[[Mark]] all items as done.
[[Grant]] the user write access.
[[Chase]] up the open invoices.
[[Hope]] to see you there.
[[Hope]] it works.
[[Rich]] soil is best for beans.
[[Sharp]] tools go in the top drawer.
[[Short]] breaks are allowed.
[[Large]] orders ship free.
[[Little]] is known about the cause.
[[Good]] to know
[[Early]] access starts today.
[[Gold]] members get a discount.
[[Silver]] spoons, set of six
| [[Stone]] | Origin |\n|---|---|\n| [[Ruby]] | north |\n| [[Opal]] | south |
| Dish | [[Price]] |\n|---|---|\n| [[Salmon]] | 14 |\n| [[Bass]] | 16 |
| Animal | Count |\n|---|---|\n| [[Fox]] | 2 |\n| [[Crane]] | 5 |
Menu:\n- [[Lamb]]\n- [[Pike]]\n- [[Rice]]
Steps:\n- [[Drew]] the plan\n- [[Cook]] the soup
Trees:\n- [[Ash]]\n- [[Willow]]\n- [[Cedar]]
# [[House]] Rules
# [[Winter]] Service
# [[Young]] People
# [[Hope]] and Fear
**[[Faith]] Groups**
**[[Page]] Setup**
**[[Cash]] [[Flow]]**
[[Price]]: on request
[[Art]]: optional
[[Cook]]: 20 minutes
[[Street]]: see form
[[Day]] 3
[[Case]] 14 was closed.
[[Field]] 7 must not be empty.
[[Board]] members vote twice a year.
[[Law]] students may apply.
[[Church]] bells ring at noon.
[[King]] size bed
[[Major]] roads stay open.
[[Justice]] for all
[[Trinity]] has three parts.
[[Harvest]] is over.
[[Robin]] nests are easy to spot.
[[Daisy]] chains are easy to make.
[[Violet]] light harms the film.
[[Jet]] engines are loud.
[[Baker]]'s yeast, one pack
[[Fisher]] boats leave at dawn.
[[Potter]] wheels can be rented.
[[Miller]] moths eat wool.
Open the [[Park]] gate.
See [[Table]] 2 and [[Page]] 9.
Go to Settings, then [[Bill]] History.
Select [[Service]] and press Enter.
The [[Banks]] of the river are steep.
The [[Young]] and the old sat together.""".split("\n")


def _parse(line):
    text, spans, rest = "", [], line.replace("\\n", "\n").replace("\\t", "\t")
    while "[[" in rest:
        before, rest = rest.split("[[", 1)
        word, rest = rest.split("]]", 1)
        text += before
        spans.append((len(text), len(text) + len(word)))
        text += word
    return text + rest, spans


AROUND = "The note below was left on the table in the small office. Nobody has answered it yet.\n\n"


def main():
    ap = argparse.ArgumentParser(prog="python -m evaluation.practice_word_names")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--later", action="store_true", help="the second set: totals only")
    args = ap.parse_args()
    from hush_engine.detectors import PIIDetector
    detector = PIIDetector()
    names, words = (LATER_NAMES, LATER_WORDS) if args.later else (NAMES, WORDS)
    for title, lines, wanted in (("Names hidden", names, True), ("Words readable", words, False)):
        right = total = 0
        for line in lines:
            text, spans = _parse(line)
            text = AROUND + text
            hidden = {i for e in detector.analyze_text(text) if wanted or e.entity_type == "PERSON" for i in range(e.start, e.end)}
            for a, b in spans:
                a, b = a + len(AROUND), b + len(AROUND)
                fine = all(i in hidden for i in range(a, b)) if wanted else not any(i in hidden for i in range(a, b))
                right, total = right + fine, total + 1
                if args.show and not args.later and not fine:
                    print(f"  {title}: {text[len(AROUND):a]!r} [[{text[a:b]}]] {text[b:b + 30]!r}")
        print(f"{title}: {right} of {total}, {right / total:.1%}")


if __name__ == "__main__":
    main()
