"""Passwords that are ordinary words, and user names without an @. All examples are invented."""

import pytest

from hush_engine.detectors.secrets_and_handles import secrets_and_handles


def hidden(text):
    return {text[m.start:m.end] for m in secrets_and_handles(text, [])}


@pytest.mark.parametrize("text, value", [
    ("the password is blossom", "blossom"), ("The password for the booking page is welcome. The booking", "welcome"), ("pw: teapot", "teapot"), ("pwd qwerty until Monday", "qwerty"),
    ("use my account, pw green lamp nine", "green lamp nine"), ("login mholt pass Gr4vel&Co", "Gr4vel&Co"), ("admin / sesame", "sesame"), ("key safe code changed to 5531, do not share", "5531"),
    ("WIFI\nKey  purple meadow\nDoor  4092#", "purple meadow"), ("Door code 4092#", "4092#"),
    ("find us under oldkilnworks on Etsy", "oldkilnworks"), ("Telegram - mira_v_k - evenings", "mira_v_k"), ("skype live:mira.voss12 or phone", "live:mira.voss12"),
    ("LinkedIn: in/mira-vosselt-72b", "mira-vosselt-72b"), ("Ticket opened by mvosselt on Monday", "mvosselt"), ("Steam name DuskHeron", "DuskHeron"),
    ("Our guest password this month is lantern", "lantern"), ("type starlight when it asks for the password", "starlight"), ("the password? it's teapot", "teapot"), ("U: mira.v P: autumnleaf", "autumnleaf"),
    ("comment by petalfox: lovely", "petalfox"), ("Followers: old_grey_cat, me", "old_grey_cat"), ("she blocked moss.and.fern on insta", "moss.and.fern"), ("signed in as mvosselt", "mvosselt"),
    ("[10:44] petalfoxen: hi", "petalfoxen"), ("<mira_v> brb", "mira_v"), ("/home/mvosselt/reports", "mvosselt"), ("C:\\Users\\mvosselt\\Desktop", "mvosselt"), ("~mvosselt/notes.txt", "mvosselt"),
])
def test_found(text, value):
    assert value in hidden(text)


@pytest.mark.parametrize("text", [
    "The password is required.", "password is incorrect, try again", "Password is case sensitive.", "The password is stored in a vault.", "the wifi pw is on the fridge", "Your password is expired.",
    "pw: see the sticky note", "password policy", "Password reset link sent.", "Password manager", "The password for the page is kept by the clerk.", "pass it on", "please pass the salt", "a boarding pass is needed",
    "read / write", "and / or", "user / group", "his / hers", "Door 12 is open", "gate 2031", "Code: 404", "The alarm is loud",
    "Posted by admin 2 hrs ago", "find us under Services on the menu", "follow us on Instagram", "Facebook - Twitter - Instagram", "approved by management", "created by default",
    "**Password Reset**", "For password resets, write to us", "This password is case-sensitive and must be entered", "Always handle sulfuric acid in a hood", "no signal abnormality", "User birthdates: none",
    "What is the password?", "pin it to the wall", "use the app when you log in", "signed in as guest", "[10:44] system: restart done", "/home/shared/reports", "C:\\Users\\Public\\Desktop", "comment by phone",
    "set max_size and min_size in the file", "follow the steps in readme.txt on Discord", "Login failed", "user account", "Discord: down for maintenance", "IG posts go out at noon", "opened by mistake", "sent by e-mail", "moved by follow-up",
])
def test_ordinary_text_stays(text):
    assert hidden(text) == set()


@pytest.mark.parametrize("text", [
    "The safe 1200 dpi setting prints faster than the gate 4410 sensor.", "Alarm 2400 models were recalled in spring.", "Use github actions or gitlab runners for the build.",
    "snake_case names are used on github, not camelCase.",
])
def test_numbers_and_words_that_only_look_like_it(text):
    assert not hidden(text)
