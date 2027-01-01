"""Every cell of every sheet counts, wherever the private value sits."""

import csv
import zipfile

import openpyxl
import pytest
from openpyxl.comments import Comment

from hush_engine import spreadsheet
from hush_engine.detectors import PIIDetector


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def everything_in(path):
    with zipfile.ZipFile(path) as z:
        return "\n".join(z.read(n).decode("utf-8", "replace") for n in z.namelist())


def test_one_email_in_a_thousand_rows(tmp_path, detector):
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["note"])
    for i in range(1000):
        sheet.append([f"checked row {i}"])
    sheet["A500"] = "email jane.doe@example.com"
    book.save(tmp_path / "in.xlsx")
    result = spreadsheet.scrub(tmp_path / "in.xlsx", tmp_path / "out.xlsx", detector)
    out = openpyxl.load_workbook(tmp_path / "out.xlsx").active
    assert "jane.doe" not in everything_in(tmp_path / "out.xlsx")
    assert result["cells_changed"] == 1
    assert out["A499"].value == "checked row 497"


def test_hidden_sheet_comments_links_formulas_and_author(tmp_path, detector):
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["item", "status"])
    sheet.append(["Desk", "sold"])
    sheet["A2"].comment = Comment("Ask maria.lopez@example.com", "Maria Lopez")
    sheet["B2"].hyperlink = "mailto:maria.lopez@example.com"
    sheet["B3"] = '="maria.lopez"&"@example.com"'
    hidden = book.create_sheet("old data")
    hidden.sheet_state = "hidden"
    hidden.append(["email"])
    hidden.append(["maria.lopez@example.com"])
    book.properties.creator = "Maria Lopez"
    book.save(tmp_path / "in.xlsx")
    result = spreadsheet.scrub(tmp_path / "in.xlsx", tmp_path / "out.xlsx", detector)
    assert "maria" not in everything_in(tmp_path / "out.xlsx").lower()
    out = openpyxl.load_workbook(tmp_path / "out.xlsx")
    assert out.sheetnames == ["Sheet", "old data"] and out["old data"].sheet_state == "hidden"
    assert out.active["A2"].value == "Desk"
    assert "1 formulas" in result["warnings"][0]


SSNS = ["482-91-4821", "219-09-9999", "457-55-5462", "078-05-1120", "536-22-8145", "401-33-7610", "612-48-0931", "355-70-2218"]


@pytest.mark.parametrize("heading", ["SSN", "ssn", "ID", "Tax number"])
def test_plain_ssn_column(tmp_path, detector, heading):
    with open(tmp_path / "in.csv", "w", newline="") as f:
        csv.writer(f).writerows([[heading, "amount"], *[[s, 100 + i] for i, s in enumerate(SSNS)]])
    spreadsheet.scrub(tmp_path / "in.csv", tmp_path / "out.csv", detector)
    rows = list(csv.reader(open(tmp_path / "out.csv")))
    assert rows[0] == [heading, "amount"]
    assert not {r[0] for r in rows} & set(SSNS)
    assert [r[1] for r in rows[1:]] == [str(100 + i) for i in range(len(SSNS))]


def test_file_without_a_heading_row(tmp_path, detector):
    (tmp_path / "in.csv").write_text("maria.lopez@example.com;12\njohn.smith@example.com;14\n")
    spreadsheet.scrub(tmp_path / "in.csv", tmp_path / "out.csv", detector)
    text = (tmp_path / "out.csv").read_text()
    assert "@" not in text and ";12" in text


def test_leading_zeros_and_dates_survive(tmp_path, detector):
    (tmp_path / "in.csv").write_text("code,qty\n00123,1\n00456,2\n")
    spreadsheet.scrub(tmp_path / "in.csv", tmp_path / "out.csv", detector)
    assert (tmp_path / "out.csv").read_text().split() == ["code,qty", "00123,1", "00456,2"]


def test_names_are_found_by_heading(tmp_path, detector):
    (tmp_path / "in.csv").write_text("lastName,dept\nSmith,Sales\nXqzwt,Sales\n")
    spreadsheet.scrub(tmp_path / "in.csv", tmp_path / "out.csv", detector)
    text = (tmp_path / "out.csv").read_text()
    assert "Smith" not in text and "Xqzwt" not in text and "Sales" in text


def test_only_selected_detections_are_removed(tmp_path, detector):
    from hush_engine.ui.file_router import FileRouter
    (tmp_path / "in.csv").write_text("name,email\nMaria Lopez,maria.lopez@example.com\n")
    router = FileRouter()
    found = router.detect_pii_spreadsheet(str(tmp_path / "in.csv"))
    emails = [i for i, d in enumerate(found) if d["column"] == "email"]
    router.save_scrubbed_spreadsheet(str(tmp_path / "in.csv"), str(tmp_path / "out.csv"), found, emails, replacement="*****")
    assert (tmp_path / "out.csv").read_text().split("\n")[1].strip() == "Maria Lopez,*****"


def test_old_xls_says_what_to_do(tmp_path):
    with pytest.raises(ValueError, match="xlsx"):
        spreadsheet.read(tmp_path / "old.xls")


def test_first_names_without_a_helpful_heading(tmp_path, detector):
    (tmp_path / "in.csv").write_text("who,dept\nMaria,Sales\nJennifer,Marketing\nMichael,Finance\n")
    spreadsheet.scrub(tmp_path / "in.csv", tmp_path / "out.csv", detector)
    text = (tmp_path / "out.csv").read_text()
    assert not any(n in text for n in ("Maria", "Jennifer", "Michael"))
    assert all(d in text for d in ("Sales", "Marketing", "Finance"))


@pytest.mark.parametrize("rows, gone, stays", [
    ([["Linda Garcia", "Nurse"], ["Robert Chen", "Doctor"]], ["Linda", "Robert"], ["Nurse", "Doctor"]),       # no headings
    ([["Week", "Linda Garcia"], ["1", "on call"], ["2", "off"]], ["Linda"], ["Week", "on call", "off"]),      # names as headings
    ([["Account Manager", "Grace Period"], ["Robert Chen", "30"]], ["Robert"], ["Account Manager", "Grace Period"]),
])
def test_names_in_the_first_row(tmp_path, detector, rows, gone, stays):
    with open(tmp_path / "in.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    spreadsheet.scrub(tmp_path / "in.csv", tmp_path / "out.csv", detector)
    out = (tmp_path / "out.csv").read_text()
    assert not [x for x in gone if x in out] and all(x in out for x in stays)


def test_a_name_from_one_column_is_hidden_in_the_others(tmp_path, detector):
    path = tmp_path / "files.csv"
    path.write_text("first name,last name,file\nLunara,Vossk,Vossk_1040.pdf\nPeter,Keohane,rates.pdf\nIvo,Marrick,terms.pdf\nJana,Oldrey,prices.pdf\nAnna,Tilling,scan-tilling-2.pdf\n")
    out = tmp_path / "out.csv"
    spreadsheet.scrub(path, out, detector)
    left = out.read_text()
    assert "Vossk" not in left and "tilling" not in left and "rates.pdf" in left
