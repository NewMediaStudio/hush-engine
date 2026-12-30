#!/usr/bin/env python3
"""Write hush_engine/data/popular_names/world_names.json from Faker's lists (MIT licence).

The popular-name lists cover few countries: 3 of 170 Yoruba first names, 11 of
1,497 Turkish. US and UK lists are left out on purpose, because the
golden-synthetic test set was made with them.

    python tools/world_names.py      # needs faker and /usr/share/dict/words
"""
import importlib
import json
import re
from pathlib import Path

import faker

LOCALES = """az_AZ cs_CZ da_DK de_AT de_CH de_DE en_IN en_KE en_NG en_PK es_AR es_CL es_CO es_ES es_MX et_EE fi_FI fr_BE fr_CA
fr_CH fr_DZ fr_FR fr_QC ga_IE ha_NG hr_HR hu_HU id_ID ig_NG is_IS it_IT lt_LT lv_LV nl_BE nl_NL no_NO pl_PL pt_BR pt_PT
ro_RO sk_SK sl_SI sv_SE sw tr_TR tw_GH vi_VN yo_NG zu_ZA""".split()
OUT = Path(__file__).parent.parent / "hush_engine/data/popular_names/world_names.json"


def main():
    words = {w for w in Path("/usr/share/dict/words").read_text().split() if w.islower()}
    found = {"first": set(), "last": set()}
    for locale in LOCALES:
        provider = importlib.import_module(f"faker.providers.person.{locale}").Provider
        for kind, names in found.items():
            for attribute in dir(provider):
                value = getattr(provider, attribute)
                if re.fullmatch(rf"{kind}_names(_\w+)?", attribute) and not isinstance(value, property):
                    names.update(str(n) for n in value)
    # One capitalised word in Latin letters, and no everyday English word
    keep = {k: sorted(n.lower() for n in names if re.fullmatch(r"[A-ZÀ-ÖØ-ÞĀ-Ž][a-zß-öø-ÿā-ž'’]{2,}(?:-[A-ZÀ-Ž][a-zß-öø-ÿā-ž]+)?", n)
                      and n.lower() not in words) for k, names in found.items()}
    OUT.write_text(json.dumps({"source": f"Faker {faker.VERSION}, MIT licence", **{k: sorted(set(v)) for k, v in keep.items()}},
                              ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print({k: len(v) for k, v in keep.items()}, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
