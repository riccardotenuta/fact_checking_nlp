"""Build the Italian query conditions (run once; the results are already in data/).

Step 1  python scripts/translate_claims.py mt
        Machine-translates the 300 test claims EN -> IT (opus-mt-en-it) and writes
        data/claims_to_post_edit.xlsx. A native speaker then edits the column "it", rates the raw
        translation in "adequacy" (1-3) and saves the file as data/claims_post_edited.xlsx.

Step 2  python scripts/translate_claims.py back
        Translates the post-edited claims back IT -> EN (opus-mt-it-en) and writes the four
        conditions to data/claims_all_conditions.xlsx.
"""

import sys

import pandas as pd

from factcheck import get_device
from factcheck.data import load_scifact
from factcheck.translation import Translator


def machine_translate(out_path: str = "data/claims_to_post_edit.xlsx") -> None:
    data = load_scifact()
    ids = data.test_ids
    english = [data.queries[q] for q in ids]
    italian = Translator("Helsinki-NLP/opus-mt-en-it", device=get_device()).translate(english)
    pd.DataFrame({"id": ids, "en": english, "it_mt": italian, "it": italian,
                  "adequacy": "", "edited": "", "note": ""}).to_excel(out_path, index=False)
    print("written", out_path)


def back_translate(in_path: str = "data/claims_post_edited.xlsx",
                   out_path: str = "data/claims_all_conditions.xlsx") -> None:
    post = pd.read_excel(in_path, dtype={"id": str})
    back = Translator("Helsinki-NLP/opus-mt-it-en", device=get_device()).translate(list(post["it"]))
    pd.DataFrame({"id": post["id"], "EN": post["en"], "IT-MT": post["it_mt"], "IT": post["it"],
                  "IT2EN": back}).to_excel(out_path, index=False)
    print("written", out_path)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "mt":
        machine_translate()
    elif step == "back":
        back_translate()
    else:
        print(__doc__)
