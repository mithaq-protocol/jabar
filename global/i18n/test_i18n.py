import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from i18n import detect_locale, t, direction, pack, SUPPORTED

def test_packs_same_keys():
    keysets = []
    for c in SUPPORTED:
        d = json.loads((pathlib.Path(__file__).parent / f"{c}.json").read_text(encoding="utf-8"))
        keysets.append(set(d["strings"])); assert all(d["strings"].values())
    assert len(set(map(frozenset, keysets))) == 1 and len(keysets[0]) >= 40

def test_detect():
    assert detect_locale(query_lang="fr-CA") == "fr"
    assert detect_locale(cookie="es") == "es"
    assert detect_locale(accept_language="de;q=1,fr;q=0.9,en;q=0.8") == "fr"
    assert detect_locale(accept_language="en-US,en;q=0.9") == "en"
    assert detect_locale() == "ar"
    assert detect_locale(query_lang="xx", accept_language="es-ES") == "es"

def test_dir_and_t():
    assert direction("ar") == "rtl" and direction("en") == "ltr" and direction("fr") == "ltr"
    assert t("ar", "ask") == "اسأل" and t("en", "ask") == "Ask"
    assert t("fr", "missing_key_xyz") == "missing_key_xyz"
    assert pack("es")["dir"] == "ltr" and pack("ar")["locale"] == "ar"

if __name__ == "__main__":
    test_packs_same_keys(); test_detect(); test_dir_and_t(); print("i18n OK")
