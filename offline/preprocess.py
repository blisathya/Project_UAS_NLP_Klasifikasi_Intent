"""Preprocessing teks Bahasa Indonesia — sama dengan UTS."""
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

_STOPWORDS = set([
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada",
    "adalah", "atau", "juga", "akan", "sudah", "belum", "bisa", "ada", "tidak",
    "ya", "saya", "anda", "kamu", "kami", "kita", "mereka", "dia",
    "apa", "siapa", "dimana", "kapan", "bagaimana", "mengapa", "kenapa",
    "tolong", "mohon", "maaf", "halo", "permisi", "pak", "bu", "dong",
    "sekarang", "segera", "info", "cara", "gimana", "apakah"
])
_STOPWORDS |= set(StopWordRemoverFactory().get_stop_words())
_stemmer = StemmerFactory().create_stemmer()

def preprocess(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|@\w+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in _STOPWORDS and len(t) > 2]
    tokens = [_stemmer.stem(t) for t in tokens]
    return " ".join(tokens)
