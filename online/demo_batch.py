"""Jalankan beberapa input contoh (termasuk kasus sulit & kosong) dan catat log."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from online.predict import run_once

cases = [
    "Kapan jadwal UAS semester ini keluar?",
    "Gimana cara isi KRS online?",
    "Nilai praktikum saya belum muncul di SIAKAD",
    "Syarat beasiswa KIP apa saja?",
    "Siapa dosen pengampu Sistem Operasi?",
    "Cara ajukan cuti akademik bagaimana?",
    "Ada info workshop AI tidak?",
    "",  # kosong
    "???",  # terlalu pendek / simbol
    "Apakah jadwal dosen pembimbing skripsi minggu ini kosong dan nilai UTS sudah diumumkan?",  # ambigu / multi-intent
    "How to fill KRS?",  # bahasa asing
    "Mau tanya soal parkir motor di kampus",  # out-of-domain
]

print("=== Batch Demo ===")
for t in cases:
    r = run_once(t)
    shown = t if t else "(kosong)"
    if r["ok"]:
        print(f"IN : {shown}")
        print(f"OUT: {r['intent']} | {r['response_time_ms']} ms")
        print(f"ANS: {r['answer'][:80]}...")
    else:
        print(f"IN : {shown}")
        print(f"ERR: {r['error']}")
    print("-" * 50)
print("Log tersimpan di logs/log_demo.csv")
