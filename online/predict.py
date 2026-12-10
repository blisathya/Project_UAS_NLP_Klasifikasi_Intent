"""Pipeline online: muat model → validasi input → preprocess → prediksi → log + umpan balik."""
import os, sys, json, time, csv
from datetime import datetime

# pastikan path project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import joblib
from offline.preprocess import preprocess

MODEL_DIR = os.path.join(ROOT, "models")
LOG_PATH = os.path.join(ROOT, "logs", "log_demo.csv")

# Template jawaban sederhana per intent
ANSWER_TEMPLATES = {
    "tanya_jadwal": "Informasi jadwal kuliah/ujian dapat dilihat di portal SIAKAD atau papan pengumuman fakultas. Silakan cek menu Jadwal pada akun mahasiswa Anda.",
    "tanya_nilai": "Nilai UTS/UAS dan KHS dapat dicek melalui portal SIAKAD. Jika nilai belum muncul, hubungi dosen pengampu atau staf akademik.",
    "tanya_krs": "Pengisian dan perubahan KRS dilakukan melalui portal mahasiswa pada periode yang ditentukan. Pastikan disetujui dosen wali.",
    "tanya_beasiswa": "Informasi beasiswa (syarat, jadwal, dokumen) diumumkan melalui website fakultas dan akun resmi. Periksa pengumuman terkini.",
    "tanya_dosen": "Data dosen pengampu dan jadwal konsultasi tersedia di portal atau hubungi staf prodi. Gunakan email resmi kampus untuk komunikasi.",
    "tanya_administrasi": "Layanan administrasi (cuti, surat keterangan, UKT, legalisir) dilayani di bagian akademik fakultas / portal layanan mahasiswa.",
    "lainnya": "Pertanyaan Anda telah diterima. Untuk informasi umum fakultas, silakan hubungi staf akademik atau kunjungi website resmi FST.",
}

def load_components():
    model = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))
    vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    with open(os.path.join(MODEL_DIR, "label_map.json"), encoding="utf-8") as f:
        label_map = json.load(f)
    return model, vectorizer, label_map

def validate_input(text: str):
    if text is None:
        return False, "Input kosong (None)."
    text = text.strip()
    if len(text) == 0:
        return False, "Input kosong. Silakan ketik pertanyaan Anda."
    if len(text) < 3:
        return False, "Input terlalu pendek. Tuliskan pertanyaan yang lebih lengkap."
    if len(text) > 500:
        return False, "Input terlalu panjang (maks. 500 karakter)."
    return True, text

def predict_intent(text: str, model, vectorizer, label_map):
    cleaned = preprocess(text)
    if not cleaned.strip():
        return None, cleaned, "Setelah preprocessing teks menjadi kosong (hanya stopword/simbol)."
    X = vectorizer.transform([cleaned])
    pred_id = int(model.predict(X)[0])
    intent = label_map["id_to_label"][str(pred_id)]
    # skor decision function jika ada
    confidence = None
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)[0]
        # untuk multi-class, ambil margin relatif
        confidence = float(scores[pred_id]) if scores.ndim == 0 else float(scores[pred_id])
    return intent, cleaned, confidence

def append_log(row: dict):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "timestamp", "input_text", "teks_bersih", "intent", "confidence",
            "response_time_ms", "valid", "error_msg", "user_feedback", "corrected_intent"
        ])
        if write_header:
            w.writeheader()
        w.writerow(row)

def run_once(text: str, feedback: str = "", corrected: str = ""):
    model, vectorizer, label_map = load_components()
    t0 = time.time()
    ok, msg_or_text = validate_input(text)
    if not ok:
        elapsed = int((time.time() - t0) * 1000)
        append_log({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "input_text": text or "",
            "teks_bersih": "",
            "intent": "",
            "confidence": "",
            "response_time_ms": elapsed,
            "valid": False,
            "error_msg": msg_or_text,
            "user_feedback": feedback,
            "corrected_intent": corrected,
        })
        return {"ok": False, "error": msg_or_text, "response_time_ms": elapsed}

    intent, cleaned, conf = predict_intent(msg_or_text, model, vectorizer, label_map)
    elapsed = int((time.time() - t0) * 1000)
    if intent is None:
        append_log({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "input_text": msg_or_text,
            "teks_bersih": cleaned,
            "intent": "",
            "confidence": "",
            "response_time_ms": elapsed,
            "valid": False,
            "error_msg": cleaned,  # pesan dari predict
            "user_feedback": feedback,
            "corrected_intent": corrected,
        })
        return {"ok": False, "error": cleaned, "response_time_ms": elapsed}

    answer = ANSWER_TEMPLATES.get(intent, ANSWER_TEMPLATES["lainnya"])
    append_log({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "input_text": msg_or_text,
        "teks_bersih": cleaned,
        "intent": intent,
        "confidence": conf if conf is not None else "",
        "response_time_ms": elapsed,
        "valid": True,
        "error_msg": "",
        "user_feedback": feedback,
        "corrected_intent": corrected,
    })
    return {
        "ok": True,
        "intent": intent,
        "teks_bersih": cleaned,
        "confidence": conf,
        "answer": answer,
        "response_time_ms": elapsed,
    }

if __name__ == "__main__":
    print("=== Demo Klasifikasi Intent FST (ketik 'quit' untuk keluar) ===")
    model, vectorizer, label_map = load_components()
    print("Model dimuat. Intent tersedia:", label_map["labels_ordered"])
    while True:
        try:
            text = input("\nPertanyaan mahasiswa: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSelesai.")
            break
        if text.lower() in ("quit", "exit", "q"):
            break
        result = run_once(text)
        if not result["ok"]:
            print("[ERROR]", result["error"])
        else:
            print(f"Intent     : {result['intent']}")
            print(f"Teks bersih: {result['teks_bersih']}")
            print(f"Jawaban    : {result['answer']}")
            print(f"Waktu      : {result['response_time_ms']} ms")
            fb = input("Umpan balik (benar/salah + intent benar jika salah, Enter=lewati): ").strip()
            if fb:
                # update last log row roughly by re-appending with feedback
                parts = fb.split()
                corrected = ""
                if len(parts) >= 2 and parts[0].lower() in ("salah", "wrong", "no"):
                    corrected = parts[-1]
                run_once(text, feedback=fb, corrected=corrected)
                print("Umpan balik dicatat.")
