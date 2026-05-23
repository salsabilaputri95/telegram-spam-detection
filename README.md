# Telegram Spam Detector

Bot Telegram ini menerima pesan teks lalu menampilkan persentase spam dan bukan spam.

## Catatan model

Model di folder `model` dibaca sebagai model klasifikasi teks berbasis Transformers.
Secara default bot menganggap label `0` sebagai bukan spam dan label sisanya sebagai spam.
Jika mapping label model Anda berbeda, atur `SPAM_CLASS_IDS` dan `HAM_CLASS_IDS` di file `.env`.

## Cara pakai

1. Salin `.env.example` menjadi `.env`.
2. Isi `TELEGRAM_BOT_TOKEN` dengan token bot Telegram Anda.
3. Letakkan folder model hasil training Anda di `model/`.
4. Buat virtual environment dan aktifkan:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

5. Install dependency dan jalankan:

```bash
pip install -r requirements.txt
python bot.py
```

## Format model

Model yang dipakai di sini adalah model yang bisa dimuat dengan `AutoTokenizer` dan `AutoModelForSequenceClassification`.
Jika label spam/bukan spam pada model Anda tidak mengikuti split default, ubah `SPAM_CLASS_IDS` dan `HAM_CLASS_IDS`.

## Respons bot

Bot akan membalas pesan dengan:

- Spam dalam persen
- Bukan spam dalam persen
- Label prediksi akhir
