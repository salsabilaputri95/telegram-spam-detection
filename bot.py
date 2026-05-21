import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters

from spam_detector import SpamDetector


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MODEL_PATH = Path(os.getenv("SPAM_MODEL_PATH", BASE_DIR / "model"))
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Kirim pesan teks apa pun, lalu saya akan menampilkan persen spam dan bukan spam."
    )


async def detect_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    text = update.message.text.strip()
    if not text:
        await update.message.reply_text("Kirim pesan teks yang tidak kosong.")
        return

    detector = context.application.bot_data["detector"]
    status_message = await update.message.reply_text("Sedang memproses pesan...")
    result = await asyncio.to_thread(detector.predict, text)
    await status_message.edit_text(
        "Hasil deteksi:\n"
        f"Spam: {result['spam_percent']:.2f}%\n"
        f"Bukan spam: {result['ham_percent']:.2f}%\n"
        f"Prediksi: {result['label']}"
    )


def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN belum diisi.")

    detector = SpamDetector(MODEL_PATH)
    app = Application.builder().token(BOT_TOKEN).build()
    app.bot_data["detector"] = detector

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, detect_message))

    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()