# جبّار على Termux (هاتفك)
1) ثبّت Termux من F-Droid (ليس Play).
2) افتح Termux والصق:
pkg update -y && pkg install -y python unzip
termux-setup-storage
3) نزّل jabar.zip من المحادثة إلى التنزيلات، ثم:
cd ~/storage/downloads && unzip -o jabar.zip -d jabar && cd jabar
4) جرّب:
python3 -m jabar.cli components
python3 -m jabar.cli route "اكتب كود بايثون"
python3 -m jabar.cli ask "ما هي عاصمة ليبيا؟"
5) واجهة ويب على هاتفك:
python3 -m jabar.cli serve
ثم افتح المتصفح: http://127.0.0.1:8090
ملحوظة: بلا نموذج محلي يعمل بوضع تجريبي صريح للأدوات والتوجيه. لذكاء حقيقي على الهاتف: نماذج صغيرة عبر llama.cpp، أو وصّله بسيرفر Ollama لاحقاً.
