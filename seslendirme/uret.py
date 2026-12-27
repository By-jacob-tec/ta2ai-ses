# metinler.json içindeki cümleleri seslendirir, konuşma tanımayla denetler, en temizini saklar.
# Yalnızca okunuşu değişen ya da sesi olmayan cümleler yeniden üretilir (liste.json).
import difflib, glob, hashlib, json, os, re, subprocess, sys, time, torch, torchaudio
from num2words import num2words
from faster_whisper import WhisperModel
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
parca, toplam = int(sys.argv[1]), int(sys.argv[2])
M = json.load(open("seslendirme/metinler.json", encoding="utf-8"))
L = json.load(open("sesler/liste.json", encoding="utf-8")) if os.path.exists("sesler/liste.json") else {}
iz = lambda v: hashlib.sha1(v["okunan"].encode()).hexdigest()[:8]
isler = [k for k, v in M.items() if L.get(k, {}).get("iz") != iz(v)][parca::toplam]
os.makedirs("cikti", exist_ok=True)
def sade(s):
    s = re.sub(r"(\d)[.](\d{3})", r"\1\2", s)
    s = re.sub(r"\d+", lambda m: " " + num2words(int(m[0]), lang="tr") + " ", s)
    s = s.replace("I", "ı").replace("İ", "i").lower().replace("â", "a")
    return re.sub(r"[^a-zçğıöşü]", "", s)
rapor = {}
if isler:
    tts = ChatterboxMultilingualTTS.from_pretrained(device="cpu", t3_model="v3")
    kulak = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
for k in isler:
    hedef, denemeler, kisa = sade(M[k]["okunan"]), [], k.startswith('harf-')  # tek kelimeler daha çok denenir
    for tohum in (7, 21, 42, 3, 11, 64) if kisa else (7, 21, 42):
        torch.manual_seed(tohum); t = time.time()
        w = tts.generate(M[k]["okunan"], language_id="tr").cpu()
        yol = f"/tmp/{k}-{tohum}.wav"; torchaudio.save(yol, w, tts.sr)
        duyulan = " ".join(s.text.strip() for s in kulak.transcribe(yol, language="tr", beam_size=5)[0])
        d = sade(duyulan)
        puan = difflib.SequenceMatcher(None, hedef, d, autojunk=False).ratio()
        son = difflib.SequenceMatcher(None, hedef[-14:], d[-14:], autojunk=False).ratio()
        if kisa and w.shape[-1] / tts.sr > 1.9: puan -= .2  # kelimeden uzun ses fazladan konuşmadır
        denemeler.append(dict(puan=round(puan, 3), son=round(son, 3), tohum=tohum, sure=round(w.shape[-1] / tts.sr, 1), duyulan=duyulan))
        print(k, denemeler[-1], round(time.time() - t), "sn", flush=True)
        if puan > .96 and son > .9: break
    iyi = max(denemeler, key=lambda x: x["puan"] + x["son"] / 2)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"/tmp/{k}-{iyi['tohum']}.wav", "-af",
        ("silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,apad=pad_dur=0.08,dynaudnorm=p=0.7:m=6" if kisa else "loudnorm=I=-16:TP=-1.5,apad=pad_dur=0.3"), "-ar", "44100", "-ac", "1", "-b:a", "80k", f"cikti/{k}.mp3"], check=True)
    rapor[k] = dict(iz=iz(M[k]), **iyi, deneme=len(denemeler))
    json.dump(rapor, open(f"cikti/liste-{parca}.json", "w"), ensure_ascii=False, indent=1)
