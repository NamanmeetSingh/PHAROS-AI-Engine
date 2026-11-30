"""Writes the Colab notebooks (GPU runtime) next to this file:  python make_notebooks.py
Uploads asked for:  pharos-engine.zip  (python ../tools/make_bundle.py --with-model)   Recordings.zip  (python ../tools/make_bundle.py --recordings)
All three notebooks start with the same setup cell; the CUDA and ffmpeg fixes in it are the ones that were needed on a stock Colab T4."""
import json, os

here = os.path.dirname(os.path.abspath(__file__))
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def save(name, cells):
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(os.path.join(here, name), "w", encoding="utf-8"), indent=1)


SETUP = code("""
# 1) Runtime > Change runtime type > T4 GPU first. Run this cell; upload pharos-engine.zip when asked.
!nvidia-smi -L
!pip -q install faster-whisper huggingface_hub soundfile nvidia-cublas-cu12 nvidia-cudnn-cu12
import os, zipfile
import nvidia.cublas, nvidia.cudnn            # faster-whisper (CTranslate2) needs these on LD_LIBRARY_PATH on a stock Colab
os.environ['LD_LIBRARY_PATH'] = ':'.join([os.path.join(list(m.__path__)[0], 'lib') for m in (nvidia.cublas, nvidia.cudnn)] + [os.environ.get('LD_LIBRARY_PATH', '')])
if not os.path.isdir('pharos-engine'):
    from google.colab import files
    up = files.upload()                      # pharos-engine.zip
    zipfile.ZipFile(next(iter(up))).extractall('.')
""")

FFMPEG = code("""
# Static ffmpeg WITH the AMR encoders (Colab's apt ffmpeg can only decode AMR). Needed only for the phone-codec simulation.
!wget -q https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz
!tar -xf ffmpeg-release-amd64-static.tar.xz
!cp ffmpeg-*-static/ffmpeg /usr/bin/ffmpeg && cp ffmpeg-*-static/ffprobe /usr/bin/ffprobe
!ffmpeg -hide_banner -encoders 2>/dev/null | grep -E "amr|gsm|opus"
""")

INDIC = code("""
# AI4Bharat IndicConformer is a GATED model: open https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual once and accept the terms,
# then create a read token at https://huggingface.co/settings/tokens and paste it when login() asks. (Keep the token out of shared notebooks.)
from huggingface_hub import login, snapshot_download
login()
snapshot_download('ai4bharat/indic-conformer-600m-multilingual', local_dir='/content/indic-model')
os.environ['PHAROS_INDIC_DIR'] = '/content/indic-model'      # pharos.asr.IndicASR patches the loader line that re-downloads by repo id
!pip -q install transformers onnxruntime-gpu
""")

save("01_asr_bakeoff.ipynb", [
    md("# PHAROS ASR bake-off (GPU)\nWhich ASR survives the phone channel in Hindi / Punjabi / English, and how fast is it per 5 s chunk?\n"
       "Metric: WER/CER on Roman-normalised text, speech passed through AMR-NB first. Read **sec_per_5s**: the real-time budget is about 1.5 s.\n\n"
       "Result of the first run (T4, AMR-NB, WER %): Whisper small 72 / 100 / 20 (hi / pa / en), large-v3 30 / 80 / 10, **IndicConformer 11 / 26** at 0.04 s per 5 s chunk."),
    SETUP, FFMPEG, INDIC,
    code("""
# 2) Accuracy + latency (about 15-30 min). amr_nb = phone channel, none = clean speech.
!cd pharos-engine/tools && python asr_bakeoff.py --models fw:small,fw:medium,fw:large-v3,indic --sets fleurs_hi_in:60,fleurs_pa_in:60,fleurs_en_us:40 --codec amr_nb --device cuda --out /content/bakeoff_amr.csv
!cd pharos-engine/tools && python asr_bakeoff.py --models fw:small,fw:medium,fw:large-v3,indic --sets fleurs_hi_in:60,fleurs_pa_in:60,fleurs_en_us:40 --codec none --device cuda --out /content/bakeoff_clean.csv
"""),
    code("""
# 3) The hard real call (Hindi/Punjabi/English, narrowband): upload the r10 .mpeg from Recordings/.
from google.colab import files
up = files.upload(); f = next(iter(up))
!cd pharos-engine/tools && python asr_try.py /content/"$f" --models fw:large-v3,indic --lang hi --device cuda --seconds 60
"""),
    code("""
import pandas as pd, glob
for p in sorted(glob.glob('/content/bakeoff_*.csv')): print(p); print(pd.read_csv(p).to_string(index=False)); print()
"""),
])

save("02_engine_server.ipynb", [
    md("# PHAROS engine on a GPU (Colab)\nHosts `server.py` on a T4 behind a free Cloudflare quick tunnel, so the phone can POST chunks to an https URL.\n"
       "ASR: Whisper (English, language detection) + IndicConformer (Hindi/Punjabi). Keep this tab open during the demo; the URL changes every run.\n"
       "**Run order:** cell 1 (setup, upload `pharos-engine.zip`), cell 2 (Hugging Face login), cell 3 (start). Cell 3 prints `ENGINE ADDRESS` and `ACCESS TOKEN` only after checking that "
       "the public address accepts the token; send both to the phone (Preferences > AI engine > Save & test connection). Cell 3 is safe to re-run, and a background watchdog restarts a dropped "
       "tunnel (the new address is printed in that cell's output). Free Colab can still drop an idle runtime: start it about 10 minutes before the call.\n"
       "Build the upload with `python tools/make_bundle.py --with-model`."),
    SETUP, INDIC,
    code(open(os.path.join(here, "cell02_start.txt"), encoding="utf-8").read()),
    code("""
# 4) Health + the last verdicts (re-run to watch calls arrive; asr= is the GPU time per chunk; the text of calls is NOT logged unless PHAROS_LOG_TEXT=1).
!curl -s http://127.0.0.1:8765/v1/health; echo; grep -E "^\\[" /content/server.log | tail -n 8; tail -n 3 /content/server.log
"""),
    md("## Optional: replay the 10 real recordings on this GPU engine\nUpload `Recordings.zip` (`python tools/make_bundle.py --recordings`). Gives the first clean latency numbers, including the Hindi/Punjabi call `r10`.\n"
       "Stop the server cell above first if GPU memory is tight (runtime restart is fine)."),
    code("""
from google.colab import files
up = files.upload(); zipfile.ZipFile(next(iter(up))).extractall('.')       # creates ./Recordings next to ./pharos-engine
# intent_nomirrors_asr.joblib was trained WITHOUT the 3 dialogues that copy r04/r06/r08/r15, so these rows are an honest test.
# --cache stores every transcript; download it and the NLP can be re-tuned on the laptop with GPU-quality ASR.
!cd pharos-engine && python -m pharos.replay --eval --asr large-v3 --indic --device cuda --model models/intent_nomirrors_asr.joblib --cache /content/asr_gpu_cache.json
files.download('/content/asr_gpu_cache.json')
"""),
])

save("03_voice_clone.ipynb", [
    md("# PHAROS voice-clone detector (GPU)\nRe-trains the Model 2A detector (LFCC + ResNet-34 + one-class softmax) for **phone calls** and tests it on data it never saw.\n"
       "Needs the Drive folder `asvspoof` (LA, archives, resnet34_lfcc_vishing.pth). Total about 1-1.5 h on a T4. Run top to bottom; every table is printed, copy them back.\n\n"
       "What is new vs Model 2A: codec-processed training audio, real Hindi/Punjabi/English speech as bona fide and Hindi/Punjabi/English TTS as spoof, silence removed, "
       "evaluation on ASVspoof 2021 LA eval (unseen attacks, real telephony codecs) per codec, and false alarms on real Indian-language speech."),
    SETUP, FFMPEG,
    code("""
# 2) Stage the data from Drive (the Google consent pop-up is yours to accept). Several GB: expect 15-25 min.
from google.colab import drive
import glob
drive.mount('/content/drive')
D = '/content/drive/MyDrive/asvspoof'
!mkdir -p /content/asv && cp -r "$D/LA" /content/asv/
if not glob.glob('/content/asv/LA/**/ASVspoof2019.LA.cm.train.trn.txt', recursive=True):     # CM protocols missing from the extracted folder -> take them from the archive
    !unzip -o -j "$D/archives/LA.zip" "LA/ASVspoof2019_LA_cm_protocols/*" -d /content/asv/LA/ASVspoof2019_LA_cm_protocols
!mkdir -p /content/keys && tar -xzf "$D/archives/LA-keys-full.tar.gz" -C /content/keys
!mkdir -p /content/eval21 && tar -xzf "$D/archives/ASVspoof2021_LA_eval.tar.gz" -C /content/eval21
EVAL = glob.glob('/content/eval21/**/flac', recursive=True)[0]
print(EVAL, glob.glob('/content/keys/**/trial_metadata.txt', recursive=True)[:1], glob.glob('/content/asv/LA/**/ASVspoof2019.LA.cm.dev.trl.txt', recursive=True)[:1])
"""),
    code("""
# 3) Sanity: my LFCC must match torchaudio's (the old checkpoint was trained with torchaudio), and the old checkpoint must load.
import sys, torch, torchaudio
sys.path[:0] = ['pharos-engine', 'pharos-engine/tools']
from pharos.acoustic import LFCC, SpoofDetector
x = torch.randn(4, 1, 16000) * 0.1
ref = torchaudio.transforms.LFCC(16000, n_lfcc=60, n_filter=128, speckwargs={'n_fft': 512, 'win_length': 400, 'hop_length': 160})(x)
ref = (ref - ref.mean((-2, -1), keepdim=True)) / (ref.std((-2, -1), keepdim=True) + 1e-5)
print('max |difference| to torchaudio LFCC:', float((ref - LFCC()(x)).abs().max()), '(should be below 1e-3)')
OLD = D + '/resnet34_lfcc_vishing.pth'
print(SpoofDetector(OLD, 'cuda').score(x[0, 0].numpy()))
"""),
    code("""
# 4) Evaluation sets (never used for training): ASVspoof 2019 dev (+codec), 2021 LA eval (20k utts), FLEURS test bona fide, MMS-TTS + Bark spoofs. About 20-30 min.
import voice_clone as vc, pickle
E = vc.build_eval_sets('/content/asv/LA', EVAL, '/content/keys')
print({k: (len(v[0]) if isinstance(v, tuple) else len(v)) for k, v in E.items()})
"""),
    code("""
# 5) BASELINE: the old Model 2A checkpoint on everything above. EER = lower is better; 'human flagged%' = real speech wrongly called fake;
#    'fake caught%' = synthetic speech correctly called fake (both at the EER threshold of the codec-processed 2019 dev set).
import pandas as pd
R0 = vc.report(OLD, E); print(pd.Series(R0).round(2).to_string())
"""),
    code("""
# 6) Train the phone-call detector (data prep + TTS generation about 20 min, training about 15 min).
import json, random
tr = vc.asv2019('/content/asv/LA', 'train')
bf, sp = [i for i in tr if i[1] == 1], [i for i in tr if i[1] == 0][:5000]
a_b, _ = vc.prep(bf); a_s, _ = vc.prep(sp)
fl = {l: vc.fleurs(l, 'dev', 250) for l in ('en_us', 'hi_in', 'pa_in')}
bona = a_b + sum([vc.prep([p for p, _ in v])[0] for v in fl.values()], [])
dl = [json.loads(l) for l in open('pharos-engine/data-v2/dialogues.jsonl', encoding='utf-8')]
say = lambda lang: [t['text'] for d in dl if d['language'] == lang for t in d['turns'] if t['spk'] == 'remote'][:150]   # what a fake caller actually says
spoof = list(a_s)
for lang, code, ours in (('en_us', 'eng', 'en'), ('hi_in', 'hin', 'hi'), ('pa_in', 'pan', 'pa')):
    spoof += vc.mms_tts(code, [t for _, t in fl[lang]] + say(ours))
print('bona fide', len(bona), 'spoof', len(spoof))
bona_all, spoof_all = bona + vc.through_phone(bona), spoof + vc.through_phone(spoof)
a, lab = E['asv19dev_coded']
vc.train(bona_all, spoof_all, [x for x, l in zip(a, lab) if l == 1], [x for x, l in zip(a, lab) if l == 0], '/content/voice_v2.pth', epochs=12)
"""),
    code("""
# 7) The new detector vs the old one, same data.
R1 = vc.report('/content/voice_v2.pth', E)
print(pd.DataFrame({'old (Model 2A)': R0, 'new (phone-trained)': R1}).round(2).to_string())
"""),
    code("""
# 8) Keep the weights: back to Drive and as a download. Put the file in pharos-engine/models/voice_v2.pth on the laptop.
!cp /content/voice_v2.pth "$D/voice_v2.pth"
from google.colab import files
files.download('/content/voice_v2.pth')
"""),
])

save("04_tts_roundtrip.ipynb", [
    md("# Speak the dialogues, pass them through a phone codec, transcribe them with the engine's ASR\n"
       "Produces `asr_roundtrip.jsonl`: the 200 written dialogues (English, Hindi, Punjabi; Roman Hinglish cannot be spoken by MMS-TTS) as the engine will really read them "
       "(Devanagari/Gurmukhi mix, English words spelled phonetically, ASR errors). Download it into `pharos-engine/data-v2/` and train/test with "
       "`python train/train_intent.py --no-mirrors --extra data-v2/asr_roundtrip.jsonl`. About 20-30 min on a T4.\n"
       "Caveat: one synthetic voice per language and read-out speech: easier than a live call."),
    SETUP, FFMPEG, INDIC,
    code("""
# 2) Run the round trip. The Indic model + Whisper large-v3 both load (about 2 min); watch the counter.
import sys
sys.path[:0] = ['pharos-engine', 'pharos-engine/tools']
!pip -q install transformers scipy scikit-learn
import tts_roundtrip as rt
# skip=: dialogues already round-tripped last time (ids in asr_roundtrip_raw.jsonl), so only the NEW ones (batch 13) are spoken: about 10 min
rt.run('pharos-engine/data-v2/dialogues.jsonl', '/content/asr_roundtrip_new.jsonl', device='cuda', indic=True, skip='pharos-engine/data-v2/asr_roundtrip_raw.jsonl')
"""),
    code("""
# 3) Look at a few: written text vs what the ASR heard.
import json
W = {json.loads(l)['id']: json.loads(l) for l in open('pharos-engine/data-v2/dialogues.jsonl', encoding='utf-8')}
for l in list(open('/content/asr_roundtrip_new.jsonl', encoding='utf-8'))[::10][:6]:
    r = json.loads(l); o = W[r['id'].split('__asr_')[0]]
    print(r['id']); [print('   ', a['text'][:70], '=>', b['text'][:70]) for a, b in list(zip(o['turns'], r['turns']))[:3]]
"""),
    code("""
from google.colab import files
files.download('/content/asr_roundtrip_new.jsonl')
"""),
])

save("06_voice_calibrate.ipynb", [
    md("# Voice detector: pick the alert threshold on telephone speech\n"
       "Notebook 05's XLS-R detector is good on benchmarks (2021 LA EER 34 % -> 12 %, Bark English caught 93 %) but on the team's real call recordings the laptop flagged "
       "81-89 % of chunks as fake at its default threshold (10.88): real narrowband phone speech scores lower than the dev set the threshold was set on. "
       "This notebook scores every evaluation set once and saves the raw scores (about 200 KB) so the threshold can be chosen where real telephone speech is NOT flagged. "
       "About 10 min on a T4. Needs `voice_ssl.pth` in Drive/asvspoof (05 saved it there) and the cached `E_v3.pkl`."),
    SETUP,
    code("""
# 2) Load the evaluation sets cached by notebook 05 and the detector.
import sys, pickle, json
from google.colab import drive
drive.mount('/content/drive')
D = '/content/drive/MyDrive/asvspoof'
sys.path[:0] = ['pharos-engine', 'pharos-engine/tools']
!pip -q install transformers scipy scikit-learn
import voice_clone as vc, numpy as np
E = pickle.load(open(D + '/E_v3.pkl', 'rb'))
det = vc.load_detector(D + '/voice_ssl.pth', 'cuda')
print('default threshold', det.thr, {k: (len(v[0]) if isinstance(v, tuple) else len(v)) for k, v in E.items()})
"""),
    code("""
# 3) Raw detector scores for every set (HIGH = human). asv21 also keeps label and codec.
out = {}
for k, v in E.items():
    arrs, extra = (v[0], v[1:]) if isinstance(v, tuple) else (v, ())
    s = vc.score_all(det, arrs)
    out[k] = {'score': [None if np.isnan(x) else float(x) for x in s]}
    if extra: out[k]['label'] = [int(x) for x in extra[0]]
    if len(extra) > 1: out[k]['codec'] = [str(c) for c in extra[1]]
    print(k, len(s))
json.dump(out, open('/content/voice_ssl_scores.json', 'w'))
from google.colab import files
files.download('/content/voice_ssl_scores.json')
"""),
])

print("wrote", [f for f in os.listdir(here) if f.endswith('.ipynb')])

save("07_advanced_models.ipynb", [
    md("# PHAROS advanced intent models (GPU)\n"
       "Trains the committee members that are too heavy for a laptop and tests whether the committee beats the TF-IDF model on the SAME grouped cross-validation.\n\n"
       "1. TF-IDF + rules + retrieval (the shipped model): out-of-fold predictions (CPU, a few minutes)\n"
       "2. dense member: BGE-m3 embeddings -> linear probe + nearest-known-scam retrieval + zero-shot tactic prototypes\n"
       "3. MuRIL fine-tuned as the intent model (about 40 minutes on a T4); XLM-R is optional\n"
       "4. `train_ensemble.py`: stacked meta-learner, call-level comparison, ablations.\n\n"
       "**Enable the committee in notebook 02 only if its table beats the TF-IDF member**: a weak member can make false alarms worse (a deliberately weak stand-in did, see ENGINE.md).\n\n"
       "Upload `pharos-engine.zip` (python tools/make_bundle.py --with-model)."),
    SETUP,
    code("""
!pip -q install transformers sentencepiece scikit-learn==1.7.0 scipy joblib sklearn-crfsuite
!cd pharos-engine && python train/train_intent.py --no-mirrors --extra data-v2/asr_roundtrip.jsonl --dump-oof cache/oof_tfidf.pkl 2>&1 | tail -25
"""),
    md("## Dense member (BGE-m3, the design's multilingual encoder)"),
    code("""
!cd pharos-engine && python train/oof_dense.py --preset bge-m3 --oof cache/oof_dense_bge.pkl --final models/dense.joblib 2>&1 | tail -30
# ablations of the three signals (optional, about as long each): add --no-probe / --no-knn / --no-zs and a different --oof name
"""),
    md("## MuRIL fine-tuned as the intent model (multi-task: risk >= 2, risk == 3, seven tactics)\nOptional second transformer: `--model FacebookAI/xlm-roberta-base --oof cache/oof_xlmr.pkl --final models/xlmr`."),
    code("""
!cd pharos-engine && python train/train_transformer_intent.py --model google/muril-base-cased --epochs 3 --bs 16 --oof cache/oof_muril.pkl --final models/muril 2>&1 | tail -40
"""),
    md("## Stack and compare\nRead the table: a member earns its place if the STACK row beats the TF-IDF row on benign warnings / SCAM at equal scam recall; the 'stack minus X' rows show who matters."),
    code("""
!cd pharos-engine && python train/train_ensemble.py --oof tfidf=cache/oof_tfidf.pkl dense=cache/oof_dense_bge.pkl muril=cache/oof_muril.pkl \\
    --save models/ensemble --final-tfidf models/intent.joblib --final-dense models/dense.joblib --final-transformer muril=models/muril 2>&1 | tail -30
"""),
    code("""
# keep the results: mount Drive, copy the committee (notebook 02 looks for /content/drive/MyDrive/pharos_models/ensemble) and the out-of-fold files
from google.colab import drive; drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/pharos_models && cp -r pharos-engine/models/ensemble /content/drive/MyDrive/pharos_models/ && cp pharos-engine/cache/oof_*.pkl /content/drive/MyDrive/pharos_models/
!ls -la /content/drive/MyDrive/pharos_models
"""),
])
