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
    code("""
# 5) Watch it learn: run before and after pressing Real scam / False alarm on the phone. version = accepted weight updates; drift = how far each head has moved from the
#    offline weights (0 = unchanged, capped at 0.5). Undo: requests.post('http://127.0.0.1:8765/v1/online/rollback?to=0', headers={'X-Pharos-Token': TOKEN})
import json, requests
s = requests.get('http://127.0.0.1:8765/v1/online', headers={'X-Pharos-Token': TOKEN}, timeout=10).json()
print('learned windows:', s['learned_windows'], '| members:', s['intent_members'])
o = s['online']
if o: print({k: v for k, v in o.items() if k != 'drift'}); print('largest drift:', sorted(o['drift'].items(), key=lambda kv: -kv[1])[:4])
else: print('online weight learning is off')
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

ADV = [   # the advanced intent models: shared by notebooks 07 and 09
    md("## Drive first (accept the pop-up now), then a step runner that STOPS on a failure and saves every result as soon as it exists"),
    code("""
from google.colab import drive
import os, shutil, subprocess
drive.mount('/content/drive')
KEEP = '/content/drive/MyDrive/pharos_models'; os.makedirs(KEEP + '/logs', exist_ok=True)
!pip -q install transformers sentencepiece scikit-learn==1.7.0 scipy joblib sklearn-crfsuite


def copy(a, b):
    os.makedirs(os.path.dirname(b), exist_ok=True)
    if os.path.isdir(a): shutil.copytree(a, b, dirs_exist_ok=True)
    else: shutil.copy(a, b)


def step(name, cmd, makes, reuse=True):
    # Runs one training command inside pharos-engine. `makes` = what it must produce; each is copied to Drive/pharos_models/work at once. If all are there from an earlier
    # run (e.g. the session died), they are restored and the step is skipped. A failure raises, so Run all stops here (a `!python ... | tail` line would carry on).
    saved = [KEEP + '/work/' + m for m in makes]
    if reuse and all(os.path.exists(x) for x in saved):
        for x, m in zip(saved, makes): copy(x, 'pharos-engine/' + m)
        print(name, ': restored from an earlier run on Drive (delete Drive/pharos_models/work to train again)'); return
    with open(f'{KEEP}/logs/{name}.txt', 'w') as log:
        p = subprocess.Popen(cmd, shell=True, cwd='pharos-engine', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, PYTHONUNBUFFERED='1'))
        for line in p.stdout: print(line, end=''); log.write(line); log.flush()
    if p.wait() or not all(os.path.exists('pharos-engine/' + m) for m in makes): raise RuntimeError(f'STEP FAILED: {name}. Read the lines above; nothing after this ran.')
    for x, m in zip(saved, makes): copy('pharos-engine/' + m, x)
    print(name, ': done and saved to Drive')
"""),
    md("## 1/4: TF-IDF member (the shipped model), cross-validated (a few minutes)"),
    code("""
step('1_tfidf', 'python train/train_intent.py --no-mirrors --extra data-v2/asr_roundtrip.jsonl --dump-oof cache/oof_tfidf.pkl', ['cache/oof_tfidf.pkl'])
"""),
    md("## 2/4: dense member (BGE-m3, the design's multilingual encoder; about 15 minutes)"),
    code("""
step('2_dense_bge', 'python train/oof_dense.py --preset bge-m3 --oof cache/oof_dense_bge.pkl --final models/dense.joblib', ['cache/oof_dense_bge.pkl', 'models/dense.joblib'])
# ablations of the three signals (optional, about as long each): add --no-probe / --no-knn / --no-zs and a different --oof name
"""),
    md("## 3/4: MuRIL fine-tuned as the intent model (multi-task: risk >= 2, risk == 3, seven tactics; about 35 minutes)\nOptional second transformer: `--model FacebookAI/xlm-roberta-base --oof cache/oof_xlmr.pkl --final models/xlmr`."),
    code("""
step('3_muril', 'python train/train_transformer_intent.py --model google/muril-base-cased --epochs 3 --bs 16 --oof cache/oof_muril.pkl --final models/muril', ['cache/oof_muril.pkl', 'models/muril'])
"""),
    md("## 4/4: stack and compare\nRead the table: a member earns its place if the STACK row beats the `member: tfidf` row on benign warnings / SCAM at equal or better scam recall; the 'stack minus X' rows show who matters."),
    code("""
step('4_committee_table', 'python train/train_ensemble.py --oof tfidf=cache/oof_tfidf.pkl dense=cache/oof_dense_bge.pkl muril=cache/oof_muril.pkl '
     '--save models/ensemble --final-tfidf models/intent.joblib --final-dense models/dense.joblib --final-transformer muril=models/muril', ['models/ensemble'], reuse=False)
copy('pharos-engine/models/ensemble', KEEP + '/ensemble')          # where notebook 02 looks for the committee
print('The table above is also saved as Drive/pharos_models/logs/4_committee_table.txt. Send that file back before turning the committee on.')
from google.colab import files
files.download(KEEP + '/logs/4_committee_table.txt')
"""),
]

save("07_advanced_models.ipynb", [
    md("# PHAROS advanced intent models (GPU)\n"
       "Trains the committee members that are too heavy for a laptop and tests whether the committee beats the TF-IDF model on the SAME grouped cross-validation.\n\n"
       "1. TF-IDF + rules + retrieval (the shipped model): out-of-fold predictions (CPU, a few minutes)\n"
       "2. dense member: BGE-m3 embeddings -> linear probe + nearest-known-scam retrieval + zero-shot tactic prototypes\n"
       "3. MuRIL fine-tuned as the intent model (about 35 minutes on a T4); XLM-R is optional\n"
       "4. `train_ensemble.py`: stacked meta-learner, call-level comparison, ablations.\n\n"
       "**Enable the committee in notebook 02 only if its table beats the TF-IDF member**: a weak member can make false alarms worse (a deliberately weak stand-in did, see ENGINE.md).\n\n"
       "**Runtime > Run all**, about an hour on a T4. A failed step stops the run and says so; running again skips the finished steps.\n\n"
       "Upload `pharos-engine.zip` (python tools/make_bundle.py --with-model)."),
    SETUP,
] + ADV)

# ------------------------------------------------------------------ 09: one click, voice detector + advanced intent models, no archives needed on Drive
VOICE = [
    md("## Voice detector 1/5: Drive first (accept the pop-up now; everything is saved there as soon as it is trained)"),
    code("""
from google.colab import drive
import os
drive.mount('/content/drive')
D = '/content/drive/MyDrive/asvspoof'; os.makedirs(D, exist_ok=True)
if os.path.exists(D + '/voice_calibration.json'): os.remove(D + '/voice_calibration.json')    # a threshold only fits the weights it was measured on
"""),
    code("""
# ffmpeg WITH the phone-codec encoders (AMR-NB/WB, GSM, Opus)
!apt-get update -qq && apt-get install -y -qq ffmpeg libavcodec-extra > /dev/null
!ffmpeg -hide_banner -encoders 2>/dev/null | grep -E "amr|gsm|opus"
!pip -q install transformers scipy scikit-learn==1.7.0 pyarrow soundfile huggingface_hub
"""),
    md("## 2/5: data. ASVspoof 2019 LA train + dev (3.2 GB) from the Hugging Face mirror `Bisher/ASVspoof_2019_LA`, onto this runtime's temporary disk only"),
    code("""
import sys, json, gc, shutil, numpy as np
sys.path[:0] = ['pharos-engine', 'pharos-engine/tools']
import voice_clone as vc
from huggingface_hub import hf_hub_download
pq_file = lambda n: hf_hub_download('Bisher/ASVspoof_2019_LA', f'data/{n}-00000-of-00001.parquet', repo_type='dataset', local_dir='/content/asv_hf')
tr = vc.asv2019_parquet(pq_file('train'), n_spoof=5000)                   # all bona fide + 5,000 spoof, as in notebook 05
a_b, _ = vc.prep([i for i in tr if i[1] == 1]); a_s, _ = vc.prep([i for i in tr if i[1] == 0])
dv = vc.asv2019_parquet(pq_file('validation'), n_bona=600, n_spoof=600)
dev_arr, keep = vc.prep(dv); dev_lab = [dv[i][1] for i in keep]
del tr, dv; gc.collect(); shutil.rmtree('/content/asv_hf', ignore_errors=True)
fl = {l: vc.fleurs(l, 'dev', 250) for l in ('en_us', 'hi_in', 'pa_in')}
bona = a_b + sum([vc.prep([p for p, _ in v])[0] for v in fl.values()], [])
dl = [json.loads(l) for l in open('pharos-engine/data-v2/dialogues.jsonl', encoding='utf-8')]
say = lambda lang: [t['text'] for d in dl if d['language'] == lang for t in d['turns'] if t['spk'] == 'remote'][:150]
spoof = list(a_s)
for lang, code_, ours in (('en_us', 'eng', 'en'), ('hi_in', 'hin', 'hi'), ('pa_in', 'pan', 'pa')):
    spoof += vc.mms_tts(code_, [t for _, t in fl[lang]] + say(ours))
bona_all, spoof_all = bona + vc.through_phone(bona), spoof + vc.through_phone(spoof)
bona_all = [x for x in bona_all if len(x) >= 16000]; spoof_all = [x for x in spoof_all if len(x) >= 16000]
coded = vc.through_phone(dev_arr, seed=7)
dev_bona = [x for x, l in zip(coded, dev_lab) if l == 1]; dev_spoof = [x for x, l in zip(coded, dev_lab) if l == 0]
print('training on', len(bona_all), 'bona fide and', len(spoof_all), 'spoof clips; codec dev', len(dev_bona), '/', len(dev_spoof))
"""),
    md("## 3/5: the small phone CNN (about 15 min). Saved to Drive as soon as it finishes, so a voice check exists even if the session ends later"),
    code("""
vc.train(bona_all, spoof_all, dev_bona, dev_spoof, '/content/voice_v2.pth', epochs=12)
shutil.copy('/content/voice_v2.pth', D + '/voice_v2.pth'); print('saved to Drive: voice_v2.pth')
"""),
    md("## 4/5: XLS-R 300M fine-tune (about 60 min)"),
    code("""
vc.train_ssl(bona_all, spoof_all, dev_bona[:300], dev_spoof[:300], '/content/voice_ssl.pth', steps=4000)
shutil.copy('/content/voice_ssl.pth', D + '/voice_ssl.pth'); print('saved to Drive: voice_ssl.pth')
"""),
    md("## 5/5: calibrate on speech neither detector has seen\nFLEURS **test** speakers and texts, through a phone codec. The XLS-R threshold is set so that 1 % of the real clips are called fake. "
       "This is a simulated telephone channel: the first genuine live call is the real check (the old model scored real handset audio lower than benchmark audio)."),
    code("""
test = {l: vc.fleurs(l, 'test', 100) for l in ('en_us', 'hi_in', 'pa_in')}
real = vc.through_phone(sum([vc.prep([p for p, _ in v])[0] for v in test.values()], []), seed=11)
fake = []
for lang, code_ in (('en_us', 'eng'), ('hi_in', 'hin'), ('pa_in', 'pan')): fake += vc.mms_tts(code_, [t for _, t in test[lang]][:60])
fake = vc.through_phone(fake, seed=12)
cal = {}
for name in ('voice_v2.pth', 'voice_ssl.pth'):
    det = vc.load_detector(f'/content/{name}', 'cuda')
    sr, sf_ = vc.score_all(det, real), vc.score_all(det, fake); sr, sf_ = sr[~np.isnan(sr)], sf_[~np.isnan(sf_)]
    if hasattr(det, 'thr'): det.thr = float(min(det.thr, np.percentile(sr, 1)))
    cal[name] = dict(threshold=getattr(det, 'thr', None), real_called_fake=round(float(np.mean([det.p_spoof(x) > 0.5 for x in sr])), 3),
                     fake_caught=round(float(np.mean([det.p_spoof(x) > 0.5 for x in sf_])), 3), n_real=int(len(sr)), n_fake=int(len(sf_)))
    del det
json.dump(cal, open(D + '/voice_calibration.json', 'w'), indent=1); print(json.dumps(cal, indent=1))
"""),
    code("""
# optional demo prop: a SYNTHETIC caller (MMS-TTS). Play it from another device into a call to the demo phone to show the AI-voice signal. It is one of the generators the
# detectors trained on, so it is the easy case, and say so if you show it.
from scipy.io import wavfile
tts = vc.MMS('eng')
lines = ['Hello, I am calling from your bank security department.', 'We have noticed an unusual transaction on your account just now.',
         'To stop it, please tell me the one time password we sent to your phone.', 'You must do this immediately or your account will be blocked.',
         'Do not disconnect the call and do not tell anyone about this.']
clips = [c for c in (tts.say(t, strip=False) for t in lines) if c is not None]
wavfile.write('/content/demo_ai_caller.wav', 16000, np.concatenate([np.r_[c, np.zeros(8000, np.int16)] for c in clips]).astype(np.int16))
shutil.copy('/content/demo_ai_caller.wav', D + '/demo_ai_caller.wav')
from google.colab import files
files.download('/content/demo_ai_caller.wav')
"""),
]
save("09_train_all.ipynb", [
    md("# PHAROS: train everything that needs a GPU, in one run\n"
       "Runtime > Change runtime type > **T4 GPU**, then **Runtime > Run all**. You are asked for two things right at the start: upload `pharos-engine.zip` and allow Google Drive. "
       "Keep the tab open. Roughly 2.5 to 3.5 hours; each result is saved to Drive as soon as it exists, in order of importance:\n\n"
       "1. `Drive/asvspoof/voice_v2.pth` (phone CNN)\n2. `Drive/asvspoof/voice_ssl.pth` + `voice_calibration.json` (XLS-R). **Notebook 02 picks these up by itself.**\n"
       "3. `Drive/pharos_models/ensemble` (MuRIL + BGE-m3 + TF-IDF committee). Used only if you set `USE_ENSEMBLE = True` in notebook 02, and only worth it if the table printed here beats TF-IDF.\n\n"
       "No ASVspoof files need to be on your Drive or your laptop."),
    SETUP,
] + VOICE + [md("# Advanced intent models (as notebook 07)")] + ADV)
