"""Replay the real recordings against a RUNNING engine server over HTTP, exactly as the phone does (raw PCM16 chunks, one worker, verdict per response),
and report the latency the user would actually see: network + upload + ASR + NLP, per chunk length.

    python remote_replay.py https://xxxx.trycloudflare.com TOKEN [--chunk 5 --overlap 0] [--only r04,r18] [--out remote_5s.json]

wall time of a verdict = max(end of its chunk, when the previous reply came back) + the measured round trip (a chunk cannot be sent before it exists,
and the phone's worker sends one at a time)."""
import argparse, csv, json, os, sys, time
import numpy as np
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pharos.replay import ROOT, load


def run(url, token, pcm, call, chunk_s, overlap_s, sess):
    h = {"X-Pharos-Token": token, "Content-Type": "application/octet-stream"}
    n, step = int(chunk_s * 16000), int((chunk_s - overlap_s) * 16000)
    out, ready = [], 0.0
    for i, s in enumerate(range(0, max(1, len(pcm) - int(overlap_s * 16000)), step)):
        seg = pcm[s:s + n]
        if len(seg) < 8000: break
        body = (np.clip(seg, -1, 1) * 32767).astype("<i2").tobytes()
        t0 = time.perf_counter()
        r = sess.post(f"{url}/v1/chunk", params=dict(call=call, index=i, channel="mixed", start_ms=int(s / 16), overlap_ms=int(overlap_s * 1000)), data=body, headers=h, timeout=90)
        rtt = time.perf_counter() - t0
        r.raise_for_status(); v = r.json()
        end = (s + len(seg)) / 16000
        ready = max(end, ready) + rtt
        out.append(dict(end=end, ready=ready, rtt=rtt, server=(v["asr_ms"] + v["nlp_ms"]) / 1000, level=v["level"], score=v["score"], text=v["text"], evidence=v["evidence"]))
    sess.post(f"{url}/v1/end", params=dict(call=call), headers=h, timeout=30)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("url"); ap.add_argument("token")
    ap.add_argument("--chunk", type=float, default=5.0); ap.add_argument("--overlap", type=float, default=0.0)
    ap.add_argument("--only"); ap.add_argument("--out")
    a = ap.parse_args(); url = a.url.rstrip("/")
    ev = {r["id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "events.csv"), encoding="utf-8-sig"))}
    sess, res = requests.Session(), {}
    print(f"chunk {a.chunk} s, overlap {a.overlap} s  ->  {url}")
    print(f"{'id':4s} {'truth':8s} {'first_risk':>10s} {'warn@':>6s} {'scam@':>6s} {'scam+wall':>9s} {'rtt med/p95 (s)':>16s} {'server med (s)':>14s}  verdict")
    for r in csv.DictReader(open(os.path.join(ROOT, "labels.csv"), encoding="utf-8-sig")):
        i = r["id"]
        if a.only and i not in a.only.split(","): continue
        tl = run(url, a.token, load(os.path.join(ROOT, r["file"])), f"rr_{i}_{int(time.time())}", a.chunk, a.overlap, sess)
        res[i] = tl
        first = lambda lv: next((x for x in tl if x["level"] == lv or (lv == "warn" and x["level"] == "scam")), None)
        w, s = first("warn"), first("scam")
        rtt, srv = np.array([x["rtt"] for x in tl]), np.array([x["server"] for x in tl])
        f = lambda x, k: ("%.1f" % x[k]) if x else "-"
        print(f"{i:4s} {r['label (scam | non_scam)']:8s} {ev.get(i, {}).get('first_risk_s') or '':>10s} {f(w, 'end'):>6s} {f(s, 'end'):>6s} {f(s, 'ready'):>9s} "
              f"{np.median(rtt):7.2f}/{np.percentile(rtt, 95):5.2f} {np.median(srv):14.2f}  {'scam' if s else 'warn' if w else 'safe'}", flush=True)
    allr = np.concatenate([[x["rtt"] for x in tl] for tl in res.values()]); alls = np.concatenate([[x["server"] for x in tl] for tl in res.values()])
    print(f"ALL chunks {len(allr)}: round trip median {np.median(allr):.2f} s, p95 {np.percentile(allr, 95):.2f} s; server (ASR+NLP) median {np.median(alls):.2f} s; network+upload median {np.median(allr - alls):.2f} s")
    if a.out: json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
