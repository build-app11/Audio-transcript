import os
import re
import glob
import subprocess
import threading
import uuid

from flask import Flask, request, jsonify, send_file, render_template_string

HOME = os.path.expanduser("~")
WHISPER_DIR = os.environ.get("WHISPER_DIR", os.path.join(HOME, "whisper.cpp"))
CLI = os.path.join(WHISPER_DIR, "build", "bin", "whisper-cli")
MODELS_DIR = os.path.join(WHISPER_DIR, "models")
WORK = os.path.join(HOME, "whisper-jobs")  # folder kerja sementara (di home Termux)
PORT = int(os.environ.get("PORT", 5050))
os.makedirs(WORK, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # 1 GB
# id -> dict(status: running|done|error, msg, text, name, error, progress)
jobs = {}

SEG_RE = re.compile(
    r"\s*\[(\d+):(\d+):(\d+)\.\d+\s*-->\s*(\d+):(\d+):(\d+)\.\d+\]\s*(.*)")


def list_models():
    files = sorted(glob.glob(os.path.join(MODELS_DIR, "ggml-*.bin")))
    return [os.path.basename(f) for f in files if "for-tests" not in f]


def get_duration(path):
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True)
        return float(r.stdout.strip())
    except Exception:
        return 0.0


GAP = 3          # detik jeda antar segmen -> paragraf baru
MAXCH = 550      # panjang paragraf (karakter) sebelum dipecah di akhir kalimat


def build_text(paras, ts, para):
    if para:
        sep = "\n\n"
    else:
        sep = "\n"
    if ts:
        return sep.join(f"{p[0]} {p[1]}" for p in paras)
    return sep.join(p[1] for p in paras)


def run_job(job_id, src, model, lang, threads, ts=False, para=True):
    job = jobs[job_id]
    folder = os.path.dirname(src)
    wav = os.path.join(folder, "audio.wav")
    out_txt = os.path.join(folder, "hasil.txt")
    log_path = os.path.join(folder, "whisper.log")
    try:
        job["msg"] = "Mengubah audio ke WAV 16kHz..."
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1",
             "-c:a", "pcm_s16le", wav],
            capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg gagal:\n" + r.stderr[-800:])

        duration = get_duration(wav)
        job["msg"] = "Transkripsi dimulai..."
        cmd = [CLI, "-m", os.path.join(MODELS_DIR, model), "-f", wav,
               "-l", lang, "-t", str(threads)]
        paras = []  # tiap item: [timestamp_awal, teks, detik_akhir]
        with open(log_path, "w") as log:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log,
                                 text=True, bufsize=1)
            for raw in p.stdout:
                m = SEG_RE.match(raw)
                if not m:
                    continue
                text = m.group(7).strip()
                if not text:
                    continue
                h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
                eh, emi, es = int(m.group(4)), int(m.group(5)), int(m.group(6))
                start_sec = h * 3600 + mi * 60 + s
                end_sec = eh * 3600 + emi * 60 + es
                stamp = f"{h:02d}:{mi:02d}:{s:02d}"
                cur = paras[-1] if paras else None
                if (not para or cur is None
                        or start_sec - cur[2] >= GAP
                        or (len(cur[1]) >= MAXCH and cur[1][-1] in ".?!")
                        or len(cur[1]) >= MAXCH * 2):
                    paras.append([stamp, text, end_sec])
                else:
                    cur[1] += " " + text
                    cur[2] = end_sec
                job["text"] = build_text(paras, ts, para)
                if duration > 0:
                    job["progress"] = min(99, int(end_sec / duration * 100))
                job["msg"] = f"Sedang transkripsi... sampai {eh:02d}:{emi:02d}:{es:02d}"
            p.wait()

        if p.returncode != 0:
            with open(log_path, errors="ignore") as f:
                tail = f.read()[-800:]
            raise RuntimeError("whisper gagal:\n" + tail)

        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(job["text"])
        job["progress"] = 100
        job["msg"] = "Selesai"
        job["status"] = "done"
    except Exception as e:  # noqa
        job["error"] = str(e)
        job["status"] = "error"


@app.route("/")
def index():
    return render_template_string(PAGE, models=list_models())


@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("audio")
    if not f or not f.filename:
        return jsonify(error="File belum dipilih"), 400
    models = list_models()
    model = request.form.get("model", "")
    if model not in models:
        return jsonify(error="Model tidak ditemukan"), 400
    lang = request.form.get("lang", "id")
    threads = int(request.form.get("threads", 4))
    ts = request.form.get("ts") == "1"
    para = request.form.get("para") == "1"

    job_id = uuid.uuid4().hex[:10]
    folder = os.path.join(WORK, job_id)
    os.makedirs(folder)
    src = os.path.join(folder, "input" + os.path.splitext(f.filename)[1])
    f.save(src)
    base = os.path.splitext(os.path.basename(f.filename))[0]
    jobs[job_id] = {"status": "running", "msg": "Antri...", "text": "",
                    "name": base, "error": "", "progress": 0}
    threading.Thread(target=run_job,
                     args=(job_id, src, model, lang, threads, ts, para),
                     daemon=True).start()
    return jsonify(id=job_id)


@app.route("/status/<job_id>")
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify(error="Job tidak ada"), 404
    return jsonify(job)


@app.route("/download/<job_id>")
def download(job_id):
    job = jobs.get(job_id)
    if not job or job["status"] != "done":
        return "Belum selesai", 404
    path = os.path.join(WORK, job_id, "hasil.txt")
    return send_file(path, as_attachment=True,
                     download_name=f"{job['name']}_transcript.txt",
                     mimetype="text/plain")


PAGE = """<!doctype html>
<html lang="id"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Whisper Transcriber</title>
<style>
 *{box-sizing:border-box}
 body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:16px}
 .box{max-width:720px;margin:auto;background:#1e293b;border-radius:14px;padding:20px}
 h1{margin:0 0 4px;font-size:22px} p.sub{margin:0 0 16px;color:#94a3b8;font-size:14px}
 label{display:block;margin:12px 0 4px;font-size:13px;color:#94a3b8}
 input,select,button,textarea{width:100%;padding:10px;border-radius:8px;border:1px solid #334155;
   background:#0f172a;color:#e2e8f0;font-size:15px}
 button{background:#3b82f6;border:0;font-weight:600;cursor:pointer;margin-top:16px}
 button:disabled{opacity:.5}
 button.sec{background:#10b981;margin-top:8px}
 textarea{height:420px;margin-top:8px;font-family:Georgia,serif;font-size:16px;line-height:1.8}
 .row{display:flex;gap:10px}.row>div{flex:1}
 #st{margin-top:14px;font-size:14px;color:#fbbf24;white-space:pre-wrap}
 #bar{display:none;height:8px;background:#0f172a;border-radius:6px;margin-top:8px;overflow:hidden}
 #fill{height:100%;width:0;background:#3b82f6;transition:width .4s}
 #res{display:none;margin-top:18px}
 #dl{display:none}
</style></head><body><div class="box">
<h1>🎙️ Whisper Transcriber</h1>
<p class="sub">Berjalan lokal di Termux (whisper.cpp)</p>

<label>File audio / video</label>
<input type="file" id="file" accept="audio/*,video/*">

<div class="row">
 <div><label>Model</label>
  <select id="model">{% for m in models %}<option>{{m}}</option>{% endfor %}</select></div>
 <div><label>Bahasa</label>
  <select id="lang"><option value="id">Indonesia</option><option value="en">English</option>
   <option value="auto">Deteksi otomatis</option><option value="jw">Jawa</option>
   <option value="ms">Melayu</option></select></div>
 <div><label>Thread</label>
  <select id="threads"><option>2</option><option selected>4</option><option>6</option><option>8</option></select></div>
</div>

<label style="display:flex;align-items:center;gap:8px;margin-top:14px;color:#e2e8f0;font-size:15px">
 <input type="checkbox" id="ts" checked style="width:auto"> Sertakan timestamp
</label>
<label style="display:flex;align-items:center;gap:8px;margin-top:10px;color:#e2e8f0;font-size:15px">
 <input type="checkbox" id="para" checked style="width:auto"> Gabung jadi paragraf (bukan per baris)
</label>

<button id="go" onclick="start()">Mulai Transkripsi</button>
<div id="st"></div>
<div id="bar"><div id="fill"></div></div>

<div id="res">
 <textarea id="txt" readonly></textarea>
 <button class="sec" id="cp" style="background:#6366f1" onclick="copyText()">📋 Salin teks</button>
 <button class="sec" id="dl">⬇️ Ekspor ke .txt</button>
</div>

<script>
let timer;
async function copyText(){
  const t=txt.value;
  if(!t){alert('Belum ada teks');return}
  let ok=false;
  try{ await navigator.clipboard.writeText(t); ok=true; }
  catch(e){
    txt.removeAttribute('readonly'); txt.select(); txt.setSelectionRange(0,t.length);
    try{ ok=document.execCommand('copy'); }catch(e2){}
    txt.setAttribute('readonly',''); txt.setSelectionRange(0,0);
  }
  cp.textContent=ok?'✅ Tersalin!':'❌ Gagal menyalin';
  setTimeout(()=>cp.textContent='📋 Salin teks',1800);
}
async function start(){
  const f=document.getElementById('file').files[0];
  if(!f){alert('Pilih file dulu');return}
  const fd=new FormData();
  fd.append('audio',f);
  fd.append('model',model.value);
  fd.append('lang',lang.value);
  fd.append('threads',threads.value);
  fd.append('ts',ts.checked?'1':'0');
  fd.append('para',para.checked?'1':'0');
  go.disabled=true; res.style.display='none'; dl.style.display='none';
  txt.value=''; fill.style.width='0'; bar.style.display='none';
  st.textContent='Mengunggah...';
  const r=await fetch('/upload',{method:'POST',body:fd});
  const j=await r.json();
  if(j.error){st.textContent='Error: '+j.error;go.disabled=false;return}
  poll(j.id);
}
function poll(id){
  timer=setInterval(async()=>{
    const j=await (await fetch('/status/'+id)).json();
    if(j.text){
      res.style.display='block';
      const atBottom=txt.scrollTop+txt.clientHeight>=txt.scrollHeight-40;
      txt.value=j.text;
      if(atBottom) txt.scrollTop=txt.scrollHeight;
    }
    if(j.progress>0){bar.style.display='block'; fill.style.width=j.progress+'%';}
    if(j.status==='done'){
      clearInterval(timer); st.textContent='Selesai ✅';
      fill.style.width='100%'; go.disabled=false;
      dl.style.display='block';
      dl.onclick=()=>location.href='/download/'+id;
    }else if(j.status==='error'){
      clearInterval(timer); st.textContent='Error:\\n'+j.error; go.disabled=false;
    }else{
      st.textContent='⏳ '+j.msg+(j.progress>0?' ('+j.progress+'%)':'');
    }
  },1500);
}
</script></div></body></html>
"""

if __name__ == "__main__":
    if not os.path.exists(CLI):
        print("whisper-cli tidak ditemukan di", CLI)
        print("Jalankan install.sh dulu.")
    print(f"Buka http://localhost:{PORT} di browser")
    app.run(host="0.0.0.0", port=PORT, threaded=True)
