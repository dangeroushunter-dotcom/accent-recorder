"""
発音練習アプリのサーバー（自分の PC で動かす）

  画面（index.html）から録音を受け取り、
    1. MFA で単語と音素の区間を求める（学習のときと同じ）
    2. 単語ごとに WavLM の 13 層の特徴量を計算する（学習のときと同じ前処理）
    3. 単語単位モデル（5 fold の平均）で、7 つの発音項目の P(米) を出す
    4. 単語の中の音ごとの効き方（sound_effects・sound_info。2026_1214。分析用に保存するだけで、画面には出さない）
  結果を画面に返し、録音と結果をすべて collected/ に保存する。

  使い方
    python server.py              本番（GPU があれば GPU を使う。モデルは WavLM Large）
    set MODEL=base && python server.py   Windows：WavLM Base+ のモデルを使う（Large の判定が遅すぎるときの予備）
    set MOCK=1 && python server.py   Windows：モデルも MFA も使わない試運転（画面の確認用）
    MOCK=1 python server.py          Mac / Linux：同上

  外から使ってもらうとき（別のターミナルで）
    cloudflared tunnel --url http://localhost:8000
    → 表示された https://xxxx.trycloudflare.com を、画面のリンクの ?server= に付ける

  追加のインストールはいらない（torch, transformers, librosa, soundfile, numpy は学習の環境に入っているもの）。
  サーバーは Python の標準ライブラリ（http.server）で動く。
"""
import difflib
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

# ================================================================
# 設定（自分の環境に合わせて書き換える）
# ================================================================
HOST, PORT = "127.0.0.1", int(os.environ.get("PORT", "8000"))

DATA_PATH = Path(r"C:\Users\林琢磨\Downloads\Attention")
VCTK_DIR = DATA_PATH / "VCTK-Corpus-0.92"           # 練習文のお手本（母語話者の音声）を探す所。なければお手本なし

# 使うモデル（2026_1213：7 つの発音項目で学習したモデル。どちらも 2 つ入りの単語を除く 226 語で学習）
#   large：WavLM Large（本番）。25 層のうち、学習と同じ 0, 2, 4, …, 24 の 13 層を使う。波形を平均 0・分散 1 にしてから入れる
#   base ：WavLM Base+（Large の判定が遅すぎるときの予備）。13 層全部を使う
#   切り替え：環境変数 MODEL（set MODEL=base）。何も指定しなければ large
#   RESULT_DIR は、単語単位モデルの結果フォルダ（model_fold0.pt 〜 model_fold4.pt が入っている所）
MODEL = os.environ.get("MODEL", "large")
#   normalize は、学習のときに波形を平均 0・分散 1 にしたかどうか（学習のノートブックの表示と同じにする）
#     Large のノートブック：「波形の正規化 あり」／ Base+ のノートブック（2026_1212_7項目で学習）：正規化していない
MODELS = {
    "large": {"name": "microsoft/wavlm-large", "result": "target_att_w_per_phenomenon_m0_large_k13_v3",
              "keep_layers": list(range(0, 25, 2)), "dim": 1024, "normalize": True},
    "base": {"name": "microsoft/wavlm-base-plus", "result": "target_att_w_per_phenomenon_m0_v3",
             "keep_layers": None, "dim": 768, "normalize": False},
}
if MODEL not in MODELS:
    raise SystemExit(f"MODEL は {' / '.join(MODELS)} のどれかにしてください（今：{MODEL}）")
MODEL_NAME = MODELS[MODEL]["name"]
KEEP_LAYERS = MODELS[MODEL]["keep_layers"]          # None なら全部の層
FEAT_DIM = MODELS[MODEL]["dim"]
DO_NORM = MODELS[MODEL]["normalize"]
RESULT_DIR = DATA_PATH / "word_wavlm_data" / "results" / MODELS[MODEL]["result"]

PHENOMENA = ["BATH", "LOT", "R", "T", "YOD", "GOAT", "CLOTH"]       # 学習と同じ順番（出力層の順番）
N_FOLDS = 5
MARGIN = 0.0                                       # 学習と同じ（単語の前後の余白）

# MFA（データ準備のノートブック 2026_1104 のセル 19〜21 と同じにする）
MFA_CMD = ["conda", "run", "-p", r"D:\mfa_env", "mfa"]      # MFA が入っている conda 環境（D:\mfa_env）
MFA_ROOT_DIR = r"D:\mfa_work\root"                        # モデルの保存場所（set MFA_ROOT_DIR=... と同じ）
MFA_DICT = r"D:\mfa_work\english_us_uk.dict"              # 英米の辞書をまとめたもの（学習と同じ）
MFA_ACOUSTIC = "english_mfa"                              # 音響モデル（学習と同じ）
MFA_EXTRA = []                                            # 学習のときは追加の設定なし
MFA_TMP = Path(r"D:\mfa_work\server_tmp")                 # 作業用の一時フォルダ（パスに日本語が入ると MFA が失敗するため）

N_REF = 3                                          # 練習文のお手本を、英米それぞれ何人分用意するか

# 単語の中の「どの音」がずれているか（2026_1214。下の sound_info で使う）
#   2026_1215：画面には出さないことにした（モデルが音を指せるのは一部の項目だけで、日本人の発音で確かめていないため）。
#   計算した結果は results.jsonl の sound に残すので、日本人の発音でモデルがどの音を聞いていたかの分析に使う。
#   以下は、画面に出す場合に決めていた決まり（ok がその決まり）
#   VCTK の米の話者で確かめた結果（ノートブック 2026_1214_単語のどの音が効いているか）：
#     BATH・LOT・R・CLOTH・GOAT は、一番米寄りにしている音が、その項目の音になっていた（81〜97%。でたらめに選べば 30〜48%）
#     T は 37%（でたらめなら 24%）で外れ。YOD は単語がほぼ new（音が 2 つ）で、確かめられなかった → T・YOD では指さない
#   指す決まり（協力者に使う前に決めたもの。あとから変えない）：
#     目標がイギリスのとき、単語の中で一番米寄りにしている音（ロジットの差が一番大きい音）が SPOT_PHONES のどれかで、
#     その差が SPOT_MIN より大きいときだけ、その音を指す。s や n など、ほかの音が一番のときは指さない
#     目標がアメリカのときも指さない（英の話者の「一番英寄りにしている音」は、T 以外ほとんど当たらなかったため）
#   SPOT_PHONES：MFA（english_mfa）が、その項目の音に付ける記号。英米どちらの読みの記号も入れる（どれが項目の音かを見分けるため）
SPOT_PHONES = {
    "BATH": {"æ", "a", "aː", "ɑ", "ɑː"},
    "LOT": {"ɑ", "ɑː", "ɒ", "ɒː", "ɔ", "ɔː", "a", "aː", "ʌ", "ɐ"},
    "CLOTH": {"ɑ", "ɑː", "ɒ", "ɒː", "ɔ", "ɔː", "a", "aː", "ʌ", "ɐ"},     # because の ɐ・ʌ も
    "GOAT": {"ow", "əw", "əʊ", "oʊ", "o", "oː", "ɵw", "ɔw", "ʌw"},
    "R": {"ɝ", "ɚ", "ɹ"},                          # ɹ は、後ろが母音でないものだけ（brother の br の r は R の項目ではない）
}
SPOT_MIN = 0.0                                     # その音が、目標から遠ざけている向きに効いていること
VOWEL_CHARS = set("aeiouæɑɒɔəɚɝɛɜɪʊʌʉɐɘɵ")          # 母音の記号（ノートブックと同じ）

HERE = Path(__file__).resolve().parent
ITEMS_JSON = HERE / "items.json"
SAVE_DIR = HERE / "collected"                      # 録音と結果の保存先
MOCK = os.environ.get("MOCK") == "1"

NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
STAGES = ("pre", "practice", "post")


# ================================================================
# 文を単語に分ける（画面の index.html と同じ分け方）
# ================================================================
def tokens(text):
    out = []
    for w in text.split():
        w = re.sub(r"[^a-z0-9']", "", w.lower().replace("’", "'"))
        if w:
            out.append(w)
    return out


def normalize(text):
    return " ".join(tokens(text))


# ================================================================
# 文の定義を読む・対象語を決める
#   対象語は、items.json の train_vocab（2026_1212 に 7 つの発音項目で選び直した、発音項目を 1 つだけ含む 226 語）と、
#   データ準備の find_targets と同じ規則で決める
# ================================================================
ITEMS = json.loads(ITEMS_JSON.read_text(encoding="utf-8"))
if ITEMS["phenomena"] != PHENOMENA:                 # 出力層の順番と items.json の順番が違うと、別の項目の P(米) を出してしまう
    raise SystemExit(f"items.json の phenomena {ITEMS['phenomena']} が、server.py の PHENOMENA {PHENOMENA} と違います")
TRAIN_VOCAB = {ph: set(ws) for ph, ws in ITEMS["train_vocab"].items()}


def find_targets(words):
    """データ準備の find_targets と同じ：(現象, 単語, 何番目の単語か) のリスト
       R：語末の r の直後が母音で始まる単語なら数えない（linking r）"""
    hits = []
    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else ""
        for ph in PHENOMENA:
            if w not in TRAIN_VOCAB.get(ph, ()):
                continue
            if ph == "R" and w.endswith(("r", "re")) and nxt and nxt[0] in "aeiou":
                continue
            hits.append((ph, w, i))
    return hits


def targets_of(text, only_ph=None):
    """文の対象語 → [{"i": 何番目, "w": 単語, "ph": [現象, …]}]。only_ph を指定すると、その現象だけ"""
    by_i = {}
    for ph, w, i in find_targets(tokens(text)):
        if only_ph and ph != only_ph:
            continue
        by_i.setdefault(i, {"i": i, "w": w, "ph": []})["ph"].append(ph)
    return [by_i[i] for i in sorted(by_i)]


TEST = [dict(s, targets=targets_of(s["text"])) for s in ITEMS["test"]]
TEST_NORM = {normalize(s["text"]) for s in TEST}
TEST_WORDS = {t["w"] for s in TEST for t in s["targets"]}                     # 本番の対象語
TEST_WORDS_BY_PH = {ph: sorted({t["w"] for s in TEST for t in s["targets"] if ph in t["ph"]}) for ph in PHENOMENA}
ITEM_BY_ID = {s["id"]: dict(s, kind="test") for s in TEST}
PRACTICE = {}      # グループ → 現象 → [練習文, …]（起動時に build_practice で作る）
PROPER_WORDS = set()   # 固有名詞とみなす単語（VCTK の文の途中で 9 割より多く大文字で始まる単語。起動時に scan_vctk で作る）
REFS = {}          # 練習文の id → {"uk": [音声ファイル, …], "us": […]}


# ================================================================
# 音声の読み書き（標準ライブラリの wave で、16bit の WAV だけ扱う）
# ================================================================
def read_wav(data):
    with wave.open(io.BytesIO(data)) as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width != 2:
        raise ValueError("16bit の WAV だけ受け付けます")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def write_wav(path, x, sr):
    y = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(y.tobytes())


# ================================================================
# MFA で単語の区間を求める
# ================================================================
def read_textgrid_tier(path, kind):
    """MFA が出す TextGrid（long 形式）から、kind（"words" か "phones"）の段の（開始, 終了, 文字）を読む。空白の区間は除く"""
    txt = Path(path).read_text(encoding="utf-8")
    for block in re.split(r"\n\s*item \[\d+\]:", txt)[1:]:
        m = re.search(r'name = "([^"]*)"', block)
        if not m or not m.group(1).endswith(kind):
            continue
        iv = re.findall(r'xmin = ([-\d.eE+]+)\s*\n\s*xmax = ([-\d.eE+]+)\s*\n\s*text = "((?:[^"]|"")*)"', block)
        return [(float(a), float(b), t.replace('""', '"')) for a, b, t in iv if t.strip()]
    raise ValueError(f"TextGrid に {kind} の段がありません")


def read_textgrid_words(path):
    return read_textgrid_tier(path, "words")


def phones_in(phones, start, end):
    """単語の区間（start〜end 秒）の中の音素：真ん中の時刻が区間の中にあるもの [(開始, 終了, 音素), …]"""
    return [(s, e, p) for s, e, p in phones if start <= (s + e) / 2 < end]


def mfa_align(wave16, text):
    """MFA の単語の区間だけ（前からある使い方）"""
    return mfa_align_full(wave16, text)[0]


def mfa_align_full(wave16, text):
    """MFA の単語の区間と、音素の区間：([(開始, 終了, 単語), …], [(開始, 終了, 音素), …])"""
    MFA_TMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MFA_TMP) as d:
        d = Path(d)
        write_wav(d / "a.wav", wave16, 16000)
        (d / "a.lab").write_text(" ".join(tokens(text)), encoding="utf-8")   # 学習と同じく小文字・記号なし
        cmd = MFA_CMD + ["align_one", str(d / "a.wav"), str(d / "a.lab"), MFA_DICT, MFA_ACOUSTIC,
                         str(d / "a.TextGrid")] + MFA_EXTRA
        env = dict(os.environ, MFA_ROOT_DIR=MFA_ROOT_DIR)
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        if r.returncode != 0 or not (d / "a.TextGrid").exists():
            raise RuntimeError("MFA が失敗しました：" + (r.stderr or r.stdout)[-400:])
        return read_textgrid_words(d / "a.TextGrid"), read_textgrid_tier(d / "a.TextGrid", "phones")


def match_words(sent_words, mfa_words):
    """文の単語と MFA の単語を、順番どおりに対応させる。対応しない単語は None"""
    b = [normalize(w) for _, _, w in mfa_words]
    sm = difflib.SequenceMatcher(a=sent_words, b=b, autojunk=False)
    spans = [None] * len(sent_words)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):   # <unk> などで綴りが違っても、数が同じなら対応させる
            for k in range(i2 - i1):
                spans[i1 + k] = (mfa_words[j1 + k][0], mfa_words[j1 + k][1])
    return spans


# ================================================================
# 単語の中の「どの音」がずれているか（2026_1214。モデルは使わないので、ノートブックからも呼べる）
# ================================================================
def is_vowel(p):
    return any(ch in VOWEL_CHARS for ch in p)


def item_phone_indices(ph, labels):
    """MFA の音素の並び labels（["æ", "s", "k"] など）のうち、その項目の音の番号のリスト（T・YOD は空）"""
    out = []
    for k, p in enumerate(labels):
        if p not in SPOT_PHONES.get(ph, ()):
            continue
        if ph == "R" and p == "ɹ" and k + 1 < len(labels) and is_vowel(labels[k + 1]):
            continue                                   # 母音の前の r（brother の br）は R の項目ではない
        out.append(k)
    return out


def item_letters(word, ph):
    """綴りのどこがその項目の音か → [[開始, 終了], …]（文字の位置。word は小文字。画面で太字にする所）
       items.json の 7 項目の単語（226 語）で、全部正しい所になることを確かめてある"""
    if ph == "BATH":
        m = re.search(r"au(?=n|gh)|a(?=s|f|th|n|mp|lf)", word)          # ask, path, can't, example, half
    elif ph in ("LOT", "CLOTH"):
        m = re.search(r"(?<=w)a|au|o(?![uwo])", word)                    # not, want, because, long
    elif ph == "GOAT":
        m = re.search(r"ough|oa|ow|o(?![uo])", word)                      # though, road, know, home
    elif ph == "R":
        out = []
        for m in re.finditer("r", word):
            rest = word[m.end():]
            if rest and rest[0] in "aeiouy" and not re.fullmatch(r"e[ds]?", rest):
                continue                               # 母音の前の r（brother の br）は数えない。more・covered の r は数える
            a = m.start()
            while a > 0 and word[a - 1] in "aeiou":   # r の前の母音の文字も含める（first → ir、hours → our）
                a -= 1
            out.append([a, m.end() + (1 if re.fullmatch(r"es?", rest) else 0)])   # more・features は e まで
        return out
    else:
        return []
    return [[m.start(), m.end()]] if m else []


def sound_info(word, ph, labels, eff, target):
    """1 つの単語の「どの音がずれているか」
         word：単語（小文字）、ph：項目、labels：MFA の音素の並び、
         eff：音ごとの効き方（sound_effects の effect_logit のその項目の値。＋＝その音が米寄りにしている）、target："uk" / "us"
       戻り値 {"ph", "eff", "top", "item", "ok", "letters"}
         top    ：一番、目標から遠ざけている音の番号（目標がイギリスなら、一番米寄りにしている音）
         ok     ：top がその項目の音で、効き方が SPOT_MIN より大きい → 画面で「この音がずれている」と指してよい
         item   ：その項目の音の番号（ok なら top。そうでなければ、項目の音のうち一番目標寄りの音。項目の音がなければ None）
                   目標に近かった単語では、これを「自分の良かった音」として聞かせる
         letters：綴りのどこがその音か [[開始, 終了], …]"""
    cand = item_phone_indices(ph, labels)
    sign = 1.0 if target == "uk" else -1.0                       # 目標から遠ざける向きを＋にそろえる
    away = [sign * v for v in eff]
    top = int(np.argmax(away))
    ok = target == "uk" and top in cand and away[top] > SPOT_MIN
    item = top if ok else (min(cand, key=lambda k: away[k]) if cand else None)
    letters = item_letters(word, ph)
    if ph == "R" and item is not None and len(letters) == len(cand) > 1:
        letters = [letters[cand.index(item)]]                    # earlier のように r が 2 つあるとき：何番目の r か
    return {"ph": ph, "eff": [round(float(v), 3) for v in eff], "top": top, "item": item, "ok": bool(ok), "letters": letters}


def mark_letters(word, ph):
    """確認用の表示：ask → [a]sk"""
    s = word
    for a, b in reversed(item_letters(word, ph)):
        s = s[:a] + "[" + s[a:b] + "]" + s[b:]
    return s


# ================================================================
# モデル（学習のノートブック 2026_1121_train_word_WavLM_att と同じ形。POOLING = "att"）
# ================================================================
if not MOCK:
    import librosa
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class WordAccentClassifier(nn.Module):
        """層の重み付き和 → FFN（次元→256→256。Large は 1024、Base+ は 768）→ attention pooling → 出力層（現象ごと）"""

        def __init__(self, n_layers=13, dim=768, hid=256, n_phen=7, dropout=0.25):
            super().__init__()
            self.layer_w = nn.Parameter(torch.zeros(n_layers))
            self.ffn = nn.Sequential(
                nn.Linear(dim, hid), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hid, hid), nn.GELU(), nn.Dropout(dropout),
            )
            self.att = nn.Linear(hid, 1)
            self.drop = nn.Dropout(dropout)
            self.heads = nn.Linear(hid, n_phen)

        def forward(self, x):                                          # x: [1, 13, T, 次元]（1 単語ずつ）
            w = torch.softmax(self.layer_w, dim=0)
            h = (w[None, :, None, None] * x).sum(dim=1)                # [1, T, 次元]
            h = self.ffn(h)                                            # [1, T, 256]
            att = torch.softmax(self.att(h).squeeze(-1), dim=1)        # [1, T]
            pooled = (att.unsqueeze(-1) * h).sum(dim=1)                # [1, 256]
            return self.heads(self.drop(pooled))                       # [1, 7]

    def from_hub(name):
        # Hugging Face から読む。ネットにつながらないときは、前にダウンロードしたもの（キャッシュ）を使う
        try:
            return AutoModel.from_pretrained(name)
        except OSError:
            return AutoModel.from_pretrained(name, local_files_only=True)

    print("WavLM を読み込み中…", MODEL_NAME, DEVICE, "／ 波形の正規化", "あり" if DO_NORM else "なし",
          "／ 使う層", "全部" if KEEP_LAYERS is None else KEEP_LAYERS)
    WAVLM = from_hub(MODEL_NAME).to(DEVICE).eval()
    CLASSIFIERS = []
    for k in range(N_FOLDS):
        f = RESULT_DIR / f"model_fold{k}.pt"
        m = WordAccentClassifier(dim=FEAT_DIM, n_phen=len(PHENOMENA))
        m.load_state_dict(torch.load(f, map_location="cpu"), strict=True)   # 形が違えばここでエラーになる
        CLASSIFIERS.append(m.to(DEVICE).eval())
    print(f"単語単位モデル {len(CLASSIFIERS)} 個を読み込みました：{RESULT_DIR}")

    def utterance_gain(x, target_rms=0.05):
        # 学習と同じ：前後の無音を除いた発話の RMS が 0.05 になる倍率（小さすぎる音は増幅しない）
        yt, _ = librosa.effects.trim(x, top_db=30)
        rms = float(np.sqrt(np.mean(yt ** 2))) if yt.size > 0 else 0.0
        return target_rms / rms if rms >= 0.01 else 1.0

    @torch.inference_mode()
    def features_of_word(wave16, gain, start, end):
        """学習と同じ前処理で、単語の区間の特徴量 [1, 13, T, 次元] を出す（学習のノートブックの特徴量の計算と同じ手順）"""
        s = max(0, int(round((start - MARGIN) * 16000)))
        e = min(len(wave16), int(round((end + MARGIN) * 16000)))
        seg = np.clip(wave16[s:e] * gain, -1.0, 1.0).astype(np.float32)
        if len(seg) < 400:
            seg = np.pad(seg, (0, 400 - len(seg)))
        if DO_NORM:                                                    # 学習と同じ：0 埋めした後の区間で、平均 0・分散 1 にする
            seg = ((seg - seg.mean()) / np.sqrt(seg.var() + 1e-7)).astype(np.float32)
        out = WAVLM(torch.from_numpy(seg)[None].to(DEVICE), output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)                     # [1, 層の数, T, 次元]（Large は 25 層、Base+ は 13 層）
        if KEEP_LAYERS is not None:
            hs = hs[:, KEEP_LAYERS]                                    # 学習と同じ層だけ残す（Large：0, 2, …, 24 の 13 層）
        return hs.half().float()                                       # 学習のときは float16 で保存していたので、そろえる

    @torch.inference_mode()
    def p_of_features(hs):
        probs = [torch.sigmoid(m(hs))[0].cpu().numpy() for m in CLASSIFIERS]
        return np.mean(probs, axis=0)                                  # 5 fold の平均。[7]（現象ごとの P(米)）

    def p_us_of_word(wave16, gain, start, end):
        return p_of_features(features_of_word(wave16, gain, start, end))

    def frame_times(start, n_frames):
        """特徴量の各フレームの真ん中の時刻（秒）。WavLM のフレームは 20 ms ごと（320 サンプル）、窓は 400 サンプル"""
        s = max(0, int(round((start - MARGIN) * 16000)))
        return (s + 320 * np.arange(n_frames) + 200) / 16000

    @torch.inference_mode()
    def sound_effects(wave16, gain, start, end, phones):
        """単語の中の音（音素）ごとに、「その音を抜いて判定し直すと、米っぽさがどれだけ変わるか」を出す（5 fold の平均）
             effect       ＝ P(米)（全部の音） − P(米)（その音を抜いたとき）
             effect_logit ＝ 同じことを、シグモイドの前の値（ロジット）で。P(米) が 0 や 1 に近いと
                             P(米) の差は小さく出てしまうので、どの音が一番効いているかを比べるときはこちらを使う
             ＋：その音が米寄りにしている（抜くと米っぽさが下がる）／ −：その音が英寄りにしている
           「抜く」：その音の区間のフレームを attention pooling から外す（残りのフレームの重みを足して 1 に直す）
           phones：単語の区間の中の MFA の音素 [(開始, 終了, 音素), …]（phones_in で取り出したもの）
           戻り値：[{"phone", "start", "end", "effect": [現象ごと], "effect_logit": [現象ごと]}, …]、全部の音での P(米)
           1 つの音だけの単語は、抜くと何も残らないので effect は None"""
        hs = features_of_word(wave16, gain, start, end)               # [1, 13, T, 次元]
        n_t = hs.shape[2]
        tc = frame_times(start, n_t)
        frames = []
        for ps, pe, _ in phones:
            idx = np.where((tc >= ps) & (tc < pe))[0]
            if len(idx) == 0:                                          # とても短い音：真ん中にいちばん近いフレーム
                idx = np.array([int(np.argmin(np.abs(tc - (ps + pe) / 2)))])
            frames.append(torch.as_tensor(idx, device=hs.device))
        lg_all, lg_wo = [], []                                         # [fold, 現象]、[fold, 音, 現象]
        for m in CLASSIFIERS:                                          # forward と同じ計算を、途中で分けてする
            w = torch.softmax(m.layer_w, dim=0)
            h = m.ffn((w[None, :, None, None] * hs).sum(dim=1))[0]     # [T, 256]
            score = m.att(h).squeeze(-1)                               # [T]（attention の重みの元）

            def logit(keep):
                a = torch.softmax(score.masked_fill(~keep, float("-inf")), dim=0)
                return m.heads((a.unsqueeze(-1) * h).sum(dim=0)).cpu().numpy()

            full = torch.ones(n_t, dtype=torch.bool, device=hs.device)
            lg_all.append(logit(full))
            row = []
            for idx in frames:
                keep = full.clone()
                keep[idx] = False
                row.append(logit(keep) if bool(keep.any()) else np.full(len(PHENOMENA), np.nan))
            lg_wo.append(row)
        sig = lambda z: 0.5 * (1.0 + np.tanh(z / 2.0))                 # シグモイド（大きな値でもあふれない書き方）
        lg_all = np.array(lg_all)                                      # [fold, 現象]
        p_all = sig(lg_all).mean(axis=0)
        out = []
        for i, (ps, pe, ph) in enumerate(phones):
            wo = np.array([r[i] for r in lg_wo])                       # [fold, 現象]
            if np.isnan(wo).any():
                eff = eff_lg = None
            else:
                eff = (p_all - sig(wo).mean(axis=0)).tolist()
                eff_lg = (lg_all - wo).mean(axis=0).tolist()
            out.append({"phone": ph, "start": ps, "end": pe, "effect": eff, "effect_logit": eff_lg})
        return out, p_all

    def to16k(x, sr):
        return x if sr == 16000 else librosa.resample(x, orig_sr=sr, target_sr=16000)


# ================================================================
# 1 回分の録音を判定する
# ================================================================
LOCK = threading.Lock()                            # MFA と GPU は 1 つずつ順番に使う


MOCK_PHONE = {"BATH": "æ", "LOT": "ɑ", "CLOTH": "ɑ", "GOAT": "ow", "R": "ɚ", "T": "ɾ", "YOD": "uː"}


def score_recording(item, x, sr, target):
    words = tokens(item["text"])
    phones = {}                                    # 対象語の番号 → 単語の中の音素 [(開始, 終了, 音素), …]
    effs = {}                                      # 対象語の番号 → 音ごとの効き方（その項目のロジットの差）
    if MOCK:
        # 試運転：区間は等分、P(米) は録音の中身から決まる適当な数。音素は 3 つに等分した偽物
        dur = len(x) / sr
        spans = [(dur * i / len(words), dur * (i + 1) / len(words)) for i in range(len(words))]
        seed = int(hashlib.md5(x[:: max(1, len(x) // 2000)].tobytes()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        p_all = {t["i"]: rng.uniform(0.05, 0.95, len(PHENOMENA)) for t in item["targets"]}
        for t in item["targets"]:
            s, e = spans[t["i"]]
            ph = t["ph"][0]
            cut = np.linspace(s, e, 4)
            phones[t["i"]] = [(cut[k], cut[k + 1], p) for k, p in enumerate(["k", MOCK_PHONE[ph], "t"])]
            p = p_all[t["i"]][PHENOMENA.index(ph)]
            ef = rng.normal(0, 0.2, 3)
            ef[1] = np.log(p / (1 - p))                # 真ん中の音（項目の音）が効いていることにする
            if rng.random() < 0.25:                    # ときどき、ほかの音が一番効いていることにする（指さない場合の確認用）
                ef[0] = ef[1] + 0.5 * np.sign(ef[1])
            effs[t["i"]] = ef.tolist()
        time.sleep(1.0)
    else:
        x16 = to16k(x, sr)
        mfa_words, mfa_phones = mfa_align_full(x16, item["text"])
        spans = match_words(words, mfa_words)
        gain = utterance_gain(x16)
        p_all = {}
        for t in item["targets"]:
            sp = spans[t["i"]]
            if not sp:
                continue
            phones[t["i"]] = pin = phones_in(mfa_phones, *sp)
            if len(t["ph"]) == 1 and len(pin) >= 2:
                # 音ごとの効き方も出す（全部の音での P(米) は p_us_of_word と同じになる。WavLM は 1 回だけ）
                eff, p_all[t["i"]] = sound_effects(x16, gain, sp[0], sp[1], pin)
                if all(e["effect_logit"] is not None for e in eff):
                    effs[t["i"]] = [e["effect_logit"][PHENOMENA.index(t["ph"][0])] for e in eff]
            else:
                p_all[t["i"]] = p_us_of_word(x16, gain, *sp)

    out = []
    for t in item["targets"]:
        r = {"i": t["i"], "w": t["w"], "ph": t["ph"], "span": spans[t["i"]], "p_us": None, "score": None,
             "phones": [[round(float(s), 3), round(float(e), 3), p] for s, e, p in phones.get(t["i"], [])]}
        if t["i"] in p_all:
            p = p_all[t["i"]]
            r["p_us"] = {ph: float(p[PHENOMENA.index(ph)]) for ph in t["ph"]}
            # 目標への近さ：目標がアメリカなら P(米)、イギリスなら 1 − P(米)
            r["score"] = {ph: (v if target == "us" else 1.0 - v) for ph, v in r["p_us"].items()}
            if t["i"] in effs:
                r["sound"] = sound_info(t["w"], t["ph"][0], [p for _, _, p in phones[t["i"]]], effs[t["i"]], target)
        out.append(r)
    return out


# ================================================================
# 練習文を選ぶ（VCTK から。お手本の音声も付ける）
#   ① 練習する本番の単語を含む文      … グループ（A / B）ごとに、items.json の practice_words の単語
#   ② 本番にない同じ音の単語を含む文  … n_other 個（BATH は items.json の fixed_other）
#   どちらも、本番の文そのものと、練習しない本番の単語（どの現象でも）を含む文は使わない
#   英米どちらの話者も読んでいる文を使う（判定が正しく分かれるかを、母語話者の録音で確かめられるように）。
#   そういう文が 1 つもないときだけ、片方だけが読んだ文を使い、起動時に「注意」と表示する
#   選ぶ順番：英米で少ない方の読んだ人数が多い → イギリスのお手本がある → 英米の合計が多い → その音の単語が多い → 短い
# ================================================================
def scan_vctk():
    """VCTK の全部の文 → {正規化した文: {"text", "uk": [音声], "us": [音声]}}。VCTK がなければ空"""
    info = VCTK_DIR / "speaker-info.txt"
    if not info.exists():
        print("VCTK が見つからないので、練習文は items.json の fallback を使います（お手本なし）：", VCTK_DIR)
        return {}
    accent = {}
    with open(info, encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.split()
            if len(p) >= 4:
                accent[p[0] if not p[0][0].isdigit() else "p" + p[0]] = p[3]
    sents = {}
    cap, tot = {}, {}
    for txt in sorted((VCTK_DIR / "txt").glob("*/*.txt")):
        acc = {"English": "uk", "American": "us"}.get(accent.get(txt.parent.name))
        text = clean_text(txt.read_text(encoding="utf-8").strip())
        for w in re.findall(r"[A-Za-z']+", text)[1:]:
            k = w.lower()
            tot[k] = tot.get(k, 0) + 1
            cap[k] = cap.get(k, 0) + w[0].isupper()
        d = sents.setdefault(normalize(text), {"text": text, "uk": [], "us": [], "spk": set()})
        audio = VCTK_DIR / "wav48_silence_trimmed" / txt.parent.name / f"{txt.stem}_mic1.flac"
        if acc and audio.exists() and txt.parent.name not in d["spk"]:
            d[acc].append(audio)
            d["spk"].add(txt.parent.name)
    PROPER_WORDS.clear()
    PROPER_WORDS.update(w for w in tot if w != "i" and cap[w] / tot[w] > 0.9)
    print(f"VCTK：{len(sents)} 種類の文を読みました")
    return sents


def usable(norm, text):
    n = len(norm.split())
    ws = re.findall(r"[A-Za-z']+", text)
    return (5 <= n <= 16 and norm not in TEST_NORM
            and not re.search(r"[0-9\-–—]", text)            # 数字やハイフンを含む文は、学習と同じく使わない
            and not any(w[0].isupper() for w in ws[1:] if w != "I")      # 固有名詞（文の途中の大文字）を含む文も使わない（本番の文と同じ）
            and not any(w.lower() in PROPER_WORDS for w in ws))         # 文の最初の固有名詞（Aberdeen など）も


def clean_text(text):
    """画面に出す文の、VCTK の書き方の乱れ（? の前の空白、余計なかっこや引用符）を直す"""
    text = re.sub(r"\s+([?.!,;:])", r"\1", text)
    return re.sub(r"[()\[\]\"]", "", text).strip()


def rank_key(d, n_hits):
    # 英米どちらのお手本もある → イギリスのお手本がある → 読んだ人数が多い → その音の単語が多い → 短い
    return (-min(len(d["uk"]), len(d["us"])), -(len(d["uk"]) > 0), -(len(d["uk"]) + len(d["us"])), -n_hits,
            len(d["text"].split()))


def build_practice():
    sents = scan_vctk()
    used = {}                                            # グループ → もう使った文（同じ文を 2 回使わない）

    def add(group, ph, kind, text, refs, word=None):
        sid = f"{group}_{ph}_{kind}{len(PRACTICE[group][ph]) + 1}"
        it = {"id": sid, "text": text, "kind": "practice", "phenomenon": ph, "practice_type": kind,
              "targets": targets_of(text, only_ph=ph), "practiced_word": word, "group": group}
        if not it["targets"]:
            print("注意：練習文に対象語がありません", sid, text)
        note = [v for k, v in ITEMS.get("notes", {}).items() if k in tokens(text)]
        if note:
            it["note"] = " ".join(note)
        PRACTICE[group][ph].append(it)
        used.setdefault(group, set()).add(normalize(text))
        ITEM_BY_ID[sid] = it
        REFS[sid] = {"uk": refs["uk"][:N_REF], "us": refs["us"][:N_REF]} if refs else {"uk": [], "us": []}

    for group, words in ITEMS["practice_words"].items():
        PRACTICE[group] = {ph: [] for ph in PHENOMENA}
        practiced = set(words.values())
        unpracticed = TEST_WORDS - practiced
        for ph in PHENOMENA:
            # ① 練習する本番の単語を含む文
            w = words.get(ph)
            if not w:                                    # 練習する単語がない現象は、練習文を作らない
                continue
            if w:
                best = None
                for norm, d in sents.items():
                    toks = norm.split()
                    if not usable(norm, d["text"]) or set(toks) & unpracticed or norm in used.get(group, ()):
                        continue
                    hits = [h for h in find_targets(toks) if h[0] == ph]
                    if any(h[1] == w for h in hits):
                        k = rank_key(d, len(hits))
                        if best is None or k < best[0]:
                            best = (k, norm, d)
                if best:
                    if not (best[2]["uk"] and best[2]["us"]):
                        print(f"注意：{group} の {ph}（{w}）は、英米どちらの話者も読んでいる練習文がないので、片方だけの文を使います")
                    add(group, ph, "p", best[2]["text"], best[2], word=w)
                else:
                    add(group, ph, "p", ITEMS["fallback"]["practiced"][w], None, word=w)
            # ② 本番にない同じ音の単語を含む文（items.json に fixed_other があれば、その文を使う）
            if ph in ITEMS.get("fixed_other", {}):
                for text in ITEMS["fixed_other"][ph]:
                    d = sents.get(normalize(text))
                    add(group, ph, "o", d["text"] if d else text, d)
            elif TEST_WORDS_BY_PH.get(ph):
                cand = []
                for norm, d in sents.items():
                    toks = norm.split()
                    if not usable(norm, d["text"]) or set(toks) & TEST_WORDS or norm in used.get(group, ()):
                        continue
                    hits = [h for h in find_targets(toks) if h[0] == ph]
                    if hits:
                        cand.append((rank_key(d, len(hits)), norm, d))
                cand.sort(key=lambda c: c[0])
                picked = [c for c in cand[:ITEMS["n_other"]]]
                if picked:
                    for _, norm, d in picked:
                        if not (d["uk"] and d["us"]):
                            print(f"注意：{group} の {ph} の②は、英米どちらの話者も読んでいる練習文がないので、片方だけの文を使います")
                        add(group, ph, "o", d["text"], d)
                else:
                    for text in ITEMS["fallback"]["other"].get(ph, [])[:ITEMS["n_other"]]:
                        add(group, ph, "o", text, None)

    for group in PRACTICE:
        for ph, lst in PRACTICE[group].items():
            for it in lst:
                r = REFS[it["id"]]
                print(f"練習文 {it['id']}（英 {len(r['uk'])}・米 {len(r['us'])}）："
                      f"{it['text']}　対象語：{', '.join(t['w'] for t in it['targets'])}")


# ================================================================
# 保存
# ================================================================
SAVE_DIR.mkdir(exist_ok=True)
LOG_LOCK = threading.Lock()


def append_jsonl(name, obj):
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_LOCK, open(SAVE_DIR / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ================================================================
# HTTP サーバー
# ================================================================
class Handler(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/api/health":
            return self._json(200, {"ok": True, "mock": MOCK})
        if u.path == "/api/items":
            refs = {sid: {a: len(v) for a, v in d.items()} for sid, d in REFS.items()}
            return self._json(200, {
                "phenomena": PHENOMENA, "names": ITEMS["names"], "tips": ITEMS["tips"],
                "test": TEST, "test_words": TEST_WORDS_BY_PH,
                "practice_words": ITEMS["practice_words"], "practice": PRACTICE, "refs": refs})
        if u.path == "/api/ref":
            try:
                f = REFS[q["item"]][q["accent"]][int(q["n"])]
            except (KeyError, ValueError, IndexError):
                return self._json(404, {"ok": False, "error": "お手本がありません"})
            data = f.read_bytes()
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "audio/flac")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            if u.path == "/api/score":
                return self._json(200, self.handle_score(q, body))
            if u.path == "/api/log":
                pid = q.get("pid", "")
                if not NAME_RE.match(pid):
                    raise ValueError("ID が正しくありません")
                append_jsonl("events.jsonl", {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": pid,
                                              "event": json.loads(body.decode("utf-8"))})
                return self._json(200, {"ok": True})
            return self._json(404, {"ok": False, "error": "not found"})
        except Exception as e:                       # 画面にエラーの内容を返す（サーバーは止めない）
            print("エラー:", repr(e))
            return self._json(400, {"ok": False, "error": str(e)})

    def handle_score(self, q, body):
        pid, target, stage, iid = q.get("pid", ""), q.get("target", ""), q.get("stage", ""), q.get("item", "")
        attempt = int(q.get("attempt", "1"))
        group = q.get("group", "")
        if not NAME_RE.match(pid):
            raise ValueError("ID が正しくありません")
        if target not in ("uk", "us") or stage not in STAGES or iid not in ITEM_BY_ID or group not in ("", "A", "B"):
            raise ValueError("target / stage / item が正しくありません")
        item = ITEM_BY_ID[iid]
        x, sr = read_wav(body)
        if len(x) < sr * 0.5:
            raise ValueError("録音が短すぎます")

        stamp = time.strftime("%Y%m%d-%H%M%S")
        folder = SAVE_DIR / pid
        folder.mkdir(parents=True, exist_ok=True)
        wav_name = f"{stage}_{iid}_a{attempt}_{stamp}.wav"
        (folder / wav_name).write_bytes(body)

        t0 = time.time()
        with LOCK:
            words = score_recording(item, x, sr, target)
        sec = time.time() - t0
        rec = {"time": stamp, "pid": pid, "group": group, "target": target, "stage": stage, "item": iid, "attempt": attempt,
               "wav": f"{pid}/{wav_name}", "sec": round(sec, 2), "words": words}
        append_jsonl("results.jsonl", rec)
        print(f"{pid} {stage} {iid} #{attempt}：{sec:.1f} 秒  " +
              " ".join(f"{w['w']}={'-' if w['score'] is None else round(np.mean(list(w['score'].values())) * 100)}"
                       for w in words))
        return {"ok": True, **rec}

    def log_message(self, fmt, *args):             # アクセスのたびの表示は出さない
        pass


if __name__ == "__main__":
    for s_ in TEST:
        print(f"本番 {s_['id']}：対象語 {', '.join(t['w'] + '(' + '・'.join(t['ph']) + ')' for t in s_['targets'])}")
    build_practice()
    spot_words = sorted({(t["w"], t["ph"][0]) for it_ in ITEM_BY_ID.values() for t in it_["targets"]
                         if len(t["ph"]) == 1 and t["ph"][0] in SPOT_PHONES})
    print("「この音」を指す単語（[ ] が画面で太字にする所）：" + " ".join(mark_letters(w, ph) for w, ph in spot_words))
    print(f"保存先：{SAVE_DIR}")
    print(f"モデル：{MODEL}（{MODEL_NAME}）{RESULT_DIR}")
    print(f"サーバーを起動しました：http://localhost:{PORT}" + ("　【MOCK：試運転】" if MOCK else ""))
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
