# accent-recorder

英語の発音練習（イギリス寄り・アメリカ寄り）の実験用ページとサーバー。

| ファイル | 役割 |
|---|---|
| `index.html` | 協力者が使う画面（GitHub Pages で公開）。目標を選ぶ → 本番の文を読む → 結果 → 練習 → 同じ文をもう一度読む → 比較 |
| `server/server.py` | 自分の PC で動かすサーバー。録音を受け取り、MFA → WavLM Large → 単語単位モデル（5 fold の平均）で、7 つの発音項目を判定して返す。録音と結果を `server/collected/` に保存する |
| `server/items.json` | 本番の文、学習した単語のリスト（train_vocab）、グループごとに練習する単語。対象語はサーバーが find_targets と同じ規則で自動で決める |
| `record.html` | 録音だけ集めるページ（前の版。いつも通り／アメリカ風／イギリス風） |

### 2026_1214 の変更（2）：「あなたの発音」（どの音がずれているかを指す）

- サーバーが、対象語ごとに MFA の音素の区間（`phones`）と、音ごとの効き方・指す音（`sound`）も返すようにした（`results.jsonl` にも残る）
  - 音ごとの効き方：その音のフレームを attention pooling から外して判定し直したとき、米っぽさ（ロジット）がどれだけ変わるか（`sound_effects`）
  - 指す決まり（`sound_info`）：目標がイギリスのとき、一番米寄りにしている音が、その項目の音（`SPOT_PHONES`）なら指す。s や n など、ほかの音が一番なら指さない
  - 指すのは BATH・LOT・R・CLOTH・GOAT だけ。VCTK の米の話者で、一番米寄りにしている音がその項目の音だった割合が 81〜97%（でたらめなら 30〜48%）。T は 37%（でたらめ 24%）で外れ、YOD は確かめられなかったので指さない。目標がアメリカのときも指さない
- 練習の画面に「あなたの発音」を出す（**2026_1215 から、練習する 2 つの音の両方**。協力者が少ないので、全員が両方の音で使えるようにした。index.html の `PERSONAL` で切り替えられる：`"all"`・`"split"`（片方だけに出して比べる。ID の数字が偶数なら目標から一番遠い音、奇数なら 2 番目の音）・`"none"`）
  - 目標から遠かった単語と、そのどの音がずれているか（例：ask の **a** がアメリカ英語寄り）。自分の録音から、その音だけ・その単語だけを鳴らせる。直し方（コツ）も続けて出す
  - 自分の録音で、目標に一番近かった単語（その音）を「良い例」として鳴らせる
  - どの音に出したかは `events.jsonl` の `plan` の `personal`（リスト）、再生は `you_play` に残る
  - 録音の再生はブラウザの中だけ（保存しないので、ページを開き直す前の録音は聞けない）

### 2026_1214 の変更

- 発音項目を 7 つにした：今までの 5 つに、GOAT（go, know の「オウ」）と CLOTH（long, off の o）を足した
  - よく使う英単語 5,000 語の辞書の比べで、英米差の大きい順の上位 7 つ（どれも 2.5% 以上。8 番目以降は 1.5% 以下）
- モデルを、7 項目で学習した **WavLM Large** のモデル（`target_att_w_per_phenomenon_m0_large_k13_v3`）に替えた
  - 学習と同じ前処理：波形を平均 0・分散 1 にしてから入れる／25 層のうち 0, 2, 4, …, 24 の 13 層を使う
  - Large の判定が遅すぎるときは、`set MODEL=base` で WavLM Base+ の 7 項目のモデル（`target_att_w_per_phenomenon_m0_v3`）に切り替えられる
  - 1 回の判定にかかった秒数は、サーバーの画面と `results.jsonl` の `sec` に出る
- `train_vocab` を、7 項目で選び直した対象語のうち、発音項目を 1 つだけ含む 226 語にした（5 項目の 180 語はそのまま。GOAT 32 語・CLOTH 14 語を足した）
- 本番の文を 29 文にした：GOAT・CLOTH の判定する単語が 6 語以上になるように、1130 と同じルールで VCTK の文を 7 文足した（s24〜s30）
- GOAT・CLOTH も練習の対象にした。A の練習する単語は、ほかの音と同じく Stella・Rainbow の文から：GOAT は home、CLOTH は long
  （no は本番の know と同じ発音なので、練習していない単語との比べのために使わない）
- YOD も練習の対象にした（1130 では正解率 0.70 で不安定だったので参考にしていた。WavLM Large で 0.763 になり、GOAT の 0.752 と同じくらいになったので、同じ基準にした）。A の練習する単語は during（new は本番の knew と同じ発音なので使わない）

### 2026_1130 の変更

- モデルを、辞書のルールで選び直した対象語（発音項目を 1 つだけ含む 180 語）で学習したもの（`target_att_w_per_phenomenon_m0_v2`）に替えた。`train_vocab` も同じ 180 語
- 本番の文：前の 8 文から、判定する単語がない文（The rainbow is a division…）を外し、VCTK の文から、英米どちらの話者も読んでいる文を 15 文、ルールで足した（22 文）。どの発音項目も、判定する単語が 6 語以上ある。どの文にも英米の母語話者の録音があるので、判定が正しく分かれるかを確かめられる
- YOD は判定が不安定（正解率 0.70）なので、練習の対象にしない。結果は「参考」として表示する
- グループ B の T の練習する単語を、beautiful（新しいリストにない）から waiting に替えた（本番の T の単語で、little の次に学習データに多い）
- 練習文も、英米どちらの話者も読んでいる文を使う（ないときだけ片方の文を使い、起動時に「注意」と出す）。固有名詞を含む文は使わない
- 進むたびに、協力者のブラウザに途中の状態を自動で保存する。同じ端末・同じブラウザで同じ ID を入れると、続きから再開できる。再開したとき・やり直したときは、何分空いたかを `events.jsonl` に `resume` / `restart` として残す

## 1. サーバーの設定（最初の 1 回）

`server/server.py` の「設定」を自分の環境に合わせる。

- `DATA_PATH`：学習の結果（`word_wavlm_data/results/…`）がある所。使うモデルの結果フォルダ（`model_fold0.pt`〜`model_fold4.pt` がある所）は、`MODELS` に書いてある
- `MODEL`：何も指定しなければ `large`（WavLM Large）。`set MODEL=base` で WavLM Base+
- `VCTK_DIR`：練習文のお手本（VCTK の母語話者の音声）を探す所
- `MFA_CMD`・`MFA_DICT`・`MFA_ACOUSTIC`：**学習データを作ったときと同じ** MFA の辞書と音響モデル
  - MFA が conda の環境に入っているなら、例：`MFA_CMD = ["conda", "run", "-n", "aligner", "mfa"]`

追加のインストールはいらない（torch・transformers・librosa は学習の環境のものを使う。サーバーは Python の標準ライブラリで動く）。

## 2. 試運転（モデルも MFA も使わない）

```
cd server
set MOCK=1          （Windows のコマンドプロンプト。PowerShell なら $env:MOCK="1"）
python server.py
```

ブラウザで `index.html` を開く（`?server=http://localhost:8000` は省略できる）。判定の数字は適当なので、画面の流れの確認だけに使う。

## 3. 本番

```
cd server
python server.py
```

`サーバーを起動しました` と出たら準備完了。1 回の判定に、MFA の分で数秒〜十数秒かかる。

### 離れた協力者に使ってもらうとき

別のターミナルで（[cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) を入れておく）：

```
cloudflared tunnel --url http://localhost:8000
```

表示された `https://xxxx.trycloudflare.com` を使って、協力者にこのリンクを送る：

```
https://dangeroushunter-dotcom.github.io/accent-recorder/?server=https://xxxx.trycloudflare.com&id=p01
```

- 実験の間は PC とサーバーとトンネルをつけたままにする
- トンネルの URL は起動のたびに変わる
- GitHub Pages は、リポジトリの Settings → Pages で `main` ブランチを公開しておく

## 実験のしくみ

- 協力者は全員グループ A（2026_1201 から。協力者が少ないので、A・B で練習する単語を入れ替えるのをやめた）
  - 同じ音を練習する人は、全員同じ単語（items.json の `practice_words` の A）・同じ文で練習する
  - items.json の B の設定は残してあるが、使わない（index.html の `groupOf` が常に A を返す）
- 練習文は、サーバーが起動したときに VCTK から自動で選ぶ（起動時に一覧が表示される）
  - ① 練習する本番の単語を含む文 ／ ② 本番にない同じ音の単語を含む文
- 最後の画面と `events.jsonl` に、「練習した単語」「練習していない単語」「練習していない音」ごとの変化を出す

## 4. 集まるデータ（`server/collected/`）

- `<ID>/<stage>_<item>_a<回数>_<日時>.wav`：録音そのもの（stage は pre / practice / post）
- `results.jsonl`：1 回の録音ごとに 1 行。対象語ごとの区間（MFA）、P(米)、目標への近さ、音素の区間（`phones`）、音ごとの効き方と指した音（`sound`）
- `events.jsonl`：開始、練習の計画（「あなたの発音」を出した音 `personal`）、お手本や自分の録音の再生（`you_play`）、終了などの記録

## 文の出典

- The Rainbow Passage（Fairbanks, 1960）
- Speech Accent Archive の文（Weinberger, George Mason University）
- VCTK コーパス（CSTR, University of Edinburgh, ODC-BY 1.0）
