# 任意のエージェントに比較結果を相談する

学習担当者が候補の比較理由を確認したいとき、設計者が外部計算の条件を絞りたいときに使う。集計の抽出はローカルで実行できる。学習・推論・物理評価・探索には不要で、通常の操作だけでも元の集計を確認できる。

直接解には学習回数がありません。新しい検証集計では `training` に学習方式が入り、反復した候補だけ `epoch` が付きます。過去の集計は記録された値を使います。探索の例に単独比較できない変更があるときは、その数と組での入力差、案全体の識別可否を示します。比較不能の理由と設計変数名は元の集計で確認できます。

## まず相談に使う範囲を確認する

下記のパスを学習または探索で作成した `summary.json` に置換する。Python の実行例では外部への通信は行わない。

```python
from pathlib import Path
import json
from pl_field import briefing

summary = json.loads(Path("run/summary.json").read_text(encoding="utf-8"))
question = "選定したモデルが他のモデルより大きく外す量は何か。追加試験を一つ挙げてほしい。"
packet = briefing(summary, question)
print(json.dumps(packet, ensure_ascii=False, indent=2))
```

| 対象 | 相談資料に含む情報 | 判定への使い方 |
|---|---|---|
| 訓練のみ `training` | 訓練件数、候補別の種類・特徴・学習方式・最終 epoch | `train_only: true` で検証・選定を省いたため、精度や優劣は未確認。候補を指定して予測し、独立した参照で `score` を行う |
| 学習結果 `validation` | 候補別の `features`、選定時点、スコア、量別の誤差と単位、未達条件 `unmet` | `metrics` と選定時の `tradeoffs` は全検証域。選定用マスクを使った場合は `selection_rmse` で対象領域の誤差を確認する。`selected` が null なら候補別に未達条件を読む。差の有意性や原因はこの集計だけから決められない |
| 探索結果 `design` | 判定別件数、選定案、パレート前線の先頭最大5件、外挿の先頭例、制約別の境界近傍例。それぞれの換算した目的値、実単位での最悪値、余裕、外挿項目 | `near_limit` は各制約で余裕の絶対値が最小の案を抜き出す。マイナス側の違反も対象となる。単位や計算式は探索設定と照合し、採否は独立の計算で確かめる |

観測量を選定条件にした場合の `observation_errors` には単位、完全なケースの最大絶対誤差、計算できなかったケース数、許容値 `limit` を含めます。`validation` の `selection_masks` は領域の出所、候補別の `selection_scales` は原単位の分母。探索の `model` が `selected` と違う場合や未選定（null）は調査用とする。旧結果の記録がない項目は不明。`partial_example` は観測不足の一例で、`complete` は採点に必要な観測が揃ったかを示す。`worst` の `margin_upper_bound` は余裕の上限で、負なら違反が確定する。こうした片側の値は `near_limit` から除く。

探索が `train_only: true` の候補を使った場合、予測による順位は付かない。`unvalidated` の案があれば先頭の1例を含め、予測した制約適否を `feasibility` に示す。`physics_skipped: true` は探索時に物理残差の検算を省いた記録。

モデルの選定中は `validation` を使う。保留集合の評価資料、原データ、保存モデル、全設定を渡さない。質問文・特徴名・領域名・量名・単位・ID 等の文字列は指定されたまま含まれるため、扱ってよい内容かを確認する。入力は使用者が管理する公開操作の集計を想定する。

## 使用中の相談先へつなぐ

既存の相談先を利用する場合だけ `advise` を使う。引数の `ask` は上記の辞書1個を受け取り、提案文を返す関数。次はローカルの対話例。外部のクライアントを使う場合は `review` の代わりに、その環境で許可された関数を渡す。クライアントの通信や保存は利用者側で管理する。

```python
from pl_field import advise

def review(packet):
    print(json.dumps(packet, ensure_ascii=False, indent=2))
    return input("レビュー担当者の提案を入力してください > ")

advice = advise(summary, question, review)
print(advice["proposal"])
```

返り値の `briefing` は提案の根拠、`proposal` は回答文。採用する場合は利用者が比較条件や探索要求を変更し、通常の操作で別の出力先に実行する。提案を設定やコードとして実行する機能は持たない。相談を取りやめても集計・重み・選定結果はそのまま利用できる。
