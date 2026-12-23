from pathlib import Path
import json,ast
from collections import Counter,defaultdict
w=Path(__file__).resolve().parent
def groups(phase):
 d=json.loads((w/(phase+'.json')).read_text())
 result=defaultdict(Counter)
 for f,info in d.items():
  group=info["group"]
  area=f.split('/')[0]
  category=area
  if area=="src":
   category=("読込・特徴・前処理・core" if group[4:] in {"core","features","data","preprocessing"} else
       "モデル・学習" if group[4:] in {"models","train"} else
       "推論・評価・描画" if group[4:] in {"infer","eval","viz"} else "入口・実行・比較")
  if area=="tests":
   category=("支援専用ファイル" if not Path(f).name.startswith("test_") else
      "結合試験" if group.endswith("integration") else
      "スクリプト・実験の単体試験" if group in ("tests/experiments","tests/scripts") else "基盤単体試験")
  if area=="experiments" or area=="scripts": category=group
  values={k:info[k] for k in ("files","physical","code")}
  for key in set([category,area+" 計","総計"]):result[key].update(values)
 return result
before,after=groups("before"),groups("after")
rows=["| 区分 | ファイル数 前→後 | 物理行 前→後 | 実コード 前→後 | 実コード差 |","|---|---:|---:|---:|---:|"]
for k in ["入口・実行・比較","読込・特徴・前処理・core","モデル・学習","推論・評価・描画","src 計","基盤単体試験","結合試験","スクリプト・実験の単体試験","支援専用ファイル","tests 計","scripts/tools","scripts","scripts 計","experiments/foundation","experiments/gec_ccp","experiments/icp_stage4","experiments/conference","experiments 計","examples","external_tools","reports","総計"]:
 a,b=before[k],after[k]
 name={"scripts":"scripts のその他","examples":"利用例","external_tools":"自製変換ツール","reports":"報告用作図ソース"}.get(k,k)
 row=" | ".join(f"{a[m]:,} → {b[m]:,}" for m in ("files","physical","code"))
 rows.append(f"| {name} | {row} | {b['code']-a['code']:+,} |")
(w/"stats.md").write_text("\n".join(rows),encoding="utf-8")
print("\n".join(rows))
