# 合成資料：群集、singleton 與 cluster ID 驗證

日期：2026-12-30。完成新測試協定所需的 all-vs-all 收據驗證與 connected components 元件，並串接前階段合成選樣。正式歷史、樣本／assay／cluster floor、lock／gate 與計分仍未完成，正式測試維持 **NO-GO**。

## 已實作的規則

[搜尋收據元件](../src/final_test_search_receipts.py)新增 `clustering` 類型，只接受同一份完整 test FASTA 的 test→test 搜尋；工具版本、binary SHA、固定參數、原始 TSV／logs、執行狀態及外部輸入指紋仍逐項核對。群內 hits 用來建圖，不套用邊界模式的「必須零 hit」規則，也不轉成排除 ledger。原有排除與八方向邊界規則保留。

[群集元件](../src/synthetic_test_clusters.py)先為完整成員清單建立節點，再加入任一方向的合法 nonself hit 作無向邊，取 connected components。self-hit 不把不同 RNA 連在一起；沒有 nonself edge、甚至沒有出現在 TSV 的成員，仍保留為 singleton。不能只從 hits 推測完整成員清單。

每群 ID 嚴格依凍結協定計算：排序完整 member sequence digests，每個 digest 各加一個 LF，包括最後一個，再串接 UTF-8 bytes 計算 SHA-256。群的代表序列、輸入順序、hit 方向、重複邊及 self-hits 不改變群 ID。原始開發 helper 使用不同的尾端 LF 定義；本輪沒有改寫該 helper 或舊結果。

## 凍結 MMseqs2 的實際驗收

[驗收 runner](../experiments/check_synthetic_test_clusters.py)內部產生所有資料，使用凍結 `18-8cc5c+ds-1` 與指定 binary SHA。最終執行共四次搜尋：前階段選樣的兩個排除方向，加上以下兩個 all-vs-all 搜尋。

| 案例 | 原始 hits 與邊 | 群集結果 |
|---|---|---|
| 串接前階段的 3 條入選合成 RNA | 3 個 self-hits，沒有 nonself edge。 | 3 群，全部為 singleton；6 筆入選 profiles 完整保留，selection SHA 未變。 |
| 獨立正控制：A、B、C 與另一條 RNA | 8 個 raw hits，含 4 個 self-hits；非自身無向邊為 A–B、B–C，沒有 A–C 直接 hit。 | A／B／C 形成一個 3 成員連通群，另一條為 singleton；共 2 群，大小分布為 3 與 1。 |

這確認 connected components 不要求群內每一對都有直接 hit。正控制與入選 fixture 是不同案例，沒有為了湊群數而把正控制補進入選集，也沒有改 seed、門檻或替換入選成員。此結果只描述指定搜尋程序，不宣稱能完整辨識所有生物家族或普遍 homology-free。

原始搜尋在 Linux 執行；Windows 從固定合成規則重新產生成員、重驗原始收據並建立群集，兩個案例的 cluster JSON bytes 皆與 Linux 相同。6 筆 profile 的 cluster mapping 也完全相同；另用獨立的 LF 參考式核對群 ID。[公開驗收收據](synthetic_test_cluster_validation_2026-12-30.json)記錄程式、bundle、cluster 與 profile mapping 指紋。原始 FASTA、TSV、logs、工具本體及 selected profiles 留在 ignored outputs。

最終 runner 也保存前階段 stdout。先前開發執行的原件保留，兩次各四搜尋；公開收據以最終實作的執行為驗收依據。

## 測試與重現

新增 **22 項測試**，本輪相關本機測試 **116 項通過**，編譯檢查通過。涵蓋單向／傳遞連通性、孤立節點、空或只有 self-hit 的結果、方向與順序不變性、尾端 LF、缺成員／重複成員／未知 ID、子集合不能冒充完整輸入、損壞 TSV、錯誤命令與未解除鎖定等。

```bash
python -m experiments.check_synthetic_test_clusters --binary /path/to/frozen/mmseqs-avx2 --output outputs/synthetic-test-clusters-new
python -m pytest tests/test_synthetic_test_clusters.py tests/test_cohort_selection_fixture.py tests/test_final_test_search_receipts.py tests/test_final_test_metadata.py tests/test_mmseqs_clustering.py tests/test_similarity_splitting.py -q
```

需在能執行凍結 Linux binary 的環境替換路徑，使用新輸出目錄；沒有競賽 source 或改研究門檻的 CLI 選項。

## 界線與下一步

每條入選 RNA 恰有一個 cluster assignment；同一 RNA 的重複 profiles 對應相同群，保留全部來源 SHA／row ordinals。cluster assignment 的 JSON artifact SHA 與單一 cluster ID 是不同 hash 定義，收據分開記錄，沒有拿來填入凍結清單的 pending artifacts。

結果固定為 `history_complete=false`、`formal_size_and_cluster_floors_checked=false`、`eligible_final_manifest_created=false`、`final_test_access_allowed=false`。3 群或 2 群都不能算通過正式最低 100 群的要求，也不能用小型 fixture 取代正式 1,000 條與 assay floor。沒有建立真正的獨立 cohort、lock、存取 gate、模型評估或 bootstrap。

目前仍是記憶體內的小型工程驗證，未認證全量效能。下一步可驗證正式樣本／assay／cluster 最低門檻的失敗行為與鎖定依賴；歷史缺件沒有新原件時保留未決，不再重複相同備份搜尋。

同日後續：上述數字門檻與 cohort lock 依賴已完成合成演練，見[門檻／gate 筆記](synthetic_lock_gate_2026-12-30.md)；正式存取仍拒絕，真實歷史與模型／feature／evaluator 依賴沒有自動核定。
