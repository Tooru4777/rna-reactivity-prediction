# 合成資料：metadata、排除聯集與排序串接

日期：2026-12-30。本輪把已測過的 metadata scanner 與雙向搜尋收據接起來，驗證 exact exclusion、命中聯集、凍結排序規則及原始 profile 位置。這是合成 fixture 的工程元件，正式測試仍為 **NO-GO**。

## 元件的輸入與行為

[串接元件](../src/cohort_selection_fixture.py)重新讀取來源並驗證指定 SHA／大小，只解析 `sequence`、`sequence_id`、`experiment_type`、`SN_filter`。每筆合格 profile 仍有原始 0-based data-row ordinal，不含 header。

它從全部合格 profiles 去重得到 RNA 候選池，再自行生成預期 FASTA bytes／SHA，與外部指定的完整雙向收據核對。搜尋必須涵蓋全部 metadata-eligible candidates 與指定 development roster；只有子集合的搜尋不能冒充完整候選池。搜尋範圍也保留 exact 成員，以核對完整候選池證據；最後選樣才用 exact exclusion 與搜尋排除聯集共同移除成員。

排序固定使用凍結協定的兩個 keys：

1. `sha256(UTF8("rna-final-2026-11-08-v1\n20261108\n" + sequence))`
2. `sha256(UTF8(sequence))`

其中 `\n` 是 LF byte。排序後取 fixture 明確指定的少量成員，不依 CSV 順序、target 大小、缺值比例或預測難度挑選。候選不足即停止，不補入被排除的 RNA、不改門檻。此處的 `synthetic_take` 不是修改正式設計的 1,000 條規則。

入選後保留該 RNA 的所有合格 profiles，按來源列位置輸出；同 sequence／assay／ID 的不同原始列仍是不同紀錄。每筆輸出包含來源 SHA 與 row ordinal，可區別重複 ID。SN_filter 仍是來源提供的量測品質資格，不能稱為完全不依賴量測資訊的抽樣。

## 實際合成驗收

[驗收 runner](../experiments/check_synthetic_cohort_selection.py)內部產生 fixture，CLI 只有工具與輸出路徑選項，沒有外部競賽 source 選項。它使用三條獨立 survivor RNA、一條 development RNA 及兩條只改一個位置的近鄰，另加重複 profiles 與資格不合的列。reactivity／reactivity_error 欄故意放入不可轉成數字的文字。

| 階段 | 實際結果 |
|---|---|
| 原始 CSV | 14 筆資料列。 |
| metadata 資格 | 9 筆合格 profiles、6 條不同 RNA。 |
| 凍結 MMseqs2 | 實際執行兩個排除方向，各回傳 3 hits。版本及 binary SHA 吻合。 |
| exact exclusion | 1 條。 |
| 雙向搜尋排除聯集 | 3 條，含上述 exact RNA；兩類重疊 1 條，因此總共排除 3 條。 |
| fixture 入選 | 3 條 RNA、全部 6 筆合格 profiles，沒有因重複 ID／assay 而去重。 |
| 原始位置 | `2, 3, 4, 5, 7, 9`；SN_filter=0、未知 assay、非 ACGU、過長與空序列未入選。 |

原始搜尋與收據在 Linux 產生；另在 Windows 從固定 seed 重建來源 bytes，再重跑 metadata／收據／排序串接，完整 selection JSON bytes 與 Linux 完全相同。公開[驗收收據](synthetic_cohort_selection_validation_2026-12-30.json)記錄來源、程式、搜尋及 selection 的指紋與兩邊實際環境版本；原始 CSV、FASTA、TSV、完整 argv 及 selection 留在 ignored outputs。

新增 **15 項測試**，本輪相關本機測試共 **73 項通過**。包括反向單獨命中的排除聯集、exact／search 重疊不重算、全部重複 profiles 保留、CSV 重排只改 ordinal 而不改 RNA 排名、改變 toy target 文字不影響選樣、子集合搜尋不能冒充全池、缺反向／來源不符／候選不足時停止。變更來源 bytes 的測試會給該 toy 來源新的明確 SHA，不代表正式固定快照可以自動換 SHA。

```bash
python -m experiments.check_synthetic_cohort_selection --binary /path/to/frozen/mmseqs-avx2 --output outputs/synthetic-cohort-selection-new
python -m pytest tests/test_cohort_selection_fixture.py tests/test_final_test_search_receipts.py tests/test_final_test_metadata.py -q
```

需在可執行凍結 Linux binary 的環境替換工具路徑，使用新輸出目錄。本次工具環境使用 pandas 2.3.3／NumPy 2.2.5；跨平台重驗的實際版本另存收據。

## 仍待完成的項目

結果固定標示 `history_complete=false`、`formal_size_and_cluster_floors_checked=false`、`eligible_final_manifest_created=false`、`final_test_access_allowed=false`。本輪沒有驗證真實完整 E、正式 1,000 條與 assay floor，沒有正式 member manifest、cluster assignments 或解鎖。

metadata、FASTA、TSV 及 ledger 目前仍按小型資料在記憶體處理，沒有全量效能保證。下一步是在合成資料驗證 all-vs-all hits 的 connected components 與 singleton；canonical cluster ID 須依凍結協定，對排序後每個 member digest 各加 LF 再計算 SHA。之後才能串接 cluster floor／lock 與完整依賴驗證。固定權重 evaluator 與指定 bootstrap 也仍未完成。

同日後續：上述 all-vs-all、connected components 與 singleton 已完成合成驗收，且六筆 profiles 均保留，見[群集筆記](synthetic_test_clusters_2026-12-30.md)。正式 floor／lock 與完整歷史依然未核定。
