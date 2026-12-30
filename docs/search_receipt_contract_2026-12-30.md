# 雙向相似性收據：合成資料工程驗證

日期：2026-12-30。依既有凍結協定完成搜尋收據的一個獨立驗證元件，並用凍結 MMseqs2 實際跑過合成資料。這不是正式資料的相似性稽核、完整 cohort builder 或最終存取 gate；正式測試仍為 **NO-GO**。

## 本輪完成範圍

[驗證元件](../src/final_test_search_receipts.py)重讀原件，核對收據與外部提供的 FASTA 指紋。固定採協定中的工具版本、執行檔 SHA、forward strand 與搜尋參數，包括每方向的 `--max-seqs=max(300, target sequence count)`。沒有改動凍結協定、模型或原始結果。

| 類型 | 必備方向 | 命中時的行為 |
|---|---|---|
| 排除搜尋 | candidates→development、development→candidates，兩個方向缺一不可。 | 每一個合法回傳 hit 都記入 ledger；排除 candidate 取兩方向聯集。 |
| 選定後邊界稽核 | test→development、development→test，加上 train／CV／test 的全部六個有向搜尋，共八方向。 | 任一合法 hit 都停止，不能以另一方向為零抵銷。 |

每份 bundle 使用 canonical JSON，外部傳入 bundle SHA。各方向綁定 query／target FASTA 的實際 bytes；FASTA 必須以 sequence SHA 作 ID、排序、單行非空 ACGU 序列、長度 1–206、LF 結尾，不能有重複或錯誤 ID。邊界模式亦核對 train／CV 屬於 development、train 與 CV 無 exact overlap、test 與 development 無 exact overlap。

每個命令保存完整 argv、狀態、整數 exit code、timeout 標記、stdout／stderr、原始 TSV、獨立暫存資料庫路徑及 fresh-database 標記。工具本體及版本查詢輸出都核對，檔案缺漏、bytes／SHA 不符、方向重複或不完整、參數變動、timeout、非零 exit、OOM 等明確異常均停止。空 TSV 只有在其他證據也完整成功時，才可判為零 hit。

TSV 每列必須有八欄、對應已知且方向正確的 IDs、有限且符合固定 filters 的 identity／coverage，以及與 FASTA 一致的正整數長度。未知 ID、NaN／infinity、門檻解讀不一致或異常列都停止，不略過後繼續。工具回傳的邊界 hit 不會因重新四捨五入而被忽略。

## 實際執行與驗證結果

[合成 runner](../experiments/check_synthetic_search_receipts.py)只生成三條 120 nt RNA，固定 seed=20261230，不開啟競賽資料、不解析 reactivity、不執行模型、不使用 GPU。輸出必須位於新的 ignored `outputs/` 子目錄，不覆寫既有證據，逐方向建立新搜尋工作區。

- 凍結 MMseqs2 `18-8cc5c+ds-1` 及執行檔 SHA 核對通過。
- 最終程式實際完成 10 個 directed searches：相同合成 RNA 的兩個排除方向各有 1 hit，ledger 的 candidate 聯集為 1 條；不同合成 RNA 的八個邊界方向均為 0 hit。
- 原始 Linux 執行產生的 bundles，另在 Windows 重新驗證；FASTA pins 從固定合成 seed 獨立重建，而不是只相信收據自填的指紋。
- 補強缺少 artifact record 與版本查詢 stdout／stderr 不得共用檔案的停止處理後，已用最終程式在新目錄全數重驗。三次各 10 搜尋，三份原件均保留；公開收據以最終程式那次為驗收依據。
- 新增 **47 項測試**，相關本機測試合計 **79 項通過**，編譯檢查通過。測試中的自訂假工具 pin 僅供 fixtures，結果會明列 `frozen_tool_pin_verified=false`；實際合成執行使用凍結 pin。

公開[工程驗收收據](synthetic_search_receipt_validation_2026-12-30.json)保存工具／程式／bundles 的指紋及方向計數。FASTA、完整 argv、TSV、工具本體、stdout／stderr 與暫存資料庫維持在 ignored outputs，沒有提交個人絕對路徑。

重現方式如下；需在可執行該凍結 Linux binary 的環境執行，替換工具路徑，輸出另取新名稱：

```bash
python -m experiments.check_synthetic_search_receipts --binary /path/to/frozen/mmseqs-avx2 --output outputs/synthetic-search-receipts-new
python -m pytest tests/test_final_test_search_receipts.py tests/test_final_test_metadata.py tests/test_mmseqs_clustering.py tests/test_similarity_splitting.py -q
```

## 界線與下一步

收據 SHA 證明「目前原件與宣告內容一致」，不能單靠它證明當時誠實執行、完整開發歷史、候選池完整或未曾看過 test。fresh-database 標記與路徑一致性也不能取代可信的執行來源。即使所有檢查通過，結果固定保留 `history_complete=false`、`final_test_access_allowed=false`。

本輪未驗證真實 candidate pool／E 的完整性、固定 V18 train／CV 成員身分、新 test 的資格及 1,000 條／assay floor；外部 FASTA pins 必須另由核定過的 metadata 與完整歷史產生。也未完成 test 內 all-vs-all connected components／singleton clusters、鎖定清單、最終存取 gate、固定 checkpoint evaluator 或指定 bootstrap。

目前驗證器按 artifact 讀入記憶體；僅驗證小型合成資料，沒有全量記憶體或執行時間保證。整合大候選池前仍需評估原始 TSV 的規模與串流處理。

下一個可驗收工程任務是在合成資料上串接 metadata 資格、exact exclusion 與雙向 ledger，核對固定排序及 profile ordinal 保留，再補 canonical test clusters。真實歷史未核定前，不產生 eligible final-test manifest，也不解除 `final-eval` 鎖定。V16 仍待新的原件，沒有重複先前相同的備份搜尋。

同日後續：上述 metadata／排除／排序／ordinal 串接已完成合成驗收，見[串接筆記](cohort_selection_fixture_2026-12-30.md)；canonical clusters 與正式流程依賴仍待補齊。
