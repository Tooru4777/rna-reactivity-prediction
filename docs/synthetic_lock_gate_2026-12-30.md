# 合成資料：正式數字門檻與 lock／gate 依賴演練

日期：2026-12-30。本輪驗證凍結的樣本、assay、群數門檻，並重讀原件檢查 cohort lock 的依賴鏈。這是**合成專用、正式 target 存取前的工程演練**，不是 production access gate；真實歷史、來源核定、模型／feature 依賴與 evaluator 仍未完成，正式測試維持 **NO-GO**。

## 門檻從成員重新計數

[新元件](../src/synthetic_lock_gate.py)不採信外部自填的總數或通過旗標，而是從 selected members、原始 profile keys 與 canonical assignments 計數。

| 條件 | 固定規則 | 驗證案例 |
|---|---|---|
| 樣本數 | 恰好 1,000 條不同 RNA。 | 999、1,001 或重複成員均停止。 |
| assay | 2A3／DMS 各至少 100 條不同 RNA。 | 只有 99 條時，即使同一 RNA 有數百筆重複 profiles 也停止；兩種 assay 均測試。 |
| 群數 | 至少 100 個完整 canonical clusters。 | 100 群可通過；99 群不能改門檻、重新分配或換成員補救。 |
| profiles | 每個成員至少有合格 profile；來源 SHA／ordinal 不重複。 | 重複 ID／assay 的不同原始列可保留；重複 profile key、缺 profile、來源不符、未知 assay 停止。 |
| assignments | 恰好覆蓋全部成員，群 ID 符合尾端 LF 定義。 | 缺成員、未知或錯誤 cluster ID 不能靠自填群數掩蓋。 |

這些是可分析性操作門檻，不是 power analysis 或模型優越性的證明。

## lock 的十個必要 artifact 與依賴

lock 使用 canonical JSON 與外部指定 SHA，不能覆寫既有 lock。每個 artifact 記錄相對路徑、實際 bytes 大小及 SHA；依賴邊另外綁定上游 SHA。

| Artifact | 直接依賴 |
|---|---|
| 協定 | 固定協定 SHA。 |
| 凍結決策 | 協定；固定決策 SHA。 |
| source CSV、development roster | 凍結決策。 |
| fixture history registry | development roster；逐 run 成員、輸入指紋、完整／reviewed 狀態及未決清單。 |
| 雙向排除 bundle | source、development、history、凍結決策。 |
| selection | source、development、history、排除 bundle、凍結決策。 |
| all-vs-all bundle | selection、凍結決策。 |
| clusters | selection、all-vs-all bundle。 |
| 八方向 boundary bundle | selection、development、history、凍結決策。 |

gate 先核對外部 lock SHA、完整角色／依賴邊、所有原件與固定研究決策，再檢查 fixture history。history 未核定時，在 metadata 解析之前停止；全檔 bytes 雜湊不等於解析 targets。之後從原始 source 與搜尋證據重建 selection、clusters，逐 byte 比對鎖定結果，重算門檻，最後重驗八個邊界方向。巢狀 FASTA／TSV／logs 與實際命令也會重驗，不是只核對最外層 JSON。

缺檔、null SHA、漏掉 history 邊、過期依賴、循環／多餘邊、來源／成員／profiles 變動、搜尋方向不完整、非零 exit、timeout、OOM 或 boundary hit 均停止。即使故意更新 artifact 自身與 lock 的 SHA，也不能把仍不相符的 selection／cluster 內容當作通過。

## 實際合成驗收與失敗案例

[runner](../experiments/check_synthetic_lock_gate.py)內部產生全部資料，CLI 只有 frozen binary 與新輸出目錄；沒有外部競賽 source、調整門檻或解鎖選項。最終實跑凍結 MMseqs2 的 11 個搜尋：排除 2、all-vs-all 1、boundary 8。

正案例包含 1,103 筆來源列，選出 1,000 條 RNA、1,101 筆 profiles；2A3 有 1,000 條不同 RNA，DMS 恰有 100 條，得到 1,000 個 singleton clusters。十個 artifact、八個邊界方向及全部依賴重驗通過。dummy reactivity 欄是不可轉成數字的文字，本輪未解析它，因此不能據此宣稱 target schema 已可評分。

模擬未決 history 被拒絕為 `HISTORY_UNRESOLVED`；即使正案例通過，正式存取請求仍被拒絕為 `SYNTHETIC_ONLY_NO_FORMAL_ACCESS`。fixture registry 的 complete／reviewed 旗標只模擬內部已知資料，**沒有核定真實歷史，也沒有結清既有十個未決版本**。

Windows 重新驗證 Linux 的同一份 lock、所有依賴與 gate，結果 JSON bytes 完全一致，且再次確認上述兩種拒絕。[公開收據](synthetic_lock_gate_validation_2026-12-30.json)保存最終程式、lock、結果、門檻與開發執行狀態的指紋；原始 source、FASTA、TSV、logs 及 lock 留在 ignored outputs。

開發中曾出現 lock 輸出路徑錯誤，gate 因 artifact 改變而拒絕。已修正並加入 lock 不覆寫、建立 lock 不改上游 bytes 的回歸檢查；該次被拒絕的原件保留，沒有當作通過證據。

新增 **52 項測試**，相關本機測試 **168 項通過**，編譯檢查通過。涵蓋每個必要檔案缺漏、來源／外部 pin 變動、history 未決時不解析 metadata、三種搜尋依賴的錯誤傳播、巢狀結果損壞，以及數字邊界與正式存取必須拒絕等。

```bash
python -m experiments.check_synthetic_lock_gate --binary /path/to/frozen/mmseqs-avx2 --output outputs/synthetic-lock-gate-new
python -m pytest tests/test_synthetic_lock_gate.py tests/test_synthetic_test_clusters.py tests/test_cohort_selection_fixture.py tests/test_final_test_search_receipts.py tests/test_final_test_metadata.py tests/test_mmseqs_clustering.py tests/test_similarity_splitting.py -q
```

## 保留的界線

成功只回報 `synthetic_dependency_checks_passed=true`。`history_complete`、`eligible_final_manifest_created`、`production_access_gate_implemented`、`final_test_access_allowed` 仍全部為 false；`require_formal_test_access` 不接受任何合成成功結果作為正式授權。

這檢查 cohort artifact 的一致性，不是證明執行誠實、審核人員未看過 targets 或所有歷史都已完整。實際 checkpoint／features、target schema、計分與 bootstrap 依賴尚未核定，沒有從舊 `final-eval` 分支移除鎖定。全量記憶體／效能也未認證。

下一步需依凍結規則補固定模型／feature 依賴與評分／bootstrap 的 fixture 驗證，再考慮真正的 production gate；真實歷史沒有新原件時繼續保留未決。
