# V12、V15、V16 成員與存取補核

核對日期：2026-12-29。原件保留於忽略提交的 `outputs/`；公開[稽核收據](v12_v15_v16_access_review_2026-12-29.json)記錄檔案與指定 Git blob 的指紋。沒有重跑模型、解析新測試 targets 或啟動 GPU 工作。

## 成員核對結果

| 版本 | 已核對結果 | 尚不能支持的結論 |
|---|---|---|
| V12 | 原始 run manifest 指定 OLD 來源的完整 SHA 及大小；以該來源的 sequence／SN_filter metadata 重建 1,000 條 RNA、1,820 份合格 profiles，全部指紋與原件相符。成員集合等於 V9／V10。 | 未重播 target 值或再次訓練；不能把歷史 held-out test 稱為現在的獨立測試。 |
| V15 | 從原始 similarity manifest 的 256 個完整 sequence SHA 找回全部序列，並核對 run manifest 的原始序列集合 SHA；來源、數量、sample seed 與 manifest 互相吻合。全部 256 條均屬 V17／V18 的已知集合。 | 原始 manifest 報告 445 份 profiles，本輪沒有用 corrected metadata 重新計算品質資格或重播 target／profile 值。 |
| V16 | 原始 log 與指定程式可確認存取與失敗階段。指定版本的 session-output API 完整分頁成功，檔案清單為空；manifest 在稽核成功後才寫出。 | 缺原始 source SHA、完整成員及暫存 FASTA／cluster 檔，**無法證實完整原始成員**。不能用新的重建結果補寫缺失的歷史指紋。 |

V15 的兩種 cohort SHA 定義不同：run manifest 是排序後「原始序列」以 LF 連接的 SHA；similarity manifest 是排序後「各序列 SHA」以 LF 連接的 SHA。兩者分別驗證，沒有把字面值不同誤判為資料不一致。

V15 的序列對照使用現有 OLD 檔作為字串目錄，只讀 `sequence` 欄；每條字串必須逐一符合原始 digest，完整集合再符合 run manifest。OLD 的 SN_filter 或 targets 沒有被當成 corrected 來源的資格或量測證據。這可恢復成員身分，不能證明未重新核對的 profiles 值。

V16 log 中的兩個截短序列指紋各能唯一對應一條已知 V18 RNA，僅屬部分佐證。相同 sample seed、樣本數、程式或兩條成員吻合，都不足以證明完整成員相同。

## 逐階段資料存取

| 階段 | V12 | V15 | V16 |
|---|---|---|---|
| 前置 metadata | 掃描全部 OLD 的 sequence／SN_filter。 | 掃描全部 corrected 來源的 sequence／SN_filter。 | 同左；原始 mounted 快照 SHA 未保存。 |
| targets 解析 | 第二次全來源掃描讀入所有欄位，之後才保留抽中的序列；含 reactivity_error 與稍後丟棄的列。 | manifest builder 與 runner 都在全來源 chunk 解析允許的 reactivity 欄，之後才篩選；loader 不讀 reactivity_error 值。 | manifest builder 同 V15，已越過解析與保留階段。 |
| 保留後用途 | 品質篩選後 1,000 條／1,820 份；特徵建立後進行 train、CV 及舊 test 評估。 | 256 條／原件報告 445 份；全部保留 profiles 的有限 target 數量參與 cluster 配置權重。 | 保留 profiles 先計算有限 target 數量並用於 cluster 配置，之後才到失敗的邊界稽核。 |
| 特徵、訓練與推論 | 建立 sequence／ViennaRNA 特徵；三個 seeds、random／grouped 實驗完成。 | runner 建立 MFE／結構控制特徵，執行 seed 42、一個 epoch、四種變體及三種切分。 | 稽核失敗後 wrapper 停止，未呼叫 runner；沒有進入神經模型或 runner 的 ViennaRNA 特徵階段。 |
| 分數與檢視證據 | CV 與歷史 test 分數、誤差輸出均屬開發曝露；不能排除舊 test 成員。 | CV 分數／誤差；原始 log 的 smoke audit 通過，啟動程式會拒絕非空 test 結果及 test 分數。**沒有 test 計分不等於 test target 資訊未被用於配置。** | `cv_to_test` qualifying hit 導致停止；沒有證據顯示進入模型分數或 prediction 計算。 |

「檔案解析」「有限值權重計算」「模型擬合」「預測／誤差輸出」在清冊中分開記錄。已核對程式與 log 能證明的執行範圍；不推測研究者當時逐一看過哪些輸出。全來源 chunk 中被解析、但未保留的 targets，仍須在完整歷史審核中明確決定分類，不能直接說全部來源都用於擬合，也不能默默忽略。

## 重現與驗證

下載指令僅取 manifest／split metadata；V15 原始 manifest 內有有限 target 權重的既有彙整資訊，本輪沒有重新讀取量測值。

```bash
kaggle kernels output tooru4777/rna-reactivity-grouped-ablation/12 -p outputs/history-recovery-v12/artifacts --file-pattern '(run_manifest|split_report|similarity_split_manifest)[.]json$' --quiet
kaggle kernels output tooru4777/rna-reactivity-grouped-ablation/15 -p outputs/history-recovery-v15/artifacts --file-pattern '(run_manifest|split_report|similarity_split_manifest)[.]json$' --quiet

python experiments/recover_development_membership.py --source ../tmp/rna-old-source/OLD/train_data.csv.zip --archives outputs/history-recovery-v12/artifacts/results --private-output outputs/exposure-recovery/v12-membership.private.json --receipt docs/v12_membership_recovery_2026-12-29.json
python -m experiments.recover_digest_membership --catalogue ../tmp/rna-old-source/OLD/train_data.csv.zip --run-manifest outputs/history-recovery-v15/artifacts/results/run_manifest.json --similarity-manifest outputs/history-recovery-v15/artifacts/similarity_split_manifest.json --private-output outputs/exposure-recovery/v15-membership.private.json --receipt docs/v15_membership_recovery_2026-12-29.json

python -m pytest tests/test_digest_membership.py tests/test_membership_recovery.py tests/test_final_test_metadata.py tests/test_data_source_audit.py -q
```

實際兩次恢復均成功，相關測試 **33 項通過**。digest 恢復工具會拒絕不完整對照、矛盾的來源／profiles metadata、錯誤的兩種集合指紋，且不覆寫既有恢復輸出；重跑請另取輸出檔名。既有本機完整測試的繪圖中止限制仍見[執行紀錄](execution_progress_2026-12-29.md)，本輪以相關本機測試及更新提交的 CI 分別驗證。

- [V12 恢復收據](v12_membership_recovery_2026-12-29.json)
- [V15 恢復收據](v15_membership_recovery_2026-12-29.json)
- [V16 指定版本輸出清單](v16_output_listing_2026-12-29.json)

## 結論與下一步

V12、V15 的完整序列成員已核實；三個版本的可觀察存取階段已補記。V16 的完整成員仍缺原始證據，全來源 parser 分類也尚未結清，因此清冊的未決版本數維持 10，不能因兩組成員恢復就宣告這兩個 run 的所有問題都已消失。

已知 V9／V10／V12／V15／V17／V18 的聯集仍為 **1,941 條 RNA**，是部分集合，沒有增加新的完整性或獨立性保證。正式測試維持 **NO-GO**。

下一步針對 V16，只追查原始暫存 FASTA／cluster 輸出、來源指紋或當時的備份；若限時追查仍找不到，具名保留缺件。用目前 V18 來源重跑，只能提供條件式重建，不能恢復當時未記錄的事實。後續另處理全來源 parser 的分類及 V5／V7／V8 等缺件。
