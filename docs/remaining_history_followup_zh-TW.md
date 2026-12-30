# V16 備份追查與其他歷史缺件

日期：2026-12-29。本輪先查 V16 備份，沒有找到可核定原始成員的新證據，因此保留未決，再補核 V5／V7／V8 與本機測試輸入。沒有新 GPU 工作、模型重跑或正式測試存取。

## V16：完成本輪具名追查，保留未決

已查檔名與工作目錄：Documents、Downloads、Desktop、OneDrive、Codex 工作暫存區、Windows 使用者暫存區，以及兩個找到的原始 RNA 工作備份。WSL 查 `/tmp` 與 `/home/user`，深度上限 6，尋找 `mmseqs_input.fasta`；部分無關系統服務目錄無權列舉，不宣稱已搜遍整個系統。

搜尋包括 V16 名稱、原始 FASTA、cluster TSV、similarity manifest 與 RNA 備份名稱。兩個原始工作備份沒有找到 ZIP／TAR.GZ／TGZ 備份檔；找到的五份 similarity manifests 皆有其他既知 run 的脈絡，沒有一份能證實 V16 的完整原始成員。Google Drive 以 `rna-reactivity`、`similarity_split_manifest`、`rna-mmseqs-work` 搜尋均無結果；這只代表這些指定搜尋無結果。

[搜尋收據](v16_backup_search_2026-12-29.json)保留範圍、限制、其他 manifest 指紋及先前 V16 session-output 空清單的引用。本輪停止重複搜尋。日後只有出現原始暫存 FASTA／cluster 檔、當時完整成員／來源指紋或有 provenance 的備份，才重開這項核定。新的 V18 重跑不能替代缺失的歷史證據。

## V5／V7／V8：完成候選規則核對，沒有宣告恢復原始身分

已從指定 Kaggle 版本下載原始 split report 與 environment metadata。三個 environment 檔均未保存實際 Git commit，也沒有取回 run manifest。原始 wrapper 使用可移動的 branch；V8 程式開頭另有 branch 設定，但後續再次賦值，不能以開頭一行當成實際 checkout 證據。

[候選重建工具](../experiments/reconstruct_unverified_cohort.py)使用已核對 SHA 的 OLD 來源，只解析 `sequence`、`SN_filter`，對比兩個明確規則。它會分開保留「所有列中首次出現」與「首次合格出現」的順序；同一 RNA 先有不合格 profile、後有合格 profile 時，這兩種順序可能不同。

| 對應候選規則 | 本輪結果 | 證據的界線 |
|---|---|---|
| V5：先在全體不同序列抽 1,000 條，再保留 SN_filter=1 的 profiles | 留下 309 條 RNA、560 份 profiles，符合原報告。 | 候選程式為先前列出的 `7c8ad3b…`；實際 moving-branch checkout 與原始成員指紋仍未核定。 |
| V7／V8：先形成品質合格序列池，再抽 1,000 條 | 1,000 條 RNA、1,820 份 profiles，候選集合 SHA 與已核實 V9／V10 相同。 | 與其他 run 的集合吻合、或與自身報告數量吻合，都不能反向證明 V7／V8 當時使用相同完整集合。 |

原件、候選集合及指紋分開保存。公開[重建收據](v5_v7_v8_candidate_reconstruction_2026-12-29.json)固定標記 `original_membership_verified=false`、`original_source_snapshot_verified=false`、`history_complete=false`、`final_test_access_allowed=false`。新取得來源的 SHA 只核定本輪重建輸入，沒有補寫成缺失的原始來源 SHA。

候選序列維持在忽略提交的 `outputs/exposure-recovery/`，沒有加入已核實的六個 run 聯集。尚待證據仍是當時的 checkout、完整成員／來源指紋及實際存取分類。

## 本機輸入：新增四個具名報告關聯

找到的兩份輸入檔 bytes／SHA 與先前清冊相符；本輪只解析序列、assay 及 SN_filter metadata。各報告的 `source` 明確引用對應檔名：

| 輸入 | 現有檔案規模 | 關聯報告 |
|---|---|---|
| `smoke_rna.csv` | 12 條不同 RNA、12 份 profiles | `smoke_results/split_report.json`，報告 12 條／12 份。 |
| `paired_smoke_rna.csv` | 20 條不同 RNA、40 份 profiles | `paired_smoke_results`、`paired_smoke_results_v2`、`multiseed_smoke_results` 的 split reports，各設定抽 10 條並報告 20 份 profiles。 |

這補上了「哪些具名本機報告引用哪份輸入」。它沒有證實當時輸入 bytes 未變，沒有恢復當時的精確程式版本，也沒有憑 split report 宣稱訓練全部成功或人員看過哪些輸出。尤其不能把含 20 條 RNA 的輸入，直接描述成每次都訓練了全部 20 條。原始 hash 與逐階段存取仍待核定。

## 驗證、狀態與下一階段

本輪新增 4 項候選重建測試，包括資格前後抽樣差異、首次合格出現順序、只解析 metadata、來源不符時停止，以及任何重建都不自動核定歷史。相關本機測試共 **37 項通過**。

```bash
python -m experiments.reconstruct_unverified_cohort --source ../tmp/rna-old-source/OLD/train_data.csv.zip --expected-source-sha256 de5411f82c0d0f833f7fa8b344a2013c65fa78c8ce4a5d8588da50aa71ad4602 --private-output outputs/exposure-recovery/v5-v7-v8-candidates.private.json --receipt docs/v5_v7_v8_candidate_reconstruction_2026-12-29.json
python -m pytest tests/test_unverified_cohort.py tests/test_digest_membership.py tests/test_membership_recovery.py tests/test_final_test_metadata.py tests/test_data_source_audit.py -q
```

工具不覆寫既有輸出；重現時另取輸出檔名。完整[後續收據](remaining_history_followup_2026-12-29.json)包含具名報告、來源檔與 metadata 的指紋；個人絕對路徑不公開。

**未決原 kernel 版本仍為 10 個，已核實六個 run 的聯集仍為 1,941 條，正式測試仍為 NO-GO。** 本輪取得更多可追蹤關聯與條件式結果，沒有把它們轉寫成歷史完整性已通過。

後續不再反覆做相同 V16 搜尋。歷史部分等待新的原始證據，並在原先累計四小時的追查檢視點統整缺件；工程部分可依原規劃推進合成資料上的雙向相似性 receipt 契約及缺件即停止驗證。歷史完整性未核定前仍不建立正式成員清單、不解除鎖定。
