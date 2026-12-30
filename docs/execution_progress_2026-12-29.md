# 規劃執行紀錄：2026-12-29

本輪完成 PR 狀態核對、第一輪歷史追查、metadata 元件與驗證。正式最終測試維持 **NO-GO**；未建立正式成員清單、未讀取候選 targets、未啟動新 GPU 工作。

## PR 與證據審閱

[PR #4](https://github.com/Tooru4777/rna-reactivity-prediction/pull/4) 核對時仍為草稿，head 為 `00ca7c72c823c1ea9e216dd33f8f1a60d247d16d`，可合併但尚未合併。主要交付是就緒性證據，不能視為已完成正式評估。原始資料、成員及權重維持私有。以下是 head 核對後的新工作。

三項主要缺件仍是完整歷史與存取分類、正式 cohort／相似性證據、固定權重評估與統計流程。已交付的 GPU 工程驗收不需要重跑。

## 歷史追查的新證據

從 Kaggle 的指定歷史版本下載 log；V5、V7、V8、V11–V16 亦下載啟動程式，僅供靜態審閱。原件保留於忽略提交的 `outputs/history-recovery-v*/`，公開收據只含版本、指紋、事件數與分類，見 [history_followup_2026-12-29.json](history_followup_2026-12-29.json)。

| 版本 | 新確認的事實 | 尚待處理 |
|---|---|---|
| V2、V3、V6 | 重新下載仍為空事件陣列。 | 不能推論未讀資料；來源與存取仍未決。 |
| V4 | 重新取得 log；三份先前保存程式的 hash 均與指定 Git commit 相符。 | Dataset 先讀入前 1,000 列的所有欄位，再做 SN_filter 篩選；974 條保留成員不代表完整解析範圍。CUDA transfer 在 epoch loop 前失敗，仍須區分解析、特徵處理、tensor 取值及實際檢視。 |
| V5 | 重新確認有 309 條 RNA、560 份紀錄的執行。 | 完整成員與實際 checkout lineage 仍缺。 |
| V7、V8 | 找到開發實驗 log，記載 1,000 條 RNA、1,820 份紀錄。 | 數量相同不能證明與 V9／V10 同一 cohort；須核對完整指紋與來源。 |
| V11 | 原始 log 與程式共同顯示把 commit 當 branch clone，checkout 失敗；未啟動 runner。 | 僅結清這次有紀錄的失敗，不涵蓋其他本機工作。 |
| V12 | 找到開發執行與實際 checkout；1,000 條 RNA、1,820 份紀錄。 | 完整成員、原始指紋與存取分類。 |
| V13、V14 | 原始 log 與程式顯示 T4 配置觸發 P100 檢查，在 checkout 前停止。 | 僅結清各自有紀錄的失敗。 |
| V15 | 找到實際 checkout 與 256 條 RNA、445 份紀錄的工程試跑。 | 完整成員、來源及輸出檢視範圍。 |
| V16 | 找到實際 checkout；在 `cv_to_test` 相似性稽核因 hit 停止。 | 不能把訓練前失敗解讀成未解析 targets；須核對 manifest builder 與完整成員。 |

[歷史清冊](development_history_inventory_2026-12-28.json) 已補入新證據。未決原 kernel 版本由 13 個減為 10 個；本機輸入與 streaming parser 的分類亦未結清。**E 仍不完整，1,941 條仍只是原先已知兩組 cohort 的聯集。** 不因缺件減少而宣告獨立性。

歷史追查的累計四小時上限尚未用完。本輪是第一輪追查，沒有把四小時檢視點標成完成；之後應記錄實際投入時間。

重現單一版本下載方式（對上述版本逐一執行；下載原件不提交）：

```bash
kaggle kernels output tooru4777/rna-reactivity-grouped-ablation/13 -p outputs/history-recovery-v13 --file-pattern '[.]log$' --quiet
kaggle kernels pull tooru4777/rna-reactivity-grouped-ablation/13 -p outputs/history-recovery-v13/source -m
```

## metadata 元件的交付範圍

[新元件](../src/final_test_metadata.py) 與原本模型 loader 分離。呼叫時必須提供預期來源 SHA-256 及大小，解析前核對；結束後再次核對，避免來源變動卻回傳結果。只解析 `sequence`、`sequence_id`、`experiment_type`、`SN_filter`。

元件依凍結資格保留 SN_filter=1、非空 ACGU、長度 1–206、指定 assay 的 profiles。重複 sequence／assay／ID 保留為不同實驗紀錄；使用不含 header 的 0-based CSV record ordinal 識別。空 ID、異常品質欄位、缺欄、重複必要欄及來源不符均停止。SN_filter 仍是來源的品質資格，不能描述成完全不依賴量測資訊。

11 項小型測試通過，涵蓋不同 chunk 大小、重複 profiles、無效 target 字串、來源不符、來源於解析中改變、空白紀錄及 metadata 異常。沒有在完整 corrected source 上執行本元件，尚無效能或全量資格計數驗證。

此元件**不做** E 排除、雙向相似性搜尋、固定排序選取、cluster floor、cohort lock、解鎖或計分。它的 receipt 明確標記 `eligible_final_manifest_created=false` 及 `final_test_access_allowed=false`，不能單獨作為解鎖證據。

```bash
python -m pytest tests/test_final_test_metadata.py -q
python -m pytest -q
```

完整本機測試此次在既有 `test_result_artifacts.py` 的 matplotlib／NumPy 原生繪圖路徑中止，沒有產生完整通過結果。改用 `MPLBACKEND=Agg`、單獨執行該檔及在一般執行限制之外執行仍重現；原因尚未確定。保留這項限制，不將先前的 207 項通過誤寫為本輪全部通過，也不修改既有繪圖程式來掩蓋問題。

本輪相關的 metadata、歷史成員恢復與來源稽核共 **25 項測試通過**：

```bash
python -m pytest tests/test_final_test_metadata.py tests/test_membership_recovery.py tests/test_data_source_audit.py -q
```

## 下一個可驗收任務

再更新：V16 具名備份追查仍未找到原件，保留未決；已轉查 V5／V7／V8 並補上四份本機報告關聯，詳見[後續筆記](remaining_history_followup_zh-TW.md)。沒有新原始證據時，不再重複相同 V16 搜尋。

更新：第 1 項已完成現有證據的補核。V12／V15 完整成員已核實，V16 原始成員仍無法從目前原件恢復；三版本存取表及新工具的 33 項相關測試見[補核筆記](v12_v15_v16_review_zh-TW.md)。接下來針對 V16 尋找原始備份，並處理全來源 parser 分類；下列原始待辦保留作為工作脈絡。

1. 優先取回 V12、V15、V16 的 metadata 成員／原始指紋與相關 manifest，不下載評分 targets；與已知 cohort 逐一核對。V7／V8 與 V5 的 moving-branch lineage 仍須另查。
2. 針對 V4 與 V16 寫出逐階段存取表，明列「解析、保留、特徵計算、prediction／error 檢視」的證據與未知處，保守保留未決分類。
3. 在小型合成資料上建立雙向搜尋 receipt 契約與缺件即停止的驗證；在完整歷史核定前仍不建立正式清單。

申請用途可先使用[英文摘要](research_summary.md)。五分鐘演練依序說明：研究問題與 reactivity 的限制、資料與切分、V18 開發比較、版本稽核學到的事、正式測試缺件。自己的貢獻與使用的協助來源需依實際情況說明，不能把工具產出的實作描述成已親自理解。
