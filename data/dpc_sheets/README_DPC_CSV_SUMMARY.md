# DPC Electronic Fee Table CSV Export Summary

Source workbook: 診断群分類（DPC）電子点数表(2).xlsx

## ＤＰＣ電子点数表の前提条件 
- CSV: `00_dpc_electronic_fee_table_assumptions.csv`
- Rows: 49
- Columns: 5
- Use: General assumptions and formatting rules for the DPC electronic fee table.

## ダミーコード一覧
- CSV: `00_dummy_code_list.csv`
- Rows: 401
- Columns: 3
- Use: Dummy codes used when no surgery/procedure exists or when a definition-table code is needed.

## １）ＭＤＣ名称
- CSV: `01_mdc_names.csv`
- Rows: 18
- Columns: 6
- Use: MDC major diagnostic category code names.

## ２）分類名称
- CSV: `02_classification_names.csv`
- Rows: 504
- Columns: 7
- Use: DPC classification names under each MDC.

## ３）病態等分類
- CSV: `03_pathophysiology_classification.csv`
- Rows: 4
- Columns: 12
- Use: Special disease-state classifications such as pneumonia category and age-dependent condition flags.

## ４）ＩＣＤ
- CSV: `04_icd_mapping.csv`
- Rows: 5,898
- Columns: 8
- Use: Maps MDC/classification codes to ICD names and ICD codes.

## ５）年齢、出生時体重等
- CSV: `05_age_birthweight_conditions.csv`
- Rows: 97
- Columns: 25
- Use: Age, birthweight, JCS, burn index, GAF, pregnancy-week, and other condition ranges used by DPC grouping.

## ６）手術 
- CSV: `06_surgery_definitions.csv`
- Rows: 8,621
- Columns: 20
- Use: Surgery definitions and K-code combinations used for DPC branching.

## ７）手術・処置等１
- CSV: `07_procedure_1_definitions.csv`
- Rows: 2,936
- Columns: 13
- Use: Procedure/surgery-condition group 1 definitions used for DPC branching.

## ８）手術・処置等２
- CSV: `08_procedure_2_definitions.csv`
- Rows: 2,772
- Columns: 12
- Use: Procedure/surgery-condition group 2 definitions used for DPC branching, often drug/procedure flags.

## ９）定義副傷病名
- CSV: `09_defined_comorbidity_names.csv`
- Rows: 1,376
- Columns: 10
- Use: Defined comorbidity/secondary diagnosis ICD list for DPC classification.

## 10－1）重症度等（ＪＣＳ等）
- CSV: `10_1_severity_jcs_conditions.csv`
- Rows: 4
- Columns: 14
- Use: Severity conditions such as JCS and age bands.

## 10－2）重症度等（手術等）
- CSV: `10_2_severity_surgery_conditions.csv`
- Rows: 104
- Columns: 12
- Use: Binary severity/condition definitions tied to surgery or rehabilitation status.

## 10－3）重症度等（重症・軽症）
- CSV: `10_3_severity_mild_severe_conditions.csv`
- Rows: 2
- Columns: 17
- Use: Mild/severe numeric severity ranges such as acute pancreatitis severity bands.

## 10－4）重症度等（脳卒中の発症時期等）
- CSV: `10_4_severity_stroke_onset_conditions.csv`
- Rows: 21
- Columns: 12
- Use: Severity categories such as stroke onset timing, A-DROP score, and Child-Pugh class.

## 11）診断群分類点数表
- CSV: `11_dpc_points_table.csv`
- Rows: 3,267
- Columns: 19
- Use: Main DPC points table: DPC code, diagnosis name, surgery/procedure branches, hospital day bands, and points by period.

## 12）変換テーブル 
- CSV: `12_conversion_table.csv`
- Rows: 9,248
- Columns: 35
- Use: Conversion table from DPC code to grouping attributes including MDC, classification, age/weight/JCS conditions, surgery, procedures, comorbidity and severity flags.

## 13)出来高算定手術等コード 
- CSV: `13_fee_for_service_surgery_codes.csv`
- Rows: 137
- Columns: 10
- Use: Surgery/procedure codes billed separately as fee-for-service rather than bundled in DPC.

## 14）CCPM対応
- CSV: `14_ccpm_mapping.csv`
- Rows: 153
- Columns: 8
- Use: Mapping from DPC code to CCPM payment classification.

