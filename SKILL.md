# SKILL: End-to-End Financial Statement Extraction & Credit Risk Dataset Builder

---

## 1. Overview

This skill automates the full pipeline of:

1. Discovering financial statements (BCTC)
2. Extracting data from PDF files (including scanned PDFs)
3. Converting extracted data into structured Excel format
4. Merging all data into a unified dataset
5. Preparing the dataset for credit risk modeling

This skill is designed for banking and financial analysis use cases.

---

## 2. Objectives

* Automatically locate financial reports (PDF)
* Handle both:

  * Text-based PDFs
  * Scanned/image PDFs
* Extract structured financial data
* Standardize and clean data
* Export a consolidated Excel dataset
* Ensure compatibility with machine learning pipelines

---

## 3. Inputs

The skill accepts:

* List of institutions:

  * Banks (JSCB, SOCB, FOCB)
* Time range (e.g., 2018–2024)
* Source:

  * URLs or websites
  * Local PDF files (optional)

---

## 4. Outputs

### Primary Output:

A single Excel file:

`master_financial_dataset.xlsx`

### Structure:

| Bank | Year | Total Assets | Total Liabilities | Equity | Revenue | Profit | Cash Flow |
| ---- | ---- | ------------ | ----------------- | ------ | ------- | ------ | --------- |

---

## 5. Pipeline

---

### Step 1: Data Discovery

* Search and collect financial statements from:

  * Official bank websites
  * Stock exchange portals
  * Public financial disclosures

Rules:

* Prefer audited reports
* Ensure correct year labeling
* Avoid duplicate files

---

### Step 2: PDF Classification

For each PDF:

IF:

* Contains selectable text → classify as TEXT PDF
* Contains only images → classify as SCANNED PDF

---

### Step 3: Data Extraction

#### Case 1: TEXT PDF

* Extract text using PDF parsers
* Detect tables automatically

#### Case 2: SCANNED PDF

* Apply OCR to convert image → text
* Focus on:

  * Tables
  * Numerical values

---

### Step 4: Table Detection & Parsing

* Identify key financial statements:

  * Balance Sheet
  * Income Statement
  * Cash Flow Statement

Extract:

* Total Assets
* Total Liabilities
* Equity
* Revenue
* Net Profit
* Cash Flow

Rules:

* Preserve numerical accuracy
* Do not modify values
* Keep original scale (or convert consistently)

---

### Step 5: Data Cleaning & Standardization

* Normalize column names:

  * "Total Assets", "Assets" → Total_Assets

* Convert units:

  * Millions / Billions → standardized (e.g., VND)

* Handle missing values:

  * Use NA (do not impute)

* Remove:

  * Commas
  * Formatting artifacts

---

### Step 6: Data Structuring

Convert extracted data into tabular format:

Each row represents:

* One bank
* One year

Ensure:

* Consistent schema across all entries

---

### Step 7: Excel Export

* Save structured data into Excel
* Use:

  * One master file (recommended)
  * Optional: separate sheets per bank

---

### Step 8: Data Merging

* Combine all processed data into:

`master_financial_dataset.xlsx`

Rules:

* No duplicate rows
* Validate year-bank uniqueness
* Ensure column consistency

---

## 6. Validation Rules

* No negative values where logically impossible
* Assets ≈ Liabilities + Equity (sanity check)
* Year must match report
* Detect outliers but do not remove automatically

---

## 7. Error Handling

If:

* OCR fails → retry with enhanced preprocessing
* Table not detected → fallback to manual parsing logic
* Missing key metrics → mark as NA

Log all errors for traceability.

---

## 8. Output Quality Requirements

* Numeric precision must be preserved
* No hallucinated data
* Missing values must be explicit (NA)
* File must be ML-ready

---

## 9. Example

### Input:

Bank A, Year 2022, scanned PDF

### Output:

| Bank | Year | Total_Assets | Profit |
| ---- | ---- | ------------ | ------ |
| A    | 2022 | 1,200,000    | 65,000 |

---

## 10. Machine Learning Readiness

After dataset creation:

### Feature Engineering:

* Financial ratios:

  * ROA
  * ROE
  * Debt Ratio
  * Liquidity Ratio

### Target Variable:

* Credit Risk (default / non-default)

---

## 11. Recommended Models

* Logistic Regression
* Random Forest
* Gradient Boosting (XGBoost, LightGBM)

---

## 12. Constraints

* Do NOT fabricate data
* Do NOT guess missing values
* Maintain financial integrity
* Ensure reproducibility

---

## 13. Extensions (Optional)

* Automate crawling via APIs
* Store intermediate results
* Integrate with database
* Add visualization dashboards

---

## 14. Final Output Usage

The final dataset is intended for:

* Credit risk prediction
* Financial analysis
* Banking research
* Machine learning modeling

---
