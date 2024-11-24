import json

# This has been scraped from the article https://readmedium.com/en/https:/medium.com/@nayan.j.paul/how-to-implement-end-to-end-financial-analysis-for-a-firm-using-large-language-models-llms-and-e59dde84e6fe
# Then formatted by GPT

analysis_pointers = {
  "balance_sheet_review": {
    "datasets": [
      "assets information",
      "cash",
      "accounts receivable",
      "liabilities",
      "financial statements",
      "cash flow statements",
      "general ledger",
      "inventory records",
      "property and plant information",
      "equipment data",
      "load and debt reports",
      "equity transactions",
      "tax records",
      "valuation and goodwill data",
      "industry and market data"
    ],
    "KPIs": [
      "ratio of cash to cash equivalent liabilities data",
      "avg days for debt collections",
      "inventory turnover",
      "days to sell inventory",
      "return on assets",
      "capital expenditure to total revenue data",
      "asset growth data",
      "avg age of company assets",
      "total asset liquidity ratio",
      "total dollar amount due in depreciation"
    ]
  },
  "income_statement_review": {
    "datasets": [
      "revenue statements",
      "cost of goods sold",
      "operating expense data",
      "non-operating expense data",
      "historical income statements",
      "general ledger data",
      "sales and cost data",
      "interest data",
      "tax records",
      "dividend records",
      "reconciliation and adjustment records",
      "industry and market data"
    ],
    "KPIs": [
      "total return on investments",
      "price earning data",
      "sales numbers and percent changes in revenue",
      "percent increase in revenue after deducting costs",
      "cost to sales ratio",
      "percent of net profit",
      "return on investments",
      "total earnings before interests",
      "avg time of inventory sales",
      "number of accounts receivable collected",
      "debt to equity ratio",
      "interest coverage ratio",
      "working capital ratio",
      "percent of seasonal change in revenue"
    ]
  },
  "cash_flow_analysis": {
    "datasets": [
      "direct and indirect cash flow statements",
      "profit and loss statements",
      "balance sheet statements",
      "loan payments and debt data",
      "cash sales and purchase data",
      "investment data",
      "dividends data",
      "tax data"
    ],
    "KPIs": [
      "total operating cash flow data",
      "total free cash flow",
      "cash to debt ratios",
      "time taken to convert investments into cash flows",
      "avg number of days to collect payment after a sale",
      "percentage of operating cash flow",
      "percent of cash used for acquisition and other investments",
      "cash ratio",
      "percent of earnings paid as dividends",
      "accuracy of predicted cash flow"
    ]
  },
  "industry_analysis_and_benchmarks": {
    "datasets": [
      "income statements",
      "balance sheets",
      "cash flow statements",
      "stock market data with industry peers",
      "industry avg and benchmarks",
      "national economic indicators",
      "3rd party study data",
      "SEC filings data",
      "sales, market size and production data",
      "wage and employment data",
      "customer spending patterns data",
      "logistics, inventory and distribution data",
      "RnD investment data",
      "customer satisfaction and feedback matrices",
      "sustainability and compliance data",
      "price to earnings data"
    ],
    "KPIs": [
      "gross profit margins",
      "net profit margins",
      "return on assets",
      "return on equity",
      "current ratio",
      "quick ratio",
      "debt to equity ratio",
      "interest coverage ratio",
      "inventory turnover",
      "accounts receivable",
      "stock price",
      "market capitalization",
      "price to earnings",
      "dividend yield",
      "industry avg profit",
      "industry avg debt ratio",
      "GDP growth rate",
      "inflation rate",
      "interest rates",
      "market growth rate",
      "market share trends",
      "customer spending trends",
      "regulatory compliance score",
      "sustainability compliance metrics",
      "sales growth",
      "market share growth",
      "marketing return on investments",
      "employee growth rate",
      "avg wages",
      "employee turnover",
      "customer satisfaction scores",
      "demographic target achievements",
      "inventory turnover ratio",
      "order fulfillment ratio",
      "RnD spending",
      "adoption rate of new technologies",
      "net promoter score",
      "customer review ratings",
      "carbon footprint metrics",
      "waste reduction metrics",
      "customer acquisition cost"
    ]
  },
  "trend_analysis": {
    "datasets": [
      "revenue slides",
      "cost data",
      "asset data",
      "liabilities data",
      "equity data",
      "cash flow data",
      "financial ratios",
      "market data"
    ],
    "KPIs": [
      "company profit allocated to outstanding share of common stock ratios",
      "rate of revenue increase",
      "gross profit margin",
      "operating margins",
      "ratio of gross profit to revenue percent",
      "ratio of net profit to revenue",
      "percent of operating profit by net sales",
      "percent of income by total assets",
      "profit a company generates with stakeholder investments",
      "percent of equity and debt used by the company",
      "short-term to long-term obligations ratio",
      "avg number of days to collect payment",
      "company’s current share price",
      "time firm is deprived of cash if investment in resources to expand customer sales"
    ]
  },
  "SWOT_analysis": {
    "datasets": [
      "balance sheets",
      "income statements",
      "cash flow statements",
      "long-term debt data",
      "equity information",
      "short-term debt data",
      "interest expense data",
      "dividend data",
      "capital expenditure reports",
      "retained earnings reports",
      "taxation reports",
      "stock buyback data",
      "regulatory filings data",
      "debt and agreements",
      "industry benchmark data",
      "market data"
    ],
    "KPIs": [
      "revenue growth rate",
      "customer satisfaction index",
      "employee productivity index",
      "market share percentage",
      "brand recognition score",
      "cost to income ratio",
      "employee turnover ratio",
      "defect rate",
      "success rate",
      "market share growth",
      "impact index"
    ]
  }
}
