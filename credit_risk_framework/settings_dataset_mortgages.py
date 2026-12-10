# SETTINGS 

# INPUT

CREDIT_RISK_FRAMEWORK_PATH = "/Users/konstantinoskazanas/Downloads/DATA SCIENCE/CREDIT-RISK-FRAMEWORK"
DATASET_NAME = "mortgages dataset"
INPUT_FILE_FORMAT = "excel"
INPUT_FILE_PATHS = ["../Case Study Dataset/Case Study_dataset 1.xlsx","../Case Study Dataset/Case Study_dataset 2.xlsx"]
COUNTRY_COLUMN = "CountryOfOrigination"
COUNTRY = "Germany"

# BASIC COLUMNS

COLUMN_NR = "Nr"
COLUMN_CASE_ID = "Loan_ID"
COLUMN_CLIENT_ID = "Client_ID"
COLUMN_DATE = "DateOfObservation"
COLUMN_TARGET = "DefaultFlag"
COLUMN_TARGET_DATE = None
COLUMN_EAD = "ExposureAmount"

# DERIVED COLUMNS

COLUMN_YEAR = "Year"

# DISPLAY LABELS

LABEL_YEAR = "Observation Year"

# PRODUCT

PRODUCT_COLUMN = "ProductName"
PRODUCT = "General mortgages"

# DROP

DROP_EMPTY_COLUMNS = True
DROP_COLUMNS = ["City", "CountryOfOrigination", "ProductName"]

# MAPPING CLASS (for pre-processing)

from .feature_engineering import SpecialMappingsMortgage
MAPPING_CLASS = SpecialMappingsMortgage

# FEATURES

FEATURES = {
    "PropertyValue":                         {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "PropertySize":                          {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "ExposureLoanToValue":                   {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "TotalCustomerLoanToValue":              {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "PropertyType":                          {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "ExposureAmount":                        {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "RemainingPaymentsRatio":                {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "TimeToMaturity":                        {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "MaturityRatio":                         {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "InterestRate":                          {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "MonthsOnBook":                          {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "NumberOfExposures":                     {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "structural",  "exclude": None},
    "DelinquencyFlag":                       {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "DelinquencyLast3Mon":                   {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "DelinquencyLast12Mon":                  {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "30PlusDelinquencyLast3Mon":             {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "30PlusDelinquencyLast12Mon":            {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "60PlusDelinquencyLast3Mon":             {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "60PlusDelinquencyLast12Mon":            {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "0_30DelinquencyLast3Mon":               {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "0_30DelinquencyLast12Mon":              {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "30_60DelinquencyLast3Mon":              {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "30_60DelinquencyLast12Mon":             {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "60_90DelinquencyLast3Mon":              {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "60_90DelinquencyLast12Mon":             {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "DaysInDelinquency":                     {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "ExposureDefaultFlagCount":              {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
    "ClientDefaultFlagCount":                {"type": None, "pd_eligible": True, "lgd_eligible": None, "role": "behavioural", "exclude": None},
}