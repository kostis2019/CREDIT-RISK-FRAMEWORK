# SETTINGS

# INPUT

CREDIT_RISK_FRAMEWORK_PATH = "/Users/konstantinoskazanas/Downloads/DATA SCIENCE/CREDIT-RISK-FRAMEWORK"
DATASET_NAME = "unsecured loans dataset"
INPUT_FILE_FORMAT = "csv"
INPUT_FILE_PATHS = ["../data/raw/LoanData_(DS_Home_Task).csv"]
COUNTRY_COLUMN = "Country"
COUNTRY = "EE"

# BASIC COLUMNS

COLUMN_NR = None
COLUMN_CASE_ID = "Loan_ID"
COLUMN_CLIENT_ID = "Client_ID"
COLUMN_DATE = "LoanDate"
COLUMN_TARGET = "default12"
COLUMN_TARGET_DATE = "DefaultDate"
COLUMN_EAD = "Amount"

# DERIVED COLUMNS

COLUMN_YEAR = "Year"

# DISPLAY LABELS

LABEL_YEAR  = "Loan Origination Year"

# PRODUCT

PRODUCT_COLUMN = None
PRODUCT = None

# DROP

DROP_EMPTY_COLUMNS = False
DROP_COLUMNS = []

# MAPPING CLASS (for pre-processing)

from .feature_engineering import SpecialMappingsUnsecured
MAPPING_CLASS = SpecialMappingsUnsecured

# FEATURES

FEATURES = {
    "ActiveLateCategory":                    {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "ActiveLateLastPaymentCategory":         {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "ActiveScheduleFirstPaymentReached":     {"type": None,          "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "Age":                                   {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "Amount":                                {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "AmountOfPreviousLoansBeforeLoan":       {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "ApplicationSignedHour":                 {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "ApplicationSignedWeekday":              {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "AppliedAmount":                         {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "BiddingStartedOn":                      {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "BidsApi":                               {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "BidsManual":                            {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "BidsPortfolioManager":                  {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "City":                                  {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "ContractEndDate":                       {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "Country":                               {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": True},
    "County":                                {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "CreditScoreEeMini":                     {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "CreditScoreEsEquifaxRisk":              {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "CreditScoreEsMicroL":                   {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": True},
    "CreditScoreFiAsiakasTietoRiskGrade":    {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "CurrentDebtDaysPrimary":                {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "CurrentDebtDaysSecondary":              {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "DateOfBirth":                           {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "DebtOccuredOn":                         {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "DebtOccuredOnForSecondary":             {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "DebtToIncome":                          {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "EL_V0":                                 {"type": "numeric",     "pd_eligible": False, "lgd_eligible": False, "role": None, "exclude": None},    
    "EL_V1":                                 {"type": "numeric",     "pd_eligible": False, "lgd_eligible": False, "role": None, "exclude": None},
    "DefaultDate":                           {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": True},
    "EAD1":                                  {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "EAD2":                                  {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "Education":                             {"type": "categorical", "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "EmploymentDurationCurrentEmployer":     {"type": "ordinal",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "EmploymentPosition":                    {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "EmploymentStatus":                      {"type": "categorical", "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "ExistingLiabilities":                   {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "ExpectedLoss":                          {"type": None,          "pd_eligible": None,  "lgd_eligible": False, "role": None, "exclude": None},
    "ExpectedReturn":                        {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "FirstPaymentDate":                      {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": True},
    "FreeCash":                              {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "Gender":                                {"type": "categorical", "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "GracePeriodEnd":                        {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "GracePeriodStart":                      {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "HomeOwnershipType":                     {"type": "categorical", "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "IncomeFromChildSupport":                {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "IncomeFromFamilyAllowance":             {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "IncomeFromLeavePay":                    {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "IncomeFromPension":                     {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "IncomeFromPrincipalEmployer":           {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "IncomeFromSocialWelfare":               {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "IncomeOther":                           {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "IncomeTotal":                           {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "Interest":                              {"type": "numeric",     "pd_eligible": None,  "lgd_eligible": True,  "role": None, "exclude": None},
    "InterestAndPenaltyBalance":             {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "InterestAndPenaltyDebtServicingCost":   {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "InterestAndPenaltyPaymentsMade":        {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "InterestAndPenaltyWriteOffs":           {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "InterestRecovery":                      {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "LanguageCode":                          {"type": "categorical", "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "LastPaymentOn":                         {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "LiabilitiesTotal":                      {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "ListedOnUTC":                           {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "LoanApplicationStartedDate":            {"type": "date",        "pd_eligible": False, "lgd_eligible": False, "role": None, "exclude": True},
    "LoanDate":                              {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": True},
    "LoanDuration":                          {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "LoanId":                                {"type": "identifier",  "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "LoanNumber":                            {"type": "numeric",     "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "LossGivenDefault":                      {"type": None,          "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "MaritalStatus":                         {"type": "categorical", "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "MaturityDate_Last":                     {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "MaturityDate_Original":                 {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "ModelVersion":                          {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "MonthlyPayment":                        {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "MonthlyPaymentDay":                     {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "NewCreditCustomer":                     {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "NextPaymentDate":                       {"type": "date",        "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "NextPaymentNr":                         {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "NoOfPreviousLoansBeforeLoan":           {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "NrOfDependants":                        {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": True},
    "NrOfScheduledPayments":                 {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "OccupationArea":                        {"type": "categorical", "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PartyId":                               {"type": "identifier",  "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "PlannedInterestPostDefault":            {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PlannedInterestTillDate":               {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PlannedPrincipalPostDefault":           {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PlannedPrincipalTillDate":              {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PreviousEarlyRepaymentsBefoleLoan":     {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PreviousEarlyRepaymentsCountBeforeLoan":{"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PreviousRepaymentsBeforeLoan":          {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": True,  "role": None, "exclude": None},
    "PrincipalBalance":                      {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PrincipalDebtServicingCost":            {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PrincipalOverdueBySchedule":            {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PrincipalPaymentsMade":                 {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PrincipalRecovery":                     {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "PrincipalWriteOffs":                    {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "ProbabilityOfDefault":                  {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "Rating":                                {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "Rating_V0":                             {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "Rating_V1":                             {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "Rating_V2":                             {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "RefinanceLiabilities":                  {"type": "numeric",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "RecoveryStage":                         {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "ReportAsOfEOD":                         {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "ReScheduledOn":                         {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "Restructured":                          {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "StageActiveSince":                      {"type": "date",        "pd_eligible": False, "lgd_eligible": None,  "role": None, "exclude": None},
    "Status":                                {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
    "UseOfLoan":                             {"type": "categorical", "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "VerificationType":                      {"type": "categorical", "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "WorkExperience":                        {"type": "ordinal",     "pd_eligible": True,  "lgd_eligible": None,  "role": None, "exclude": None},
    "WorseLateCategory":                     {"type": None,          "pd_eligible": None,  "lgd_eligible": None,  "role": None, "exclude": None},
}