"""DPC severity upcoding rule helpers and public rule object."""

from japan_claims_anti_fraud.fraud.rules import DPCSeverityUpcodingRule

FRAUD_TYPE = "dpc_severity_upcoding"
RULE_VERSION = "v2.0"
RULE = DPCSeverityUpcodingRule()


def preserves_dpc_family(before_code: str, after_code: str) -> bool:
    return str(before_code)[:6] == str(after_code)[:6]
