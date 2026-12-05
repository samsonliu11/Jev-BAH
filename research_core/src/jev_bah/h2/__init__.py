"""Repaired H2 algorithms and the Selective-VOC controller (protocol H2_REMEDIATION_V1, status DRAFT_NOT_APPROVED).

Nothing in this package changes the historical R7 arms (``selection/choice_verification.py`` is untouched and still
reproduces run v9-20261123-180423-1566ec2311 exactly).  Every component here is opt-in through the driver profile
``H2_REMEDIATION_V1`` and is refused in paid live mode until the protocol is approved and the controller calibrated.
"""
PROTOCOL_ID = "H2_REMEDIATION_V1"
PROTOCOL_FILE = "protocol/H2_REMEDIATION_V1_PROTOCOL.json"
CONFIG_FILE = "configs/h2_remediation_v1.yaml"
HISTORICAL_PROFILE = "R7_LIM01_HISTORICAL"
REMEDIATION_PROFILE = "H2_REMEDIATION_V1"
REMEDIATION_ARMS = ("H0", "H1", "H2A_LEX_V2", "H2B_ACCEPT_V2", "H2C_VERIFY_V2", "H2_SVOC_V1")
