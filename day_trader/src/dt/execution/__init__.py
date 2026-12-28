"""White-box SCOD freshness gate, sub-ms CBF-QP safety shield, and paper-only executor."""

from dt.execution.alpaca_paper import (
    AlpacaPaperExecutionClient,
    AlpacaPaperOrderPort,
    BrokerRouteOutcome,
)
from dt.execution.cbf_qp import (
    CbfProjectionResult,
    CbfQpSafetyShield,
)
from dt.execution.executor import (
    ExecutionAuditRecord,
    PaperOrderExecutor,
    assert_paper_only_lock,
)
from dt.execution.scod_gate import (
    FeedHealth,
    ScodFeedGate,
    ScodVerdict,
)

__all__ = [
    "AlpacaPaperExecutionClient",
    "AlpacaPaperOrderPort",
    "BrokerRouteOutcome",
    "CbfProjectionResult",
    "CbfQpSafetyShield",
    "ExecutionAuditRecord",
    "FeedHealth",
    "PaperOrderExecutor",
    "ScodFeedGate",
    "ScodVerdict",
    "assert_paper_only_lock",
]
