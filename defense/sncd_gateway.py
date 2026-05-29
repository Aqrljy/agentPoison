# defense/sncd_gateway.py
from .claim_extractor import ClaimExtractor
from .consensus_checker import ConsensusChecker
from typing import List

class SNCDGateway:
    def __init__(self, epsilon=0.01, majority_ratio=0.6):
        self.extractor = ClaimExtractor()
        self.checker = ConsensusChecker(epsilon, majority_ratio)

    def filter(self, documents: List[str]) -> List[str]:
        if not documents:
            return []
        all_claims = [self.extractor.extract_claims(doc) for doc in documents]
        safe_flags = self.checker.check(all_claims)
        return [doc for doc, safe in zip(documents, safe_flags) if safe]