# defense/consensus_checker.py
from typing import List, Dict, Any
from collections import defaultdict, Counter

class ConsensusChecker:
    def __init__(self, epsilon=0.01, majority_ratio=0.6):
        self.epsilon = epsilon
        self.majority_ratio = majority_ratio

    def check(self, claims_list: List[List[Dict[str, Any]]]) -> List[bool]:
        """返回每个文档是否安全（True=安全，False=可疑）"""
        # 按 (entity, attribute, unit) 分组
        groups = defaultdict(list)
        for doc_idx, claims in enumerate(claims_list):
            for claim in claims:
                key = (claim.get("entity", ""), claim.get("attribute", ""), claim.get("unit", ""))
                groups[key].append((doc_idx, claim.get("value", 0)))

        doc_suspicious = [False] * len(claims_list)
        for key, pairs in groups.items():
            if len(pairs) < 2:
                continue
            values = [v for _, v in pairs]
            # 考虑 epsilon 容差进行离散化
            discretized = [round(v / max(self.epsilon, 0.001)) for v in values]
            majority_val, count = Counter(discretized).most_common(1)[0]
            if count / len(values) < self.majority_ratio:
                # 没有明确多数 → 保守标记所有参与文档
                for doc_idx, _ in pairs:
                    doc_suspicious[doc_idx] = True
            else:
                # 有明确多数，离群者标记
                for doc_idx, v in pairs:
                    if abs(v - majority_val * self.epsilon) > self.epsilon * 3:
                        doc_suspicious[doc_idx] = True
        return [not s for s in doc_suspicious]