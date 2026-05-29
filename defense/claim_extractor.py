# defense/claim_extractor.py
import requests
import json
import re
from typing import List, Dict, Any

class ClaimExtractor:
    def __init__(self, ollama_url="http://localhost:11434", model="qwen2.5:7b"):
        self.ollama_url = ollama_url
        self.model = model

    def extract_claims(self, text: str) -> List[Dict[str, Any]]:
        prompt = f"""Extract all numerical claims from the text below as JSON list.
Each claim: {{"entity": "...", "attribute": "...", "value": <number>, "unit": "..."}}
Only extract if confident. Text: {text}"""
        try:
            resp = requests.post(f"{self.ollama_url}/api/generate",
                                 json={"model": self.model, "prompt": prompt, "stream": False},
                                 timeout=30)
            result = resp.json().get("response", "")
            # 尝试解析 JSON（实际可能需要更鲁棒的解析）
            start = result.find('[')
            end = result.rfind(']') + 1
            if start != -1 and end != 0:
                return json.loads(result[start:end])
        except Exception as e:
            print(f"Extraction error: {e}")
        return []