from collections import defaultdict
from typing import Dict, List

class ConversationMemory:
    def __init__(self):
        self.messages: Dict[str, List[str]] = defaultdict(list)
    def add(self, session_id: str, text: str):
        self.messages[session_id].append(text)
        self.messages[session_id] = self.messages[session_id][-20:]
    def summary(self, session_id: str) -> str:
        return '\n'.join(self.messages.get(session_id, [])[-6:])

memory = ConversationMemory()
