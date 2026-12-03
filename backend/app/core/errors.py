class InvalidDocument(Exception):
    """File is unsupported, empty, corrupt, or has no extractable text."""


class DuplicateDocument(Exception):
    def __init__(self, doc_id: str, filename: str):
        super().__init__(f"Duplicate of existing document '{filename}'")
        self.doc_id = doc_id
        self.filename = filename


class LLMError(Exception):
    """LLM provider unreachable, misconfigured, or returned an error."""
