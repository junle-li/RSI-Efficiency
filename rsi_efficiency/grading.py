"""A native episode with no publishable score."""


class GradingIssue(RuntimeError):
    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status
