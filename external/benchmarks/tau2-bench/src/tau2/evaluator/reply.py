"""A billed judge response that cannot establish the official score."""


class InvalidJudgeReply(ValueError):
    def __init__(self, stage: str, detail: str, raw_reply: dict | None):
        super().__init__(detail)
        self.stage = stage
        self.raw_reply = raw_reply
