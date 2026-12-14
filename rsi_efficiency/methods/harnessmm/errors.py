class EngineeringBoundary(BaseException):
    """Terminal harness failure, outside native recoverable task/tool errors.

    Native agents catch Exception and may continue to a successful grader after
    a transport/budget failure. This boundary must reach the isolated worker.
    """


class IntegrationError(EngineeringBoundary):
    pass
