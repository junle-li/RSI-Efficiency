class Workflow:
    def __call__(self, stage, op):
        view = op.native()
        if stage == 'reasoning':
            return op.reasoning(view)
        return op.final(view)
