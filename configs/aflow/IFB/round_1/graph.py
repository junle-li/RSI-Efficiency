class Workflow:
    def __call__(self, stage, op):
        view = op.native()
        return op.generation(view)
