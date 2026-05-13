class ExpertRegistry(object):
    """Tiny registry for rule-based Conflict-MoE experts.

    This mirrors the useful part of detector MoE implementations: experts are
    named and looked up through a registry, while routing stays decoupled from
    the expert implementation. It intentionally has no training/runtime
    dependency on external MoE code.
    """

    def __init__(self):
        self._experts = {}

    def register(self, name, expert):
        if not name:
            raise ValueError("expert name must be non-empty")
        self._experts[str(name)] = expert
        return expert

    def get(self, name, default=None):
        return self._experts.get(str(name), default)

    def list_experts(self):
        return sorted(self._experts.keys())


def register_expert(registry, name, expert):
    return registry.register(name, expert)


def get_expert(registry, name, default=None):
    return registry.get(name, default)
