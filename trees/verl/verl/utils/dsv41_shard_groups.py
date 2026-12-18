"""Merge adjacent parameter owners of identical storage dtype without casting."""


def dtype_boundaries(root, ignored):
    """Keep a homogeneous residual subtree at each node.

    FSDP wraps in postorder. A child with a different residual dtype must
    become a separate unit before its parent. Existing policy boundaries
    (including decoder layers and EP units) can further subdivide these units.
    Ignored vision parameters never influence the selection.
    """
    from collections import Counter
    from torch.nn import ModuleList, ModuleDict

    boundaries = []
    owners = 0

    def visit(module, path):
        nonlocal owners
        direct = {p.dtype for p in module.parameters(recurse=False) if p not in ignored}
        if len(direct) > 1:
            raise ValueError(f"Mixed direct parameter dtypes in {path}: {direct}")
        owners += bool(direct)
        children = []
        for name, child in module.named_children():
            key = f"{path}.{name}" if path else name
            children.extend(visit(child, key))
        if isinstance(module, (ModuleList, ModuleDict)) and not direct:
            return children
        if not direct and not children:
            return []
        keep = next(iter(direct)) if direct else Counter(t for _, t in children).most_common(1)[0][0]
        boundaries.extend(key for key, dtype in children if dtype != keep)
        return [(path, keep)]

    visit(root, "")
    return owners, boundaries
