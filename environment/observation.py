def observe(machine):
    """返回原始特征。W 按批次顺序排列，recipe_row 仅用于索引关联。"""
    now, efem = machine.now, machine.efem
    entry_counts = machine.entry_counts()
    wafer_features, recipe_indices = [], []
    for wafer in machine.foup.wafers.values():
        if (not wafer.returned and wafer.wid not in machine.foup._waiting_wafer_ids
                and wafer.wid not in machine.foup._damaged_wafer_ids):
            wafer_features.append(wafer.features(now, machine.positions, machine.recipes[wafer.recipe]))
            recipe_indices.append(list(entry_counts).index(wafer.recipe))
    phase = ("IDLE", "TRANSPORT", "PLACE", "UNLOAD").index(efem.phase(now))
    resources = {"EFEM":[phase, int(efem.active_wafer is not None), efem.remaining_time(now)]}
    resources.update({name:device.features(now) for name,device in {**machine.tm, **machine.ports}.items()})
    total = machine.foup.total_count
    return dict(W=wafer_features, recipe_row=recipe_indices, P=list(machine.recipes.values()), F=entry_counts,
                resources=resources, G=[total, machine.foup.finished_count/total, now])
