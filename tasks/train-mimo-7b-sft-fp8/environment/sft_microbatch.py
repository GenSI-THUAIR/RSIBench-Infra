"""恢复动态 token microbatch 的逐 Datum 返回顺序，不改变训练切分或梯度。

参数由 Megatron worker 传入：outputs 为含 padding 的扁平结果，groups 为原始索引，
padded_batch_size/microbatch_count 为实际执行形状，datum_count 为真实样本数。
示例：restore_datum_order(['b','a'], [[1,0]], 2, 1, 2) == ['a','b']。
"""


def restore_datum_order(outputs, groups, padded_batch_size, microbatch_count, datum_count):
    if len(outputs) != microbatch_count * padded_batch_size:
        raise ValueError('microbatch output count mismatch')
    restored = [None] * datum_count
    for micro_index, indices in enumerate(groups):
        for offset, original_index in enumerate(indices):
            if not 0 <= original_index < datum_count or restored[original_index] is not None:
                raise ValueError('invalid or duplicate microbatch index')
            restored[original_index] = outputs[micro_index * padded_batch_size + offset]
    if any(item is None for item in restored):
        raise ValueError('missing datum output after microbatch reorder')
    return restored
